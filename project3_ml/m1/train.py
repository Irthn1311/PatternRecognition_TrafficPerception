"""Development-only SignCNN training, measurement and boundary resume."""
import argparse
import json
import math
import os
import random
import subprocess
import time
from pathlib import Path

import numpy as np
import psutil
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import BatchSampler, DataLoader, RandomSampler, SequentialSampler

from perception_core.sign_m1 import ARCHITECTURES, MODEL_VERSION, make_model
from project3_ml.gtsrb import LABELS, sha256
from project3_ml.m1.data import (CACHE, DEV_COUNTS, MANIFEST, MANIFEST_HASH, RESULTS, SOURCE_HASHES,
                                 development_arrays, digest_json, read_json, verify_cache, write_json)
from project3_ml.m1.metrics import matrix, report

RUNS = Path("runs/m1")
AUGMENTATION = {"probability": .8, "rotation_deg": 9, "translation_fraction": .065,
                "scale_fraction": .09, "brightness_delta": .10, "contrast_delta": .18,
                "padding": "border", "interpolation": "bilinear", "flip": False}


class DevelopmentDataset:
    def __init__(self, split):
        if split not in DEV_COUNTS:
            raise ValueError("Development data loader supports train or val only")
        self.split = split
        self.arrays = None

    def __len__(self):
        return DEV_COUNTS[self.split]

    def __getitem__(self, indices):
        if self.arrays is None:
            self.arrays = development_arrays(self.split)
        images, labels = self.arrays
        return torch.from_numpy(images[indices]), torch.from_numpy(labels[indices])


def loader(split, batch, workers, generator, device):
    dataset = DevelopmentDataset(split)
    sampler = RandomSampler(dataset, generator=generator) if split == "train" else SequentialSampler(dataset)
    return DataLoader(dataset, batch_size=None, sampler=BatchSampler(sampler, batch, drop_last=False),
                      num_workers=workers, persistent_workers=workers > 0, pin_memory=device == "cuda",
                      generator=torch.Generator().manual_seed(0))


def seed_everything(seed, device):
    if device == "cuda":
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        if not torch.cuda.is_available():
            raise RuntimeError("A working CUDA device is required for this run")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device == "cuda":
        torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(2 if device == "cuda" else 6)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    # Preserve the M0 adaptive-pooling layer. PyTorch reports CUDA operations
    # without a deterministic backward implementation as warnings.
    torch.use_deterministic_algorithms(True, warn_only=True)


def augment(images):
    count = len(images)
    rng = torch.rand((7, count), device=images.device)
    apply = rng[0] < AUGMENTATION["probability"]
    signed = (2 * rng[1:] - 1) * apply
    angle = signed[0] * math.radians(AUGMENTATION["rotation_deg"])
    scale = 1 + signed[1] * AUGMENTATION["scale_fraction"]
    s, c = angle.sin() * scale, angle.cos() * scale
    dx, dy = signed[2:4] * (2 * AUGMENTATION["translation_fraction"])
    affine = torch.stack((c, -s, dx, s, c, dy), dim=1).reshape(count, 2, 3)
    grid = F.affine_grid(affine, images.shape, align_corners=False)
    spatial = F.grid_sample(images, grid, padding_mode="border", align_corners=False)
    spatial = torch.where(apply[:, None, None, None], spatial, images)
    brightness = signed[4, :, None, None, None] * AUGMENTATION["brightness_delta"]
    contrast = 1 + signed[5, :, None, None, None] * AUGMENTATION["contrast_delta"]
    return ((spatial - .5) * contrast + .5 + brightness).clamp_(0, 1)


def prepare_batch(raw, device, norm, use_augmentation=False):
    images, labels = raw
    images = images.to(device, non_blocking=True).permute(0, 3, 1, 2).float().div_(255)
    if use_augmentation:
        images = augment(images)
    mean, std = norm
    images = ((images - mean) / std).contiguous(memory_format=torch.channels_last)
    return images, labels.to(device, non_blocking=True)


def norm_tensors(preprocess, device):
    return tuple(torch.tensor(preprocess["stats"][key], device=device).view(1, 3, 1, 1)
                 for key in ("mean", "std"))


def sync(device):
    if device == "cuda":
        torch.cuda.synchronize()


@torch.inference_mode()
def evaluate(model, batches, norm, device, amp=False, limit=None):
    model.eval()
    all_targets, all_predictions = [], []
    loss_sum = torch.zeros((), device=device)
    for index, raw in enumerate(batches):
        if limit is not None and index >= limit:
            break
        images, targets = prepare_batch(raw, device, norm)
        with torch.autocast(device, enabled=amp, dtype=torch.float16):
            logits = model(images)
            loss_sum += F.cross_entropy(logits, targets, reduction="sum")
        all_targets.append(targets)
        all_predictions.append(logits.argmax(1))
    targets = torch.cat(all_targets).cpu().numpy()
    predictions = torch.cat(all_predictions).cpu().numpy()
    evaluation = report(matrix(targets, predictions))
    evaluation["loss"] = loss_sum.item() / len(targets)
    if not math.isfinite(evaluation["loss"]):
        raise RuntimeError("Validation produced non-finite loss")
    return evaluation, targets, predictions


def train_epoch(model, batches, optimizer, scaler, norm, device, amp, use_augmentation, limit=None):
    model.train()
    loss_sum = torch.zeros((), device=device)
    count, steps = 0, 0
    for index, raw in enumerate(batches):
        if limit is not None and index >= limit:
            break
        images, targets = prepare_batch(raw, device, norm, use_augmentation)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device, enabled=amp, dtype=torch.float16):
            loss = F.cross_entropy(model(images), targets)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        loss_sum += loss.detach() * len(targets)
        count += len(targets)
        steps += 1
    average = loss_sum.item() / count
    if not math.isfinite(average):
        raise RuntimeError("Training produced non-finite loss")
    return {"loss": average, "steps": steps, "samples": count}


def resources(device):
    memory = psutil.Process().memory_info()
    result = {"process_peak_rss_bytes": getattr(memory, "peak_wset", memory.rss)}
    if device == "cuda":
        result.update(peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                      peak_reserved_bytes=torch.cuda.max_memory_reserved())
        try:
            row = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=memory.used,temperature.gpu", "--format=csv,noheader,nounits"],
                text=True, timeout=5).splitlines()[0]
            result["device_snapshot_mib"], result["device_snapshot_temperature_c"] = map(int, row.split(","))
        except (OSError, ValueError, IndexError, subprocess.SubprocessError):
            pass
    return result


def provenance():
    if sha256(MANIFEST) != MANIFEST_HASH:
        raise ValueError("Manifest mismatch")
    data = read_json(CACHE / "provenance.json")
    verify_cache(data)
    return data


def cuda_receipt(data):
    seed_everything(42, "cuda")
    torch.cuda.reset_peak_memory_stats()
    model = make_model("E1").to("cuda", memory_format=torch.channels_last)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001)
    norm = norm_tensors(data["preprocess"], "cuda")
    batch = next(iter(loader("train", 32, 0, torch.Generator().manual_seed(42), "cuda")))
    images, labels = prepare_batch(batch, "cuda", norm)
    finite_tensor_value = (torch.arange(1, 17, device="cuda").float().square().sum()).item()
    before = next(model.parameters()).detach().clone()
    optimizer.zero_grad(set_to_none=True)
    loss = F.cross_entropy(model(images), labels)
    loss.backward()
    finite = all(param.grad is not None and param.grad.isfinite().all().item() for param in model.parameters())
    optimizer.step()
    delta = (next(model.parameters()) - before).detach().abs().max().item()
    if not (math.isfinite(loss.item()) and finite and delta > 0 and finite_tensor_value == 1496):
        raise RuntimeError("CUDA FP32 readiness failed")
    return {"status": "PASS", "gpu": torch.cuda.get_device_name(), "torch": str(torch.__version__),
            "cuda_build": torch.version.cuda, "cudnn": torch.backends.cudnn.version(),
            "compute_capability": list(torch.cuda.get_device_capability()), "tensor_sum": finite_tensor_value,
            "fp32_loss": loss.item(), "finite_gradients": finite, "max_first_parameter_delta": delta,
            **resources("cuda")}


def pilot(data, device, single=False):
    seed_everything(42, device)
    norm = norm_tensors(data["preprocess"], device)
    modes = [(32, 0, False, "E1"), (64, 0, False, "E1"), (128, 0, False, "E1"),
             (128, 2, True, "E3"), (128, 0, True, "E3"), (128, 0, True, "E2"),
             (128, 0, True, "E1")]
    if single or device == "cpu":
        modes = [(32, 0, False, "E1"), (64, 0, False, "E3")]
    results = []
    for batch, workers, amp, exp in modes:
        candidate = {"batch": batch, "workers": workers, "amp": amp, "experiment": exp}
        model = make_model(exp).to(device, memory_format=torch.channels_last)
        optimizer = torch.optim.AdamW(model.parameters(), lr=.001)
        scaler = torch.amp.GradScaler("cuda", enabled=amp, init_scale=1024)
        try:
            train_batches = loader("train", batch, workers, torch.Generator().manual_seed(42), device)
            valid_batches = loader("val", batch, workers, None, device)
            train_epoch(model, train_batches, optimizer, scaler, norm, device, amp, exp != "E1", limit=3)
            evaluate(model, valid_batches, norm, device, amp, limit=2)
            if device == "cuda":
                torch.cuda.reset_peak_memory_stats()
            sync(device)
            start = time.perf_counter()
            trained = train_epoch(model, train_batches, optimizer, scaler, norm, device, amp,
                                  exp != "E1", limit=18 if device == "cuda" else 8)
            sync(device)
            middle = time.perf_counter()
            validated, _, _ = evaluate(model, valid_batches, norm, device, amp, limit=8)
            sync(device)
            end = time.perf_counter()
            train_rate = trained["samples"] / (middle - start)
            val_rate = validated["n"] / (end - middle)
            candidate.update(status="PASS", train_samples=trained["samples"], val_samples=validated["n"],
                             train_samples_s=train_rate, val_samples_s=val_rate,
                             estimate_epoch_s=DEV_COUNTS["train"] / train_rate + DEV_COUNTS["val"] / val_rate,
                             scaler_final=scaler.get_scale(), **resources(device))
        except (RuntimeError, OSError) as exc:
            candidate.update(status="FAIL", error=type(exc).__name__, message=str(exc).splitlines()[0])
        results.append(candidate)
        if "train_batches" in locals():
            del train_batches
        if "valid_batches" in locals():
            del valid_batches
        del optimizer, model
        if device == "cuda":
            torch.cuda.empty_cache()
    return {"device": device, "candidates": results, "official_test": "NOT_RUN"}


def save_torch(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def rng_state(generator, device):
    kind, values, position, has_gauss, gauss = np.random.get_state()
    return {"python": random.getstate(), "numpy": (kind, values.tolist(), position, has_gauss, gauss),
            "torch": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state_all() if device == "cuda" else [],
            "sampler": generator.get_state()}


def restore_rng(state, generator, device):
    random.setstate(state["python"])
    kind, values, position, has_gauss, gauss = state["numpy"]
    np.random.set_state((kind, np.array(values, np.uint32), position, has_gauss, gauss))
    torch.set_rng_state(state["torch"])
    if device == "cuda":
        torch.cuda.set_rng_state_all(state["cuda"])
    generator.set_state(state["sampler"])


def run(experiment, seed, config, directory, resume=False, pause_after=None):
    data = provenance()
    device = config["device"]
    config_hash = digest_json(config)
    run_identity = {"experiment": experiment, "seed": seed, "config_sha256": config_hash,
                    "preprocess_sha256": data["preprocess_sha256"], "manifest_sha256": MANIFEST_HASH,
                    "torch": str(torch.__version__)}
    last_path = directory / "last.pt"
    if last_path.exists() != resume:
        raise ValueError("Use --resume for an existing run, or a fresh output directory")
    seed_everything(seed, device)
    generator = torch.Generator().manual_seed(seed)
    train_batches = loader("train", config["batch"], config["workers"], generator, device)
    valid_batches = loader("val", config["batch"], config["workers"], None, device)
    model = make_model(experiment).to(device, memory_format=torch.channels_last)
    parameters = sum(param.numel() for param in model.parameters())
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["lr"], weight_decay=config["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, config["epochs"], eta_min=config["min_lr"])
    scaler = torch.amp.GradScaler("cuda", enabled=config["amp"], init_scale=1024)
    norm = norm_tensors(data["preprocess"], device)
    history, best, current = [], None, 0
    if resume:
        saved = torch.load(last_path, weights_only=True, map_location="cpu")
        if saved["identity"] != run_identity:
            raise ValueError("Resume identity differs from current run")
        model.load_state_dict(saved["state_dict"])
        optimizer.load_state_dict(saved["optimizer"])
        scheduler.load_state_dict(saved["scheduler"])
        scaler.load_state_dict(saved["scaler"])
        restore_rng(saved["rng"], generator, device)
        current, best, history = saved["epoch"], saved["best"], saved["history"]

    version = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    while current < config["epochs"] and (best is None or current - best["epoch"] < config["patience"]):
        current += 1
        if device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        lr = optimizer.param_groups[0]["lr"]
        trained = train_epoch(model, train_batches, optimizer, scaler, norm, device, config["amp"],
                              experiment != "E1")
        middle = time.perf_counter()
        validation, targets, predictions = evaluate(model, valid_batches, norm, device, config["amp"])
        end = time.perf_counter()
        scheduler.step()
        row = {"epoch": current, "lr": lr, "train_loss": trained["loss"], "optimizer_batches": trained["steps"],
               "train_samples": trained["samples"], "train_seconds": middle - start,
               "validation_seconds": end - middle, "scaler": scaler.get_scale(),
               **{f"val_{key}": validation[key] for key in ("loss", "accuracy", "macro_f1")},
               **resources(device)}
        history.append(row)
        if best is None or validation["macro_f1"] > best["validation"]["macro_f1"]:
            errors = np.flatnonzero(targets != predictions)[:24].tolist()
            best = {"epoch": current, "validation": validation,
                    "validation_errors": [{"val_index": i, "actual": int(targets[i]),
                                           "prediction": int(predictions[i])} for i in errors],
                    "state_dict": {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}}
        save_torch(last_path, {"identity": run_identity, "epoch": current, "best": best, "history": history,
                               "state_dict": model.state_dict(), "optimizer": optimizer.state_dict(),
                               "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict(),
                               "rng": rng_state(generator, device)})
        print(json.dumps({"experiment": experiment, "seed": seed, **row}), flush=True)
        if pause_after == current:
            return None

    best_path = directory / "best.pt"
    save_torch(best_path, {"model_version": MODEL_VERSION, "architecture_id": ARCHITECTURES[experiment],
                           "labels": list(LABELS), "preprocess": data["preprocess"],
                           "archive_sha256": SOURCE_HASHES, "config": config, **run_identity,
                           "epoch": best["epoch"], "state_dict": best["state_dict"]})
    result = {**run_identity, "run_id": directory.name, "source_commit": version, "device": device,
              "gpu": torch.cuda.get_device_name() if device == "cuda" else None,
              "best_epoch": best["epoch"], "epochs": current, "parameters": parameters,
              "steps": sum(row["optimizer_batches"] for row in history),
              "sampled_seconds": sum(row["train_seconds"] + row["validation_seconds"] for row in history),
              "stop_reason": "budget" if current == config["epochs"] else "patience",
              "history": history, "validation": best["validation"], "validation_errors": best["validation_errors"],
              "best_checkpoint": best_path.as_posix(), "best_checkpoint_sha256": sha256(best_path),
              "resume_checkpoint_sha256": sha256(last_path)}
    write_json(directory / "run.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("cuda")
    measured = commands.add_parser("pilot")
    measured.add_argument("--device", choices=("cpu", "cuda"), required=True)
    measured.add_argument("--single", action="store_true")
    training = commands.add_parser("run")
    training.add_argument("experiment", choices=tuple(ARCHITECTURES))
    training.add_argument("seed", type=int)
    training.add_argument("--config", type=Path, default=Path("experiments/m1_sign.json"))
    training.add_argument("--resume", action="store_true")
    training.add_argument("--pause-after", type=int)
    args = parser.parse_args()
    if args.command == "cuda":
        receipt = cuda_receipt(provenance())
        write_json(RESULTS / "cuda.json", receipt)
        print(json.dumps(receipt, indent=2))
    elif args.command == "pilot":
        receipt = pilot(provenance(), args.device, args.single)
        write_json(RESULTS / f"pilot_{args.device}.json", receipt)
        print(json.dumps(receipt, indent=2))
    else:
        run(args.experiment, args.seed, read_json(args.config),
            RUNS / f"{args.experiment}-seed{args.seed}", args.resume, args.pause_after)


if __name__ == "__main__":
    main()
