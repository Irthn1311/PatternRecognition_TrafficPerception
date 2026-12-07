"""Run the bounded SignCNN smoke on official training data only."""
import argparse
import csv
import json
import re
import time
from pathlib import Path
from zipfile import ZipFile

import psutil
import torch
from PIL import Image
from torch import nn
from torch.utils.data import Dataset

from perception_core.sign import DEFAULT_STATS, MODEL_ID, SIZE, SignCNN, load_sign, normalize, pixels
from project3_ml.gtsrb import LABELS, TRAIN, sha256


class GTSRB(Dataset):
    def __init__(self, manifest, archive, split, stats=None):
        if split not in {"train", "val"} or archive.name != TRAIN:
            raise ValueError("Dataset only supports development splits from the official training ZIP")
        with manifest.open(newline="", encoding="utf-8") as stream:
            self.rows = [row for row in csv.DictReader(stream) if row["split"] == split]
        if not self.rows:
            raise ValueError(f"No manifest rows for {split}")
        self.archive = archive
        self.stats = DEFAULT_STATS if stats is None else stats

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        return self.__getitems__([index])[0]

    def __getitems__(self, indices):
        with ZipFile(self.archive) as archive:
            return [self._read(archive, index) for index in indices]

    def _read(self, archive, index):
        row = self.rows[index]
        name = row["image_path"]
        if not re.search(r"/\d{5}/\d{5}_\d{5}\.ppm$", name):
            raise ValueError(f"Unexpected official training member: {name}")
        with archive.open(name) as stream, Image.open(stream) as image:
            x1, y1, x2, y2 = (int(row[key]) for key in ("x1", "y1", "x2", "y2"))
            tensor = normalize(pixels(image.crop((x1, y1, x2, y2))), self.stats)
        return tensor, int(row["class_id"])


def run_smoke(manifest: Path, archive: Path, output: Path, evidence: Path,
              device_name="auto", steps=80, seed=42):
    if steps < 2:
        raise ValueError("At least two updates are required")
    start = time.perf_counter()
    torch.set_num_threads(2)
    torch.manual_seed(seed)
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu")
                          if device_name == "auto" else device_name)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    dataset = GTSRB(manifest, archive, "train")
    # 32 distinct physical signs, eight each across four classes.
    counts = dict.fromkeys((1, 12, 13, 14), 0)
    chosen, groups = [], set()
    for index, row in enumerate(dataset.rows):
        label, group = int(row["class_id"]), row["group"]
        if label in counts and counts[label] < 8 and group not in groups:
            groups.add(group)
            counts[label] += 1
            chosen.append(index)
    if len(chosen) != 32:
        raise ValueError(f"Insufficient pilot samples per class: {counts}")
    data, labels = zip(*dataset.__getitems__(chosen))
    images = torch.stack(data)
    targets = torch.tensor(labels, device=device)
    stats = {"mean": images.mean((0, 2, 3)).tolist(),
             "std": images.std((0, 2, 3), unbiased=False).tolist()}
    inputs = normalize(images, stats).to(device)
    model = SignCNN().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss()
    losses = []
    train_start = time.perf_counter()
    for _ in range(steps):
        optimizer.zero_grad(set_to_none=True)
        loss = criterion(model(inputs), targets)
        if not loss.isfinite():
            raise RuntimeError("Non-finite training loss")
        loss.backward()
        if any(p.grad is None or not torch.isfinite(p.grad).all().item() for p in model.parameters()):
            raise RuntimeError("Missing or non-finite gradient")
        optimizer.step()
        losses.append(loss.item())
    train_seconds = time.perf_counter() - train_start
    model = model.cpu().eval()
    cpu_inputs = inputs.cpu()
    with torch.inference_mode():
        expected = model(cpu_inputs)
    accuracy = (expected.argmax(1) == targets.cpu()).float().mean().item()
    if losses[-1] >= losses[0] or accuracy < 0.95:
        raise RuntimeError(f"Overfit gate failed after {steps} updates: "
                           f"loss {losses[0]:.6f} -> {losses[-1]:.6f}, accuracy {accuracy:.3f}")
    digest = sha256(manifest)
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model_id": MODEL_ID, "size": SIZE, "labels": list(LABELS), "stats": stats,
                "state_dict": model.state_dict(), "manifest_sha256": digest, "seed": seed}, output)
    restored, restored_stats = load_sign(output)
    with torch.inference_mode():
        actual = restored(cpu_inputs)
    torch.testing.assert_close(expected, actual, atol=0, rtol=0)
    if stats != restored_stats:
        raise RuntimeError("Normalization roundtrip mismatch")
    process = psutil.Process().memory_info()
    summary = {"model_id": MODEL_ID, "device": str(device), "torch": torch.__version__,
               "torch_cuda_build": torch.version.cuda, "cuda_available": torch.cuda.is_available(),
               "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
               "seed": seed, "train_rows": len(dataset), "batch_size": len(chosen),
               "distinct_sign_tracks": len(groups), "batch_classes": counts, "steps": steps,
               "train_batch_accuracy": accuracy, "losses": losses, "stats_pilot_train_only": stats,
               "roundtrip_max_logit_delta": (actual - expected).abs().max().item(),
               "manifest_sha256": digest, "checkpoint": output.as_posix(),
               "checkpoint_sha256": sha256(output), "process_rss_bytes": process.rss,
               "process_peak_rss_bytes": getattr(process, "peak_wset", None),
               "train_seconds": train_seconds, "total_seconds": time.perf_counter() - start,
               "gpu_peak_allocated_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None,
               "gpu_peak_reserved_bytes": torch.cuda.max_memory_reserved(device) if device.type == "cuda" else None,
               "official_test": "NOT_RUN"}
    evidence.parent.mkdir(parents=True, exist_ok=True)
    evidence.write_text(json.dumps(summary, indent=2) + "\n")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path("datasets/manifests/gtsrb_m0.csv"))
    parser.add_argument("--archive", type=Path, default=Path("datasets/downloads") / TRAIN)
    parser.add_argument("--output", type=Path, default=Path("checkpoints/m0/signcnn.pt"))
    parser.add_argument("--evidence", type=Path, default=Path("results/m0/sign_smoke.json"))
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--steps", type=int, default=80)
    args = parser.parse_args()
    print(json.dumps(run_smoke(args.manifest, args.archive, args.output, args.evidence, args.device,
                               args.steps), indent=2))
