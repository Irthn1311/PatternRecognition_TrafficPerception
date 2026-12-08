"""Train and validation-select LightCNN and the HSV rule on CARLA only."""
import argparse
import itertools
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F

from perception_core.light import LIGHT_LABELS, MODEL_ID, make_light, prepare_lights
from project3_ml.gtsrb import sha256
from project3_ml.m1.data import read_json, write_json
from project3_ml.m1.train import resources, save_torch, seed_everything
from project3_ml.m2.lights_data import CACHE, RESULTS

RUN = Path("runs/m2")
LIGHT_PATH = Path("checkpoints/m2/light.pt")
SEEDS = (42, 43, 44)


def scores(labels, predictions):
    count = len(LIGHT_LABELS)
    confusion = np.bincount(labels * count + predictions, minlength=count ** 2).reshape(count, count)
    support = confusion.sum(1)
    called = confusion.sum(0)
    diag = confusion.diagonal()

    def divide(x, y):
        return np.divide(x, y, out=np.zeros(count), where=y > 0)

    precision, recall, f1 = divide(diag, called), divide(diag, support), divide(2 * diag, support + called)
    return {"n": int(confusion.sum()), "accuracy": float(diag.sum() / confusion.sum()),
            "macro_f1": float(f1.mean()), "confusion": confusion.tolist(),
            "false_green": int(called[2] - diag[2]), "false_red": int(called[0] - diag[0]),
            "unsafe_red_as_green": int(confusion[0, 2]), "false_accept_unknown_or_negative": int(confusion[3:, :3].sum()),
            "per_class": {label: {"precision": float(precision[i]), "recall": float(recall[i]),
                                  "f1": float(f1[i]), "support": int(support[i])}
                          for i, label in enumerate(LIGHT_LABELS)}}


def hsv_features(images, sat, bright):
    hsv = np.stack([np.array(Image.fromarray(x).convert("HSV")) for x in images])
    h, s, v = hsv.transpose(3, 0, 1, 2)
    lit = (s >= sat) & (v >= bright)
    masks = [lit & ((h <= 13) | (h >= 244)), lit & (h > 13) & (h <= 49), lit & (h >= 53) & (h <= 130)]
    area = np.stack([m.mean(axis=(1, 2)) for m in masks], axis=1)
    return area, (v > bright).mean(axis=(1, 2))


def hsv_rule(area, brightness, minimum, dominance, cover):
    top = area.argmax(1)
    high = area.max(1)
    second = np.partition(area, 1, axis=1)[:, 1]
    clear = (high >= minimum) & (high >= dominance * np.maximum(second, .001)) & (high < cover)
    return np.where(clear, top, np.where((brightness > .50) | (second > .05), 4, 3))


def tune_hsv(images, labels):
    best = None
    for sat, bright in itertools.product((85, 140), (110, 155, 195)):
        area, brightness = hsv_features(images, sat, bright)
        for minimum, dominance, cover in itertools.product((.008, .02, .04), (1.25, 1.8), (.20, .40)):
            pred = hsv_rule(area, brightness, minimum, dominance, cover)
            metric = scores(labels, pred)
            if best is None or metric["macro_f1"] > best["validation"]["macro_f1"]:
                best = {"saturation": sat, "value": bright, "minimum": minimum, "dominance": dominance,
                        "cover": cover, "validation": metric}
    return best


def probabilities(model, images, stats, device):
    with torch.inference_mode():
        return np.concatenate([model(prepare_lights(chunk, stats, device)).softmax(1).cpu().numpy()
                               for chunk in np.array_split(images, max(1, (len(images) + 127) // 128))])


def rejection(probs, labels, threshold):
    ids = probs.argmax(1)
    strong = (ids < 3) & (probs.max(1) >= threshold)
    return {"threshold": threshold, "coverage": float(strong.mean()),
            "accepted_accuracy": float((ids[strong] == labels[strong]).mean()) if strong.any() else None,
            "false_accept": int(np.sum(strong & (labels >= 3))),
            "red_as_green": int(np.sum(strong & (labels == 0) & (ids == 2)))}


def train(epochs, device):
    audit = read_json(RESULTS / "carla_data.json")
    subsets = {}
    for split in ("train", "val"):
        path = CACHE / f"carla_{split}.npz"
        if sha256(path) != audit["cache_sha256"][split]:
            raise ValueError("Light development cache drift")
        subsets[split] = np.load(path, allow_pickle=False)
    train_x, train_y = (subsets["train"][key] for key in ("images", "labels"))
    val_x, val_y = (subsets["val"][key] for key in ("images", "labels"))
    stats = {"mean": (train_x.mean(axis=(0, 1, 2)) / 255).tolist(),
             "std": (train_x.std(axis=(0, 1, 2)) / 255).tolist()}
    y_counts = np.bincount(train_y, minlength=5)
    weights = np.sqrt(y_counts.max() / y_counts)
    weights = torch.tensor(weights / weights.mean(), device=device, dtype=torch.float32)
    baseline = tune_hsv(val_x, val_y)
    config = {"epochs": epochs, "device": device, "batch": 128, "lr": .001, "optimizer": "AdamW",
              "seeds": list(SEEDS), "imbalance": "sqrt inverse class support weighted cross entropy",
              "augment": "RGB channels share affine brightness +/-0.06, contrast +/-0.12; no hue change"}
    records = []
    selected_best = None
    for seed in SEEDS:
        seed_everything(seed, device)
        if device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        model = make_light().to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=config["lr"])
        sampler = np.random.default_rng(seed)
        best, history = None, []
        for epoch in range(1, epochs + 1):
            start = time.perf_counter()
            losses = []
            model.train()
            for indices in np.array_split(sampler.permutation(len(train_y)), (len(train_y) + 127) // 128):
                x = torch.as_tensor(train_x[indices], device=device).float().div_(255)
                change = torch.rand((len(x), 2, 1, 1, 1), device=device) * 2 - 1
                x = ((x - .5) * (1 + .12 * change[:, 0]) + .5 + .06 * change[:, 1]).clamp_(0, 1)
                mean, std = (torch.tensor(stats[key], device=device).view(1, 1, 1, 3) for key in ("mean", "std"))
                logits = model(((x - mean) / std).permute(0, 3, 1, 2).contiguous())
                labels = torch.as_tensor(train_y[indices], device=device, dtype=torch.long)
                loss = F.cross_entropy(logits, labels, weight=weights)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                losses.append(loss.detach())
            model.eval()
            p = probabilities(model, val_x, stats, device)
            result = scores(val_y, p.argmax(1))
            loss = torch.stack(losses).mean().item()
            if not np.isfinite(loss):
                raise RuntimeError("Non-finite light training loss")
            history.append({"epoch": epoch, "train_loss": loss, "val_macro_f1": result["macro_f1"],
                            "seconds": time.perf_counter() - start})
            print(f"L1 seed {seed} epoch {epoch} macro-F1 {result['macro_f1']:.4f}", flush=True)
            if best is None or result["macro_f1"] > best["validation"]["macro_f1"]:
                best = {"validation": result, "epoch": epoch, "probabilities": p,
                        "state": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}}
        grid = [rejection(best["probabilities"], val_y, t) for t in (.45, .55, .65, .75, .85, .9, .95)]
        eligible = [row for row in grid if row["accepted_accuracy"] is not None and row["accepted_accuracy"] >= .95
                    and row["false_accept"] <= .05 * (val_y >= 3).sum()]
        operating = max(eligible, key=lambda row: row["coverage"]) if eligible else grid[-1]
        artifact = {"model_id": MODEL_ID, "labels": list(LIGHT_LABELS), "size_hw": [64, 32], "normalization": stats,
                    "seed": seed, "epoch": best["epoch"], "state_dict": best["state"],
                    "threshold": operating["threshold"], "config": config, "manifest_sha256": audit["manifest_sha256"]}
        path = RUN / f"light_seed{seed}.pt"
        save_torch(path, artifact)
        records.append({"seed": seed, "best_epoch": best["epoch"], "validation": best["validation"], "history": history,
                        "rejection_curve": grid, "operating": operating, "validation_rejection_target_met": bool(eligible),
                        "checkpoint": path.as_posix(), "sha256": sha256(path), **resources(device)})
        if selected_best is None or best["validation"]["macro_f1"] > selected_best[0]:
            selected_best = best["validation"]["macro_f1"], artifact
    save_torch(LIGHT_PATH, selected_best[1])
    report = {"config": config, "stats": stats, "L0": baseline, "L1": records,
              "selected_seed": selected_best[1]["seed"], "selected_sha256": sha256(LIGHT_PATH),
              "checkpoint": LIGHT_PATH.as_posix(), "parameters": sum(p.numel() for p in make_light().parameters()),
              "train_class_weights": weights.tolist(), "heldout_evaluated": False}
    write_json(RESULTS / "light_validation.json", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--device", default="cuda", choices=("cuda", "cpu"))
    args = parser.parse_args()
    train(args.epochs, args.device)
