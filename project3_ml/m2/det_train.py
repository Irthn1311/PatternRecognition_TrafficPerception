"""Train and select the generic sign detector using only the GTSDB development cohort."""
import argparse
import math
import time

import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F

from perception_core.detectors import (D0_PATH, D1_ID, D1_PATH, HEIGHT, MOBILE_INIT, STRIDE, WIDTH,
                                       CenterSign, CocoDetector, Resize, decode_sign, sign_inputs)
from project3_ml.gtsrb import sha256
from project3_ml.m1.data import read_json, write_json
from project3_ml.m1.train import resources, save_torch, seed_everything
from project3_ml.m2.det_metrics import coco_ap, tune_thresholds
from project3_ml.m2.detection_data import COCO_CLASSES, read_frame
from project3_ml.m2.lights_data import CACHE, RESULTS

CLASSES = ["traffic_sign"]


def precomputed_targets(rows):
    heatmaps = np.zeros((len(rows), HEIGHT // STRIDE, WIDTH // STRIDE), np.float32)
    counts = 0
    centers = []
    for i, row in enumerate(rows):
        transform = geometry(row)
        objects = {}
        for gt in row["boxes"]:
            a, b, c, d = transform.forward(gt["xyxy"])
            w, h = (c - a) / STRIDE, (d - b) / STRIDE
            x, y = (a + c) / (2 * STRIDE), (b + d) / (2 * STRIDE)
            col, line = int(x), int(y)
            if (line, col) in objects:
                counts += 1
                continue
            sigma = min(3., max(.7, math.sqrt(w * h) / 4))
            radius = math.ceil(3 * sigma)
            y_indices = np.arange(max(0, line - radius), min(heatmaps.shape[1], line + radius + 1))
            x_indices = np.arange(max(0, col - radius), min(heatmaps.shape[2], col + radius + 1))
            g = np.exp(-((y_indices[:, None] - line) ** 2 + (x_indices - col) ** 2) / (2 * sigma ** 2))
            patch = np.ix_(y_indices, x_indices)
            heatmaps[i][patch] = np.maximum(heatmaps[i][patch], g)
            objects[(line, col)] = (math.log(w), math.log(h), x - col, y - line)
        centers.append(objects)
    return heatmaps, centers, counts


def geometry(row):
    w, h = row["width"], row["height"]
    factor = min(WIDTH / w, HEIGHT / h)
    nw, nh = round(w * factor), round(h * factor)
    return Resize(nw / w, nh / h, (WIDTH - nw) // 2, (HEIGHT - nh) // 2)


def labels_for(heatmaps, centers, indices, device):
    locations, values = [], []
    for position, index in enumerate(indices):
        for (y, x), target in centers[index].items():
            locations.append((position, y, x))
            values.append(target)
    return (torch.from_numpy(heatmaps[indices]).to(device),
            torch.tensor(locations, dtype=torch.long, device=device).reshape(-1, 3),
            torch.tensor(values, dtype=torch.float32, device=device).reshape(-1, 4))


def detection_loss(logits, boxes, labels):
    heat, indices, target = labels
    logits = logits.float()
    prob = logits.sigmoid()
    peak = heat == 1.
    scale = torch.where(peak, (1 - prob).square(), prob.square() * (1 - heat).pow(4))
    focal = (F.binary_cross_entropy_with_logits(logits, peak.float(), reduction="none") * scale).sum()
    if not len(indices):
        return focal
    b, y, x = indices.unbind(1)
    selected = boxes[b, :, y, x].float()
    predicted = torch.cat([selected[:, :2], selected[:, 2:].sigmoid()], dim=1)
    return focal / len(indices) + 2 * F.smooth_l1_loss(predicted, target)


def cached_images(rows):
    photos = []
    for row in rows:
        with Image.open(CACHE / "gtsdb" / f"{row['id']:05}.png") as image:
            photos.append(np.array(image))
    return np.stack(photos)


@torch.inference_mode()
def development_predictions(model, rows, images, device):
    model.eval()
    output = {}
    for i, row in enumerate(rows):
        center, boxes = model(sign_inputs(images[i:i + 1], device))
        output[row["id"]] = decode_sign(center[0], boxes[0], geometry(row), (row["width"], row["height"]))
    return output


def train(epochs, device):
    manifest_path = CACHE / "gtsdb_manifest.json"
    digest = sha256(manifest_path)
    audit = read_json(RESULTS / "gtsdb_data.json")
    assert digest == audit["manifest_sha256"]
    rows = read_json(manifest_path)
    train_rows, val_rows = ([row for row in rows if row["split"] == split] for split in ("train", "val"))
    images, val_images = cached_images(train_rows), cached_images(val_rows)
    heatmaps, centers, collisions = precomputed_targets(train_rows)
    seed_everything(42, device)
    amp = device == "cuda"

    def new():
        model = CenterSign(MOBILE_INIT).to(device, memory_format=torch.channels_last)
        backbone, head = [], []
        for name, param in model.named_parameters():
            (backbone if name.startswith("stage") else head).append(param)
        optimizer = torch.optim.AdamW([{"params": backbone, "lr": .00025}, {"params": head, "lr": .001}])
        scaler = torch.amp.GradScaler("cuda", enabled=amp, init_scale=512)
        return model, optimizer, scaler

    def update(model, optimizer, scaler, indices, augment):
        batch = sign_inputs(images[indices], device)
        if augment:
            delta = (torch.rand(len(batch), 1, 1, 1, device=device) * 2 - 1) * .12
            batch = batch * (1 + delta) + delta
        labels = labels_for(heatmaps, centers, indices, device)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device, enabled=amp, dtype=torch.float16):
            logits, boxes = model(batch)
            loss = detection_loss(logits, boxes, labels)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        scalar = loss.item()
        if not math.isfinite(scalar):
            raise RuntimeError("Non-finite D1 loss")
        return scalar

    pilots = []
    for batch in (1, 2, 4) if amp else (2,):
        try:
            if amp:
                torch.cuda.reset_peak_memory_stats()
            model, optimizer, scaler = new()
            started = time.perf_counter()
            losses = [update(model, optimizer, scaler, np.arange(batch) + i * batch, False) for i in range(3)]
            pilots.append({"batch": batch, "status": "PASS", "losses": losses,
                           "seconds": time.perf_counter() - started, **resources(device)})
        except torch.cuda.OutOfMemoryError:
            pilots.append({"batch": batch, "status": "FAIL", "reason": "CUDA OOM"})
        finally:
            model = optimizer = scaler = None
            if amp:
                torch.cuda.empty_cache()
    candidates = [row["batch"] for row in pilots if row["status"] == "PASS"]
    if not candidates:
        raise RuntimeError("No feasible D1 batch")
    batch = max(candidates)
    seed_everything(42, device)
    if amp:
        torch.cuda.reset_peak_memory_stats()
    config = {"epochs": epochs, "train_n": len(images), "val_n": len(val_images), "batch": batch, "amp": amp,
              "optimizer": "AdamW", "lr_backbone": .00025, "lr_head": .001, "seed": 42,
              "model": D1_ID, "init": "ImageNet pretrained torchvision MobileNetV3 Small",
              "pretrained_sha256": sha256(MOBILE_INIT), "device": device, "targets": "Focal heatmap and log size/offset",
              "augment": "Global channel-shared contrast/intensity change (+/-0.12)",
              "selection": "Best development COCO AP50; tie COCO AP50:95 then earlier epoch",
              "collision_exclusions": collisions}
    model, optimizer, scaler = new()
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs)
    sampler = np.random.default_rng(42)
    history, best, best_predictions = [], None, None
    for epoch in range(1, epochs + 1):
        start = time.perf_counter()
        model.train()
        order = sampler.permutation(len(images))
        losses = [update(model, optimizer, scaler, order[i:i + batch], True) for i in range(0, len(images), batch)]
        schedule.step()
        preds = development_predictions(model, val_rows, val_images, device)
        ap = coco_ap(val_rows, preds, CLASSES)["traffic_sign"]
        stats = {"epoch": epoch, "loss": float(np.mean(losses)), "steps": len(losses), "seconds": time.perf_counter() - start,
                 **ap, **resources(device)}
        history.append(stats)
        if best is None or (stats["ap50"], stats["ap50_95"]) > (best["ap50"], best["ap50_95"]):
            best, best_predictions = stats, preds
            save_torch(D1_PATH, {"model_id": D1_ID, "input_wh": [WIDTH, HEIGHT], "manifest_sha256": digest,
                                 "seed": 42, "epoch": epoch, "config": config,
                                 "state_dict": {key: value.cpu() for key, value in model.state_dict().items()}})
        print(stats, flush=True)
    threshold = tune_thresholds(val_rows, best_predictions, CLASSES)
    result = {"status": "PASS", "pilots": pilots, "config": config, "history": history, "best": best,
              "validation_threshold": threshold, "manifest_sha256": digest,
              "checkpoint": D1_PATH.as_posix(), "checkpoint_sha256": sha256(D1_PATH)}
    write_json(RESULTS / "d1_validation.json", result)


def d0_dev(device):
    audit = read_json(RESULTS / "coco_data.json")
    manifest = CACHE / "coco_manifest.json"
    assert sha256(manifest) == audit["manifest_sha256"]
    rows = [row for row in read_json(manifest) if row["split"] == "val"]
    torch.set_num_threads(2)
    model = CocoDetector(D0_PATH, device)
    digest = sha256(D0_PATH)
    if not digest.startswith("a79551df"):
        raise ValueError("D0 weights SHA does not match official identifier")
    started = time.perf_counter()
    predictions = {row["id"]: model.detect(read_frame(row)) for row in rows}
    classes = list(COCO_CLASSES.values())
    output = {"manifest_sha256": sha256(manifest), "checkpoint_sha256": digest,
              "device": device, "ap": coco_ap(rows, predictions, classes),
              "thresholds": tune_thresholds(rows, predictions, classes), "n": len(rows),
              "seconds": time.perf_counter() - started, "checkpoint": D0_PATH.as_posix()}
    write_json(RESULTS / "d0_validation.json", output)
    print(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", choices=("D0", "D1"))
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--epochs", type=int, default=12)
    args = parser.parse_args()
    d0_dev(args.device) if args.experiment == "D0" else train(args.epochs, args.device)
