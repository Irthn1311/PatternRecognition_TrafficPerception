"""H4 Scaling (T4 Resolution/Tiling, T5 Data Scale, T6 TPNet-M), Specialists (Sign/Light), and LightCNN."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
import random
import time

import numpy as np
from PIL import Image, ImageEnhance
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision.ops import batched_nms

from project3_ml.gtsrb import sha256
from project3_ml.m2.det_metrics import coco_ap, match, tune_thresholds
from project3_ml.m2r.metrics import fine_report
from perception_core.light import LIGHT_LABELS, MODEL_ID as LIGHT_MODEL_ID, LightModel, make_light, roi_pixels
from perception_core.sign_m1 import load_m1
from perception_core.sign import predict_sign
from project3_ml.tpnet.config import COARSE_CLASSES, DEFAULT_NORM, GENERAL_SIX, TPNET_M, TPNET_S
from project3_ml.tpnet.geometry import generate_tiles, letterbox_image
from project3_ml.tpnet.model import TPNet, decode_predictions
from project3_ml.tpnet.train import evaluate_loader, make_config, seed_everything, train_tpnet

PROCESSED = Path("datasets/processed/m2h")
RESULTS = Path("results/m2h")
RUNS = Path("runs/m2h/h4")
CKPTS = Path("checkpoints/m2h/h4")


def make_tiled_train_rows(rows: list[dict], tile_size: int = 640, overlap: float = 0.20, keep_empty_prob: float = 0.25) -> list[dict]:
    """Expand full frames into overlapping tiles for small-object specialist training."""
    rng = random.Random(2026)
    tiled = []
    for row in rows:
        w, h = int(row["width"]), int(row["height"])
        for t_idx, (x1, y1, x2, y2) in enumerate(generate_tiles(w, h, tile_size=tile_size, overlap=overlap)):
            # Check if any GT box overlaps this tile meaningfully
            has_pos = False
            for b in row["boxes"]:
                bx1, by1, bx2, by2 = b["xyxy"]
                ix1, iy1 = max(x1, bx1), max(y1, by1)
                ix2, iy2 = min(x2, bx2), min(y2, by2)
                if ix2 > ix1 + 2 and iy2 > iy1 + 2:
                    old_a = max((bx2 - bx1) * (by2 - by1), 1.0)
                    if ((ix2 - ix1) * (iy2 - iy1)) / old_a >= 0.35:
                        has_pos = True
                        break
            if has_pos or rng.random() < keep_empty_prob:
                t_row = dict(row)
                t_row["id"] = f"{row['id']}_t{t_idx}"
                t_row["tile_window"] = [x1, y1, x2, y2]
                tiled.append(t_row)
    return tiled


@torch.inference_mode()
def evaluate_tiled_specialist(
    model: TPNet,
    rows: list[dict],
    category: str,
    tile_wh: tuple[int, int],
    tile_size: int = 640,
    overlap: float = 0.20,
    include_full_frame: bool = True,
    score_floor: float = 0.01,
    nms_thresh: float = 0.45,
    max_det: int = 100,
    norm_stats: dict | None = None,
) -> tuple[dict, dict]:
    """Run overlapping tile + optional full-frame inference and cross-tile class-aware NMS."""
    model.eval()
    device = next(model.parameters()).device
    norm = norm_stats or DEFAULT_NORM
    mean = np.asarray(norm["mean"], dtype=np.float32).reshape(3, 1, 1)
    std = np.asarray(norm["std"], dtype=np.float32).reshape(3, 1, 1)
    cls_id = COARSE_CLASSES.index(category)
    use_bf16 = (device.type == "cuda" and torch.cuda.is_bf16_supported())

    predictions = {}
    for row in rows:
        with Image.open(row["file"]) as raw:
            img = raw.convert("RGB")
        orig_w, orig_h = img.size
        windows = generate_tiles(orig_w, orig_h, tile_size=tile_size, overlap=overlap)
        if include_full_frame:
            windows = [(0, 0, orig_w, orig_h)] + windows

        tensors, infos = [], []
        for wx1, wy1, wx2, wy2 in windows:
            crop = img.crop((wx1, wy1, wx2, wy2))
            canvas, info = letterbox_image(crop, tile_wh)
            arr = (np.asarray(canvas, dtype=np.float32).transpose(2, 0, 1) / 255.0 - mean) / std
            tensors.append(torch.from_numpy(arr))
            infos.append(info)

        batch_t = torch.stack(tensors, dim=0).to(device)
        with torch.amp.autocast("cuda", enabled=(device.type == "cuda" and use_bf16), dtype=torch.bfloat16):
            outs = model(batch_t)
        decoded = decode_predictions(outs, infos, score_thresh=score_floor, nms_thresh=nms_thresh,
                                     max_det=max_det, allowed_classes=[cls_id])

        all_b, all_s = [], []
        for (wx1, wy1, wx2, wy2), pred in zip(windows, decoded):
            if pred["boxes"].numel() == 0:
                continue
            boxes = pred["boxes"].clone()
            scores = pred["scores"].clone()
            is_tile = not (wx1 == 0 and wy1 == 0 and wx2 == orig_w and wy2 == orig_h)
            if is_tile:
                # Filter predictions censored right on an interior tile seam (2px margin)
                keep_seam = torch.ones(len(boxes), dtype=torch.bool, device=boxes.device)
                if wx1 > 0:
                    keep_seam &= boxes[:, 0] > 2.0
                if wx2 < orig_w:
                    keep_seam &= boxes[:, 2] < (wx2 - wx1 - 2.0)
                if wy1 > 0:
                    keep_seam &= boxes[:, 1] > 2.0
                if wy2 < orig_h:
                    keep_seam &= boxes[:, 3] < (wy2 - wy1 - 2.0)
                boxes = boxes[keep_seam]
                scores = scores[keep_seam]
            if boxes.numel() == 0:
                continue
            boxes[:, [0, 2]] += float(wx1)
            boxes[:, [1, 3]] += float(wy1)
            boxes[:, [0, 2]] = boxes[:, [0, 2]].clamp(0.0, float(orig_w))
            boxes[:, [1, 3]] = boxes[:, [1, 3]].clamp(0.0, float(orig_h))
            all_b.append(boxes)
            all_s.append(scores)

        if not all_b:
            predictions[row["id"]] = []
            continue
        b_cat = torch.cat(all_b, dim=0)
        s_cat = torch.cat(all_s, dim=0)
        l_cat = torch.zeros(len(s_cat), dtype=torch.int64, device=device)
        keep = batched_nms(b_cat, s_cat, l_cat, nms_thresh)[:max_det]
        predictions[row["id"]] = [
            {"xyxy": b, "score": float(s), "class": category}
            for b, s in zip(b_cat[keep].cpu().tolist(), s_cat[keep].cpu().tolist())
        ]

    ap = coco_ap(rows, predictions, [category])[category]
    tuned = tune_thresholds(rows, predictions, [category])[category]
    op = match(rows, predictions, [category], {category: tuned["threshold"]})[category]
    return {
        "ap50": round(ap["ap50"], 5) if ap["ap50"] is not None else None,
        "ap50_95": round(ap["ap50_95"], 5) if ap["ap50_95"] is not None else None,
        "tuned_threshold": tuned["threshold"],
        "dev_f1": round(tuned["development_f1"], 5),
        "tp": op["tp"], "fp": op["fp"], "gt": op["gt"],
        "recall": round(op["recall"], 5) if op["recall"] is not None else None,
        "precision": round(op["precision"], 5) if op["precision"] is not None else None,
    }, predictions


def run_general_scaling(variant: str = "T3") -> dict:
    """T4 (Resolution 640x384 vs 960x576), T5 (Data Scale 4k -> 12k), T6 (TPNet-S vs TPNet-M)."""
    train_12k = json.loads((PROCESSED / "coco_train_12k.json").read_text(encoding="utf-8"))
    val_1k = json.loads((PROCESSED / "coco_dev_1k.json").read_text(encoding="utf-8"))
    out = {}

    # T5: TPNet-S @ 640x384 on 12k (60 epochs)
    print("[H4] T5: TPNet-S 640x384 on COCO 12k (60 epochs)...", flush=True)
    ckpt_s12k = CKPTS / "tpnet_s_coco12k_640.pt"
    rec_s12k = train_tpnet(
        train_12k, val_1k, eval_classes=list(GENERAL_SIX),
        run_dir=RUNS / "t5_s_12k_640", ckpt_best_path=ckpt_s12k,
        arch="tpnet-s", variant=variant, k_max=3, out_wh=(640, 384),
        epochs=60, batch_size=32, lr=1.5e-3, warmup_epochs=3, seed=42,
        num_workers=6, eval_interval=5, augment=True, allow_hflip=True, resume=True,
    )
    out["t5_s_12k_640"] = {k: rec_s12k[k] for k in ("params", "macs", "elapsed_sec", "peak_reserved_mib", "best_epoch", "best_val_macro_ap50", "best_checkpoint", "best_checkpoint_sha256")}

    # T4: TPNet-S @ 960x576 on 12k (60 epochs)
    print("[H4] T4: TPNet-S 960x576 on COCO 12k (60 epochs)...", flush=True)
    ckpt_s960 = CKPTS / "tpnet_s_coco12k_960.pt"
    rec_s960 = train_tpnet(
        train_12k, val_1k, eval_classes=list(GENERAL_SIX),
        run_dir=RUNS / "t4_s_12k_960", ckpt_best_path=ckpt_s960,
        arch="tpnet-s", variant=variant, k_max=3, out_wh=(960, 576),
        epochs=60, batch_size=16, grad_accum=2, lr=1.5e-3, warmup_epochs=3, seed=42,
        num_workers=6, eval_interval=5, augment=True, allow_hflip=True, resume=True,
    )
    out["t4_s_12k_960"] = {k: rec_s960[k] for k in ("params", "macs", "elapsed_sec", "peak_reserved_mib", "best_epoch", "best_val_macro_ap50", "best_checkpoint", "best_checkpoint_sha256")}

    # T6: TPNet-M @ 960x576 on 12k (60 epochs)
    print("[H4] T6: TPNet-M 960x576 on COCO 12k (60 epochs)...", flush=True)
    ckpt_m960 = CKPTS / "tpnet_m_coco12k_960.pt"
    rec_m960 = train_tpnet(
        train_12k, val_1k, eval_classes=list(GENERAL_SIX),
        run_dir=RUNS / "t6_m_12k_960", ckpt_best_path=ckpt_m960,
        arch="tpnet-m", variant=variant, k_max=3, out_wh=(960, 576),
        epochs=60, batch_size=16, grad_accum=2, lr=1.2e-3, warmup_epochs=3, seed=42,
        num_workers=6, eval_interval=5, augment=True, allow_hflip=True, resume=True,
    )
    out["t6_m_12k_960"] = {k: rec_m960[k] for k in ("params", "macs", "elapsed_sec", "peak_reserved_mib", "best_epoch", "best_val_macro_ap50", "best_checkpoint", "best_checkpoint_sha256")}
    return out


def run_sign_specialist(parent_ckpt: Path, arch: str = "tpnet-m", variant: str = "T3") -> dict:
    """Adapt own scratch-trained TPNet general model into a high-res GTSDB traffic_sign specialist."""
    gtsdb_train = json.loads((PROCESSED / "gtsdb_train.json").read_text(encoding="utf-8"))
    gtsdb_dev = json.loads((PROCESSED / "gtsdb_dev.json").read_text(encoding="utf-8"))

    # Full-frame 1280x768 adaptation (no horizontal flip for direction-sensitive signs!)
    print("[H4] Training TPNet-Sign specialist (1280x768, 480 GTSDB train, 80 epochs)...", flush=True)
    ckpt_sign = CKPTS / "tpnet_sign_1280.pt"
    rec = train_tpnet(
        gtsdb_train, gtsdb_dev, eval_classes=["traffic_sign"],
        run_dir=RUNS / "specialist_sign_1280", ckpt_best_path=ckpt_sign,
        arch=arch, variant=variant, k_max=3, out_wh=(1280, 768),
        epochs=80, batch_size=8, grad_accum=2, lr=5e-4, warmup_epochs=5, seed=42,
        num_workers=4, eval_interval=5, augment=True, allow_hflip=False,
        init_from_own_ckpt=parent_ckpt, resume=True,
    )

    # Evaluate full-frame AND tiled inference on GTSDB dev (120 frames)
    loaded = torch.load(ckpt_sign, map_location="cpu", weights_only=True)
    model = TPNet(make_config(arch, variant)).cuda()
    model.load_state_dict(loaded["state_dict"], strict=True)

    ap_ff, preds_ff = evaluate_loader(model, gtsdb_dev, out_wh=(1280, 768), eval_classes=["traffic_sign"],
                                      device=torch.device("cuda"), batch_size=8, num_workers=2)
    tuned_ff = tune_thresholds(gtsdb_dev, preds_ff, ["traffic_sign"])["traffic_sign"]
    op_ff = match(gtsdb_dev, preds_ff, ["traffic_sign"], {"traffic_sign": tuned_ff["threshold"]})["traffic_sign"]

    tiled_eval, _ = evaluate_tiled_specialist(
        model, gtsdb_dev, category="traffic_sign", tile_wh=(640, 640), tile_size=704, overlap=0.20, include_full_frame=True
    )

    return {
        "parent_checkpoint": str(parent_ckpt),
        "checkpoint": str(ckpt_sign),
        "checkpoint_sha256": rec["best_checkpoint_sha256"],
        "elapsed_sec": rec["elapsed_sec"],
        "best_epoch": rec["best_epoch"],
        "full_frame_1280_dev": {
            "ap50": round(ap_ff["macro_ap50"], 5),
            "ap50_95": round(ap_ff["macro_ap50_95"], 5),
            "threshold": tuned_ff["threshold"],
            "recall": round(op_ff["recall"], 5),
            "precision": round(op_ff["precision"], 5),
            "tp": op_ff["tp"], "fp": op_ff["fp"], "gt": op_ff["gt"],
        },
        "tiled_plus_full_dev": tiled_eval,
    }


def run_light_specialist(parent_ckpt: Path, arch: str = "tpnet-m", variant: str = "T3") -> dict:
    """Adapt own scratch-trained TPNet general model into a tiled Bosch traffic_light specialist."""
    bosch_train = json.loads((PROCESSED / "bosch_train.json").read_text(encoding="utf-8"))
    bosch_dev = json.loads((PROCESSED / "bosch_dev.json").read_text(encoding="utf-8"))
    # Train on 640x640 overlapping tiles (0.20 overlap) to resolve tiny traffic lights!
    tiled_train = make_tiled_train_rows(bosch_train, tile_size=640, overlap=0.20, keep_empty_prob=0.15)
    print(f"[H4] Training TPNet-Light specialist ({len(tiled_train)} tiles from {len(bosch_train)} Bosch train frames, 45 epochs)...", flush=True)
    ckpt_light = CKPTS / "tpnet_light_tiled.pt"
    # Validate on first 200 dev frames during training for speed, then full dev evaluation with tiling
    rec = train_tpnet(
        tiled_train, bosch_dev[:200], eval_classes=["traffic_light"],
        run_dir=RUNS / "specialist_light_tiled", ckpt_best_path=ckpt_light,
        arch=arch, variant=variant, k_max=3, out_wh=(640, 640),
        epochs=45, batch_size=16, grad_accum=2, lr=5e-4, warmup_epochs=3, seed=42,
        num_workers=6, eval_interval=5, augment=True, allow_hflip=True,
        init_from_own_ckpt=parent_ckpt, crop_window_key="tile_window", resume=True,
    )

    loaded = torch.load(ckpt_light, map_location="cpu", weights_only=True)
    model = TPNet(make_config(arch, variant)).cuda()
    model.load_state_dict(loaded["state_dict"], strict=True)
    dev_eval, _ = evaluate_tiled_specialist(
        model, bosch_dev, category="traffic_light", tile_wh=(640, 640), tile_size=640, overlap=0.20, include_full_frame=True
    )
    return {
        "parent_checkpoint": str(parent_ckpt),
        "checkpoint": str(ckpt_light),
        "checkpoint_sha256": rec["best_checkpoint_sha256"],
        "train_frames": len(bosch_train),
        "train_tiles": len(tiled_train),
        "dev_frames": len(bosch_dev),
        "elapsed_sec": rec["elapsed_sec"],
        "best_epoch": rec["best_epoch"],
        "bosch_dev_tiled": dev_eval,
    }


def _map_bosch_label(raw_label: str) -> int:
    lbl = raw_label.casefold()
    if lbl == "red":
        return 0
    if lbl == "yellow":
        return 1
    if lbl == "green":
        return 2
    # off, redleft, greenright, etc. -> non-actionable / unknown (index 3)
    return 3


class LightCropDataset(Dataset):
    def __init__(self, images: np.ndarray, labels: np.ndarray, mean: np.ndarray, std: np.ndarray, augment: bool = False):
        self.images = images
        self.labels = labels
        self.mean = mean.reshape(3, 1, 1)
        self.std = std.reshape(3, 1, 1)
        self.augment = augment

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int):
        img = self.images[idx]
        if self.augment:
            pil = Image.fromarray(img)
            if random.random() < 0.5:
                pil = pil.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            # Brightness/contrast ONLY — NEVER hue shift!
            if random.random() < 0.6:
                pil = ImageEnhance.Brightness(pil).enhance(random.uniform(0.75, 1.25))
                pil = ImageEnhance.Contrast(pil).enhance(random.uniform(0.80, 1.20))
            img = np.asarray(pil, dtype=np.uint8)
        arr = (img.astype(np.float32).transpose(2, 0, 1) / 255.0 - self.mean) / self.std
        return torch.from_numpy(arr), int(self.labels[idx])


def _extract_bosch_crops(rows: list[dict], perturb: bool = False) -> tuple[np.ndarray, np.ndarray]:
    rng = random.Random(2026)
    crops, labels = [], []
    for row in rows:
        if not row["boxes"]:
            continue
        with Image.open(row["file"]) as raw:
            img = raw.convert("RGB")
        w, h = img.size
        for b in row["boxes"]:
            x1, y1, x2, y2 = b["xyxy"]
            bw, bh = x2 - x1, y2 - y1
            if bw < 2 or bh < 2:
                continue
            lbl = _map_bosch_label(b["label"])
            # Clean crop
            px1, py1 = max(0, int(round(x1))), max(0, int(round(y1)))
            px2, py2 = min(w, int(round(x2))), min(h, int(round(y2)))
            if px2 > px1 and py2 > py1:
                crops.append(roi_pixels(img.crop((px1, py1, px2, py2))))
                labels.append(lbl)
            # Detector-like perturbed crop for training robustness (especially yellow/red!)
            if perturb and (lbl in (0, 1) or rng.random() < 0.5):
                dx = rng.uniform(-0.15, 0.15) * bw
                dy = rng.uniform(-0.15, 0.15) * bh
                sx = rng.uniform(0.88, 1.22)
                sy = rng.uniform(0.88, 1.22)
                cx, cy = 0.5 * (x1 + x2) + dx, 0.5 * (y1 + y2) + dy
                nw, nh = bw * sx, bh * sy
                qx1, qy1 = max(0, int(round(cx - 0.5 * nw))), max(0, int(round(cy - 0.5 * nh)))
                qx2, qy2 = min(w, int(round(cx + 0.5 * nw))), min(h, int(round(cy + 0.5 * nh)))
                if qx2 > qx1 and qy2 > qy1:
                    crops.append(roi_pixels(img.crop((qx1, qy1, qx2, qy2))))
                    labels.append(lbl)
    return np.asarray(crops, dtype=np.uint8), np.asarray(labels, dtype=np.int64)


def run_lightcnn_h4() -> dict:
    """Train/adapt LightCNN on expanded Bosch train crops + CARLA train negatives/unknown across 3 seeds."""
    bosch_train = json.loads((PROCESSED / "bosch_train.json").read_text(encoding="utf-8"))
    bosch_dev = json.loads((PROCESSED / "bosch_dev.json").read_text(encoding="utf-8"))

    # Load existing CARLA train & val arrays + stats from M2
    carla_tr = np.load("datasets/processed/m2/carla_train.npz")
    carla_va = np.load("datasets/processed/m2/carla_val.npz")
    carla_tr_x, carla_tr_y = carla_tr["images"], carla_tr["labels"]
    carla_va_x, carla_va_y = carla_va["images"], carla_va["labels"]
    base_ckpt = torch.load("checkpoints/m2/light.pt", map_location="cpu", weights_only=True)
    stats = base_ckpt["normalization"]
    mean = np.asarray(stats["mean"], dtype=np.float32)
    std = np.asarray(stats["std"], dtype=np.float32)

    print("[H4] Extracting expanded Bosch train/dev light crops...", flush=True)
    b_tr_x, b_tr_y = _extract_bosch_crops(bosch_train, perturb=True)
    b_va_x, b_va_y = _extract_bosch_crops(bosch_dev, perturb=False)

    # Combine Bosch real crops + balanced CARLA train retention (all 5 classes including unknown & not_traffic_light)
    rng = np.random.default_rng(2026)
    carla_keep = []
    for c in range(5):
        idx = np.where(carla_tr_y == c)[0]
        take = min(len(idx), 1500 if c in (3, 4) else 800)
        if take > 0:
            carla_keep.append(rng.choice(idx, size=take, replace=False))
    carla_idx = np.concatenate(carla_keep)

    tr_x = np.concatenate([b_tr_x, carla_tr_x[carla_idx]], axis=0)
    tr_y = np.concatenate([b_tr_y, carla_tr_y[carla_idx]], axis=0)

    # Class weights inversely proportional to sqrt(count) to boost yellow/red without destabilizing
    counts = np.bincount(tr_y, minlength=5).astype(np.float32)
    weights = (counts.sum() / np.maximum(counts, 1.0)) ** 0.5
    weights = weights / weights.mean()

    device = torch.device("cuda")
    seed_results = []
    for seed in (42, 43, 44):
        seed_everything(seed)
        model = make_light().to(device)
        # Initialize from own scratch-trained M2 CARLA LightCNN
        model.load_state_dict(base_ckpt["state_dict"], strict=True)
        opt = torch.optim.AdamW(model.parameters(), lr=8e-4, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=25)
        crit = nn.CrossEntropyLoss(weight=torch.tensor(weights, device=device))
        loader = DataLoader(LightCropDataset(tr_x, tr_y, mean, std, augment=True), batch_size=128, shuffle=True, num_workers=4)

        best_score = -1.0
        best_state = None
        for ep in range(25):
            model.train()
            for x, y in loader:
                x, y = x.to(device), y.to(device)
                opt.zero_grad(set_to_none=True)
                loss = crit(model(x), y)
                loss.backward()
                opt.step()
            sched.step()

            # Eval Bosch dev R/Y/G macro-F1
            model.eval()
            with torch.no_grad():
                bx = torch.from_numpy((b_va_x.astype(np.float32).transpose(0, 3, 1, 2) / 255.0 - mean.reshape(1, 3, 1, 1)) / std.reshape(1, 3, 1, 1)).to(device)
                logits = []
                for i in range(0, len(bx), 256):
                    logits.append(model(bx[i:i + 256]).cpu())
                preds = torch.cat(logits, dim=0).argmax(1).numpy()
            f1s = []
            for c in (0, 1, 2):
                tp = int(((preds == c) & (b_va_y == c)).sum())
                fp = int(((preds == c) & (b_va_y != c)).sum())
                fn = int(((preds != c) & (b_va_y == c)).sum())
                f1s.append(2 * tp / max(2 * tp + fp + fn, 1))
            score = float(np.mean(f1s))
            if score > best_score:
                best_score = score
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        model.load_state_dict(best_state)
        model.eval()
        # Tune rejection threshold on Bosch dev for zero red->green & low false-accept on off/unknown
        with torch.no_grad():
            bx = torch.from_numpy((b_va_x.astype(np.float32).transpose(0, 3, 1, 2) / 255.0 - mean.reshape(1, 3, 1, 1)) / std.reshape(1, 3, 1, 1)).to(device)
            b_probs = torch.cat([model(bx[i:i + 256]).softmax(1).cpu() for i in range(0, len(bx), 256)], dim=0)
            cx = torch.from_numpy((carla_va_x.astype(np.float32).transpose(0, 3, 1, 2) / 255.0 - mean.reshape(1, 3, 1, 1)) / std.reshape(1, 3, 1, 1)).to(device)
            c_preds = torch.cat([model(cx[i:i + 256]).argmax(1).cpu() for i in range(0, len(cx), 256)], dim=0).numpy()

        c_f1s = []
        for c in range(5):
            tp = int(((c_preds == c) & (carla_va_y == c)).sum())
            fp = int(((c_preds == c) & (carla_va_y != c)).sum())
            fn = int(((c_preds != c) & (carla_va_y == c)).sum())
            c_f1s.append(2 * tp / max(2 * tp + fp + fn, 1))
        carla_val_f1 = float(np.mean(c_f1s))

        # Threshold selection on Bosch dev
        b_conf, b_pred = b_probs.max(1)
        b_conf_np, b_pred_np = b_conf.numpy(), b_pred.numpy()
        best_thr = 0.85
        for thr in (0.70, 0.75, 0.80, 0.85, 0.90, 0.95):
            acc_mask = (b_pred_np < 3) & (b_conf_np >= thr)
            red_as_green = int(((b_va_y == 0) & acc_mask & (b_pred_np == 2)).sum())
            off_false_acc = int(((b_va_y == 3) & acc_mask).sum())
            off_tot = max(int((b_va_y == 3).sum()), 1)
            if red_as_green == 0 and (off_false_acc / off_tot) <= 0.10:
                best_thr = thr
                break

        ckpt_path = CKPTS / f"lightcnn_h4_s{seed}.pt"
        torch.save({
            "model_id": LIGHT_MODEL_ID,
            "labels": list(LIGHT_LABELS),
            "threshold": best_thr,
            "size_hw": [64, 32],
            "normalization": stats,
            "seed": seed,
            "init_provenance": {"type": "own_carla_lightcnn_bosch_h4_adaptation", "external_pretrained": False},
            "state_dict": best_state,
        }, ckpt_path)

        acc_mask = (b_pred_np < 3) & (b_conf_np >= best_thr)
        per_state_rec = {}
        for idx_s, name_s in ((0, "red"), (1, "yellow"), (2, "green")):
            tot_s = int((b_va_y == idx_s).sum())
            hit_s = int(((b_va_y == idx_s) & acc_mask & (b_pred_np == idx_s)).sum())
            per_state_rec[name_s] = {"correct": hit_s, "gt": tot_s, "recall": round(hit_s / max(tot_s, 1), 5)}

        seed_results.append({
            "seed": seed,
            "bosch_dev_ryg_macro_f1": round(best_score, 5),
            "carla_val_macro_f1": round(carla_val_f1, 5),
            "threshold": best_thr,
            "bosch_dev_accepted_per_state": per_state_rec,
            "bosch_dev_red_as_green": int(((b_va_y == 0) & acc_mask & (b_pred_np == 2)).sum()),
            "bosch_dev_off_false_accept": int(((b_va_y == 3) & acc_mask).sum()),
            "bosch_dev_off_total": int((b_va_y == 3).sum()),
            "checkpoint": str(ckpt_path),
            "checkpoint_sha256": sha256(ckpt_path),
        })

    f1s = [r["bosch_dev_ryg_macro_f1"] for r in seed_results]
    best_seed_rec = max(seed_results, key=lambda r: r["bosch_dev_ryg_macro_f1"])
    return {
        "train_bosch_crops": len(b_tr_y),
        "train_carla_crops": len(carla_idx),
        "dev_bosch_crops": len(b_va_y),
        "seeds": seed_results,
        "bosch_dev_ryg_f1_mean": round(float(np.mean(f1s)), 5),
        "bosch_dev_ryg_f1_sd": round(float(np.std(f1s, ddof=1)), 5),
        "selected": best_seed_rec,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["general", "sign", "light", "lightcnn", "all"], default="all")
    parser.add_argument("--variant", default="T3")
    args = parser.parse_args()

    RESULTS.mkdir(parents=True, exist_ok=True)
    RUNS.mkdir(parents=True, exist_ok=True)
    CKPTS.mkdir(parents=True, exist_ok=True)

    out_path = RESULTS / "h4_results.json"
    report = json.loads(out_path.read_text(encoding="utf-8")) if out_path.exists() else {}
    report["timestamp_utc"] = datetime.now(timezone.utc).isoformat()

    if args.stage in ("general", "all"):
        report["general_scaling"] = run_general_scaling(variant=args.variant)
        out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    # Select best general checkpoint (TPNet-M vs TPNet-S) for specialist initialization
    best_arch = "tpnet-m"
    best_gen_ckpt = CKPTS / "tpnet_m_coco12k_960.pt"
    if "general_scaling" in report:
        s_ap = report["general_scaling"]["t4_s_12k_960"]["best_val_macro_ap50"] or 0.0
        m_ap = report["general_scaling"]["t6_m_12k_960"]["best_val_macro_ap50"] or 0.0
        if s_ap > m_ap:
            best_arch = "tpnet-s"
            best_gen_ckpt = CKPTS / "tpnet_s_coco12k_960.pt"
    report["selected_general"] = {"arch": best_arch, "checkpoint": str(best_gen_ckpt)}

    if args.stage in ("sign", "all"):
        report["sign_specialist"] = run_sign_specialist(best_gen_ckpt, arch=best_arch, variant=args.variant)
        out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    if args.stage in ("light", "all"):
        report["light_specialist"] = run_light_specialist(best_gen_ckpt, arch=best_arch, variant=args.variant)
        out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    if args.stage in ("lightcnn", "all"):
        report["lightcnn_h4"] = run_lightcnn_h4()
        out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
