"""F3 Traffic Light Final Optimization: Fine-tuned TPNet-Light (Quality Head + R/Y/Tiny focus) + Detector-ROI LightCNN."""
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
import random

import numpy as np
from PIL import Image, ImageEnhance
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision.ops import batched_nms

from perception_core.detectors import iou
from perception_core.light import LIGHT_LABELS, MODEL_ID as LIGHT_MODEL_ID, make_light, roi_pixels
from project3_ml.gtsrb import sha256
from project3_ml.m2.det_metrics import coco_ap, match
from project3_ml.m2f.fast_trainer import train_tpnet_f
from project3_ml.m2f.model_f import TPNetQuality, decode_predictions_f
from project3_ml.m2r.metrics import fine_report
from project3_ml.tpnet.config import COARSE_CLASSES, DEFAULT_NORM, TPNET_M
from project3_ml.tpnet.geometry import generate_tiles, letterbox_image
from project3_ml.tpnet.train import seed_everything

PROCESSED_H = Path("datasets/processed/m2h")
RESULTS = Path("results/m2f")
RUNS = Path("runs/m2f/f3_light")
CKPTS = Path("checkpoints/m2f")


def make_state_focused_tiles(rows: list[dict], tile_size: int = 640, overlap: float = 0.25) -> list[dict]:
    """Generate overlapping tiles from Bosch TRAIN, oversampling red/yellow/tiny lights."""
    rng = random.Random(202603)
    tiled = []
    for row in rows:
        w, h = int(row["width"]), int(row["height"])
        for t_idx, (x1, y1, x2, y2) in enumerate(generate_tiles(w, h, tile_size=tile_size, overlap=overlap)):
            has_pos = False
            has_red = False
            has_yellow = False
            has_tiny = False
            for b in row["boxes"]:
                bx1, by1, bx2, by2 = b["xyxy"]
                ix1, iy1 = max(x1, bx1), max(y1, by1)
                ix2, iy2 = min(x2, bx2), min(y2, by2)
                if ix2 > ix1 + 2 and iy2 > iy1 + 2:
                    old_a = max((bx2 - bx1) * (by2 - by1), 1.0)
                    if ((ix2 - ix1) * (iy2 - iy1)) / old_a >= 0.35:
                        has_pos = True
                        lbl = b["label"].casefold()
                        if lbl == "red":
                            has_red = True
                        elif lbl == "yellow":
                            has_yellow = True
                        if min(bx2 - bx1, by2 - by1) < 12.0:
                            has_tiny = True
            if not has_pos:
                if rng.random() < 0.12:
                    t_row = dict(row); t_row["id"] = f"{row['id']}_t{t_idx}"; t_row["tile_window"] = [x1, y1, x2, y2]
                    tiled.append(t_row)
                continue
            reps = 1
            if has_yellow:
                reps = 3
            elif has_red:
                reps = 2
            elif has_tiny and rng.random() < 0.5:
                reps = 2
            for r_i in range(reps):
                t_row = dict(row)
                t_row["id"] = f"{row['id']}_t{t_idx}_r{r_i}"
                t_row["tile_window"] = [x1, y1, x2, y2]
                tiled.append(t_row)
    return tiled


@torch.inference_mode()
def detect_tiled_chunked(
    model: TPNetQuality,
    rows: list[dict],
    tile_wh: tuple[int, int] = (640, 640),
    tile_size: int = 640,
    overlap: float = 0.25,
    include_full_frame: bool = True,
    score_floor: float = 0.01,
    nms_thresh: float = 0.45,
    max_det: int = 100,
    qual_beta: float = 0.5,
    chunk_size: int = 8,
) -> dict:
    """Memory-bounded chunked tiled inference with cross-tile NMS."""
    model.eval()
    device = next(model.parameters()).device
    mean = np.asarray(DEFAULT_NORM["mean"], dtype=np.float32).reshape(3, 1, 1)
    std = np.asarray(DEFAULT_NORM["std"], dtype=np.float32).reshape(3, 1, 1)
    cls_id = COARSE_CLASSES.index("traffic_light")
    predictions = {}

    for row in rows:
        with Image.open(row["file"]) as raw:
            img = raw.convert("RGB")
        orig_w, orig_h = img.size
        windows = generate_tiles(orig_w, orig_h, tile_size=tile_size, overlap=overlap)
        if include_full_frame:
            windows = [(0, 0, orig_w, orig_h)] + windows

        all_b, all_s = [], []
        for s_i in range(0, len(windows), chunk_size):
            w_chunk = windows[s_i:s_i + chunk_size]
            tensors, infos = [], []
            for wx1, wy1, wx2, wy2 in w_chunk:
                canvas, info = letterbox_image(img.crop((wx1, wy1, wx2, wy2)), tile_wh)
                arr = (np.asarray(canvas, dtype=np.float32).transpose(2, 0, 1) / 255.0 - mean) / std
                tensors.append(torch.from_numpy(arr))
                infos.append(info)
            batch_t = torch.stack(tensors, dim=0).to(device)
            with torch.amp.autocast("cuda", enabled=True, dtype=torch.bfloat16):
                outs = model(batch_t)
            decoded = decode_predictions_f(
                outs, infos, score_thresh=score_floor, nms_thresh=nms_thresh,
                max_det=max_det, allowed_classes=[cls_id], qual_beta=qual_beta,
            )
            for (wx1, wy1, wx2, wy2), pred in zip(w_chunk, decoded):
                if pred["boxes"].numel() == 0:
                    continue
                boxes, scores = pred["boxes"].clone(), pred["scores"].clone()
                is_tile = not (wx1 == 0 and wy1 == 0 and wx2 == orig_w and wy2 == orig_h)
                if is_tile:
                    keep = torch.ones(len(boxes), dtype=torch.bool, device=boxes.device)
                    if wx1 > 0: keep &= boxes[:, 0] > 2.0
                    if wx2 < orig_w: keep &= boxes[:, 2] < (wx2 - wx1 - 2.0)
                    if wy1 > 0: keep &= boxes[:, 1] > 2.0
                    if wy2 < orig_h: keep &= boxes[:, 3] < (wy2 - wy1 - 2.0)
                    boxes, scores = boxes[keep], scores[keep]
                if boxes.numel() == 0:
                    continue
                boxes[:, [0, 2]] = (boxes[:, [0, 2]] + float(wx1)).clamp(0.0, float(orig_w))
                boxes[:, [1, 3]] = (boxes[:, [1, 3]] + float(wy1)).clamp(0.0, float(orig_h))
                all_b.append(boxes); all_s.append(scores)

        if not all_b:
            predictions[row["id"]] = []
            continue
        b_cat, s_cat = torch.cat(all_b, dim=0), torch.cat(all_s, dim=0)
        keep = batched_nms(b_cat, s_cat, torch.zeros(len(s_cat), dtype=torch.int64, device=device), nms_thresh)[:max_det]
        predictions[row["id"]] = [
            {"xyxy": b, "score": float(s), "class": "traffic_light"}
            for b, s in zip(b_cat[keep].cpu().tolist(), s_cat[keep].cpu().tolist())
        ]
    return predictions


def _map_bosch_lbl(raw: str) -> int:
    lbl = raw.casefold()
    if lbl == "red": return 0
    if lbl == "yellow": return 1
    if lbl == "green": return 2
    return 3


def _crop_with_pad(img: Image.Image, xyxy: list[float], pad_ratio: float = 0.08) -> np.ndarray | None:
    w, h = img.size
    x1, y1, x2, y2 = xyxy
    bw, bh = x2 - x1, y2 - y1
    if bw < 2 or bh < 2:
        return None
    px1 = max(0, int(round(x1 - pad_ratio * bw)))
    py1 = max(0, int(round(y1 - pad_ratio * bh)))
    px2 = min(w, int(round(x2 + pad_ratio * bw)))
    py2 = min(h, int(round(y2 + pad_ratio * bh)))
    if px2 <= px1 or py2 <= py1:
        return None
    return roi_pixels(img.crop((px1, py1, px2, py2)))


class LightROIDataset(Dataset):
    def __init__(self, images: np.ndarray, labels: np.ndarray, mean: np.ndarray, std: np.ndarray, augment: bool = False):
        self.images, self.labels = images, labels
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
            # Brightness & contrast ONLY (never hue shift!)
            if random.random() < 0.65:
                pil = ImageEnhance.Brightness(pil).enhance(random.uniform(0.70, 1.30))
                pil = ImageEnhance.Contrast(pil).enhance(random.uniform(0.75, 1.25))
            img = np.asarray(pil, dtype=np.uint8)
        arr = (img.astype(np.float32).transpose(2, 0, 1) / 255.0 - self.mean) / self.std
        return torch.from_numpy(arr), int(self.labels[idx])


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    RUNS.mkdir(parents=True, exist_ok=True)
    CKPTS.mkdir(parents=True, exist_ok=True)

    bosch_train = json.loads((PROCESSED_H / "bosch_train.json").read_text(encoding="utf-8"))
    bosch_dev = json.loads((PROCESSED_H / "bosch_dev.json").read_text(encoding="utf-8"))
    h_light_ckpt = Path("checkpoints/m2h/h4/tpnet_light_tiled.pt")
    f_light_ckpt = CKPTS / "tpnet_light_f3.pt"

    # 1. Fine-tune TPNet-Light with Quality Head + Red/Yellow/Tiny focus (12 epochs, single seed 42)
    tiled_train = make_state_focused_tiles(bosch_train, tile_size=640, overlap=0.25)
    print(f"[F3] Fine-tuning TPNet-Light from M2-H ({len(tiled_train)} state-focused tiles, 12 epochs)...", flush=True)
    det_rec = train_tpnet_f(
        tiled_train, bosch_dev[:250], eval_classes=["traffic_light"],
        parent_ckpt=h_light_ckpt, run_dir=RUNS / "tpnet_light_f3", ckpt_best_path=f_light_ckpt,
        cfg=TPNET_M, out_wh=(640, 640), epochs=12, head_warmup_epochs=1,
        batch_size=16, grad_accum=2, lr_backbone=1.2e-4, lr_head=3.5e-4, w_qual=0.5,
        seed=42, num_workers=8, eval_interval=3, allow_hflip=True, crop_window_key="tile_window",
        use_compile=True, resume=True,
    )

    # 2. Evaluate F3 detector on FULL 732-frame Bosch dev across qual_beta in {0.0, 0.5, 1.0}
    loaded_f = torch.load(f_light_ckpt, map_location="cpu", weights_only=True)
    model_f = TPNetQuality(TPNET_M).cuda()
    model_f.load_state_dict(loaded_f["state_dict"], strict=True)

    beta_sweep = {}
    best_beta, best_ap50, best_dev_preds = 0.5, -1.0, None
    for beta in (0.0, 0.5, 1.0):
        preds_b = detect_tiled_chunked(model_f, bosch_dev, tile_size=640, overlap=0.25, qual_beta=beta)
        ap_b = coco_ap(bosch_dev, preds_b, ["traffic_light"])["traffic_light"]
        beta_sweep[str(beta)] = {"ap50": round(ap_b["ap50"], 5), "ap50_95": round(ap_b["ap50_95"], 5)}
        if ap_b["ap50"] > best_ap50:
            best_ap50 = ap_b["ap50"]
            best_beta = beta
            best_dev_preds = preds_b
    print(f"[F3] TPNet-Light F3 Bosch dev sweep: {beta_sweep} -> selected beta={best_beta} (AP50={best_ap50:.5f})", flush=True)

    # Tune detector operating threshold on Bosch dev for high localization recall (>82%) with good precision
    det_thr_sweep = {}
    best_det_thr = 0.25
    best_det_f2 = -1.0
    for thr in (0.15, 0.20, 0.25, 0.30, 0.35, 0.40):
        op = match(bosch_dev, best_dev_preds, ["traffic_light"], {"traffic_light": thr})["traffic_light"]
        r, p = op["recall"] or 0.0, op["precision"] or 0.0
        f2 = (5 * p * r / (4 * p + r)) if (p + r) > 0 else 0.0
        det_thr_sweep[str(thr)] = {"recall": round(r, 5), "precision": round(p, 5), "f2": round(f2, 5), "tp": op["tp"], "fp": op["fp"]}
        if p >= 0.75 and f2 > best_det_f2:
            best_det_f2 = f2
            best_det_thr = thr
    print(f"[F3] Detector threshold sweep: {det_thr_sweep} -> selected det_thr={best_det_thr}", flush=True)

    # 3. Extract REAL detector ROI crops + hard negatives on Bosch TRAIN (2,070 frames ONLY!)
    print("[F3] Running TPNet-Light F3 on Bosch TRAIN (2,070 frames) to harvest real detector ROIs & hard negatives...", flush=True)
    train_preds = detect_tiled_chunked(model_f, bosch_train, tile_size=640, overlap=0.25, qual_beta=best_beta, score_floor=0.15)

    roi_crops, roi_labels = [], []
    rng = random.Random(202603)
    det_matched_cnt = Counter()
    hard_neg_cnt = 0

    for row in bosch_train:
        with Image.open(row["file"]) as raw:
            img = raw.convert("RGB")
        gts = row["boxes"]
        # (a) Real matched detector ROIs + unmatched detector hard negatives
        for pred in train_preds[row["id"]]:
            if pred["score"] < 0.20:
                continue
            overlaps = [(iou(pred["xyxy"], g["xyxy"]), g) for g in gts]
            best_i, best_g = max(overlaps, key=lambda item: item[0], default=(0.0, None))
            crop = _crop_with_pad(img, pred["xyxy"], pad_ratio=0.08)
            if crop is None:
                continue
            if best_i >= 0.35 and best_g is not None:
                lbl = _map_bosch_lbl(best_g["label"])
                roi_crops.append(crop); roi_labels.append(lbl)
                det_matched_cnt[lbl] += 1
                # Extra weight for real detector red/yellow ROIs
                if lbl == 1:
                    roi_crops.append(crop); roi_labels.append(lbl)
            elif best_i < 0.10 and pred["score"] >= 0.25 and hard_neg_cnt < 2500:
                roi_crops.append(crop); roi_labels.append(4)  # not_traffic_light hard negative!
                hard_neg_cnt += 1

        # (b) Supplement GT crops (especially yellow & red with slight detector-like jitter)
        for g in gts:
            lbl = _map_bosch_lbl(g["label"])
            c0 = _crop_with_pad(img, g["xyxy"], pad_ratio=0.08)
            if c0 is not None:
                roi_crops.append(c0); roi_labels.append(lbl)
            if lbl in (0, 1):
                x1, y1, x2, y2 = g["xyxy"]
                bw, bh = x2 - x1, y2 - y1
                reps = 3 if lbl == 1 else 1
                for _ in range(reps):
                    dx, dy = rng.uniform(-0.15, 0.15) * bw, rng.uniform(-0.15, 0.15) * bh
                    sx, sy = rng.uniform(0.85, 1.25), rng.uniform(0.85, 1.25)
                    cx, cy = 0.5 * (x1 + x2) + dx, 0.5 * (y1 + y2) + dy
                    cj = _crop_with_pad(img, [cx - 0.5 * bw * sx, cy - 0.5 * bh * sy, cx + 0.5 * bw * sx, cy + 0.5 * bh * sy], pad_ratio=0.05)
                    if cj is not None:
                        roi_crops.append(cj); roi_labels.append(lbl)

    b_tr_x = np.asarray(roi_crops, dtype=np.uint8)
    b_tr_y = np.asarray(roi_labels, dtype=np.int64)

    # Add CARLA train retention (all 5 classes)
    carla_tr = np.load("datasets/processed/m2/carla_train.npz")
    carla_va = np.load("datasets/processed/m2/carla_val.npz")
    carla_tr_x, carla_tr_y = carla_tr["images"], carla_tr["labels"]
    carla_va_x, carla_va_y = carla_va["images"], carla_va["labels"]

    h_lcnn = torch.load("checkpoints/m2h/h4/lightcnn_h4_s44.pt", map_location="cpu", weights_only=True)
    stats = h_lcnn["normalization"]
    mean = np.asarray(stats["mean"], dtype=np.float32)
    std = np.asarray(stats["std"], dtype=np.float32)

    rng_np = np.random.default_rng(42)
    carla_keep = []
    for c in range(5):
        idx = np.where(carla_tr_y == c)[0]
        take = min(len(idx), 1600 if c in (3, 4) else 900)
        if take > 0:
            carla_keep.append(rng_np.choice(idx, size=take, replace=False))
    carla_idx = np.concatenate(carla_keep)

    tr_x = np.concatenate([b_tr_x, carla_tr_x[carla_idx]], axis=0)
    tr_y = np.concatenate([b_tr_y, carla_tr_y[carla_idx]], axis=0)

    # 4. Fine-tune LightCNN from own M2-H seed 44 checkpoint (single seed 42, 30 epochs)
    seed_everything(42)
    device = torch.device("cuda")
    lcnn = make_light().to(device)
    lcnn.load_state_dict(h_lcnn["state_dict"], strict=True)
    counts = np.bincount(tr_y, minlength=5).astype(np.float32)
    cls_w = (counts.sum() / np.maximum(counts, 1.0)) ** 0.45
    cls_w = cls_w / cls_w.mean()

    opt = torch.optim.AdamW(lcnn.parameters(), lr=6e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=30)
    crit = nn.CrossEntropyLoss(weight=torch.tensor(cls_w, device=device))
    loader = DataLoader(LightROIDataset(tr_x, tr_y, mean, std, augment=True), batch_size=128, shuffle=True, num_workers=4)

    # Pre-extract Bosch dev oracle crops for epoch selection
    dev_oracle_x, dev_oracle_y = [], []
    for row in bosch_dev:
        if not row["boxes"]: continue
        with Image.open(row["file"]) as raw:
            img = raw.convert("RGB")
        for g in row["boxes"]:
            c = _crop_with_pad(img, g["xyxy"], pad_ratio=0.08)
            if c is not None:
                dev_oracle_x.append(c); dev_oracle_y.append(_map_bosch_lbl(g["label"]))
    dev_ox = np.asarray(dev_oracle_x, dtype=np.uint8)
    dev_oy = np.asarray(dev_oracle_y, dtype=np.int64)

    best_f1 = -1.0
    best_state = None
    for ep in range(30):
        lcnn.train()
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            opt.zero_grad(set_to_none=True)
            crit(lcnn(x), y).backward()
            opt.step()
        sched.step()
        lcnn.eval()
        with torch.no_grad():
            bx = torch.from_numpy((dev_ox.astype(np.float32).transpose(0, 3, 1, 2) / 255.0 - mean.reshape(1, 3, 1, 1)) / std.reshape(1, 3, 1, 1)).to(device)
            preds = torch.cat([lcnn(bx[i:i + 256]).argmax(1).cpu() for i in range(0, len(bx), 256)], dim=0).numpy()
        f1s = []
        for c in (0, 1, 2):
            tp = int(((preds == c) & (dev_oy == c)).sum())
            fp = int(((preds == c) & (dev_oy != c)).sum())
            fn = int(((preds != c) & (dev_oy == c)).sum())
            f1s.append(2 * tp / max(2 * tp + fp + fn, 1))
        score = float(np.mean(f1s))
        if score > best_f1:
            best_f1 = score
            best_state = {k: v.cpu().clone() for k, v in lcnn.state_dict().items()}

    lcnn.load_state_dict(best_state)
    lcnn.eval()

    # Check CARLA val retention
    with torch.no_grad():
        cx = torch.from_numpy((carla_va_x.astype(np.float32).transpose(0, 3, 1, 2) / 255.0 - mean.reshape(1, 3, 1, 1)) / std.reshape(1, 3, 1, 1)).to(device)
        c_preds = torch.cat([lcnn(cx[i:i + 256]).argmax(1).cpu() for i in range(0, len(cx), 256)], dim=0).numpy()
    carla_f1 = float(np.mean([
        2 * int(((c_preds == c) & (carla_va_y == c)).sum()) / max(2 * int(((c_preds == c) & (carla_va_y == c)).sum()) + int(((c_preds == c) & (carla_va_y != c)).sum()) + int(((c_preds != c) & (carla_va_y == c)).sum()), 1)
        for c in range(5)
    ]))

    # 5. Evaluate FULL E2E Light pipeline (TPNet-Light F3 + LightCNN F3) on 732-frame Bosch dev
    # Sweep per-state / global acceptance thresholds on dev E2E predictions
    e2e_raw_probs = {}
    for row in bosch_dev:
        cands = [p for p in best_dev_preds[row["id"]] if p["score"] >= best_det_thr][:16]
        if not cands:
            e2e_raw_probs[row["id"]] = []
            continue
        with Image.open(row["file"]) as raw:
            img = raw.convert("RGB")
        crops, valid_cands = [], []
        for p in cands:
            c = _crop_with_pad(img, p["xyxy"], pad_ratio=0.08)
            if c is not None:
                crops.append(c); valid_cands.append(p)
        if not crops:
            e2e_raw_probs[row["id"]] = []
            continue
        arr = (np.asarray(crops, dtype=np.float32).transpose(0, 3, 1, 2) / 255.0 - mean.reshape(1, 3, 1, 1)) / std.reshape(1, 3, 1, 1)
        with torch.no_grad():
            probs = lcnn(torch.from_numpy(arr).to(device)).softmax(1).cpu().numpy()
        e2e_raw_probs[row["id"]] = [(p, pr) for p, pr in zip(valid_cands, probs)]

    def _eval_e2e_thr(thr_red: float, thr_yel: float, thr_grn: float) -> dict:
        thrs = {0: thr_red, 1: thr_yel, 2: thr_grn}
        e2e_preds = {}
        for row in bosch_dev:
            out_r = []
            for p, pr in e2e_raw_probs[row["id"]]:
                idx = int(np.argmax(pr))
                sc = float(pr[idx])
                lbl = LIGHT_LABELS[idx] if (idx < 3 and sc >= thrs[idx]) else None
                out_r.append({"xyxy": p["xyxy"], "class": "traffic_light", "score": p["score"], "label": lbl})
            e2e_preds[row["id"]] = out_r
        return fine_report(bosch_dev, e2e_preds, "traffic_light", lambda b: b["label"].casefold() if b["label"].casefold() in {"red", "yellow", "green"} else None, lambda r, w, h: (w, h))

    best_e2e = None
    best_thrs = (0.75, 0.70, 0.75)
    best_obj = -1.0
    for tr in (0.60, 0.70, 0.80):
        for ty in (0.55, 0.65, 0.75):
            for tg in (0.65, 0.75, 0.85):
                rep = _eval_e2e_thr(tr, ty, tg)
                if rep["red_as_green"] > 0:
                    continue
                rec = rep["end_to_end_recall"] or 0.0
                prec = rep["end_to_end_precision"] or 0.0
                acc_p = rep["accepted_precision_all"] or 0.0
                if acc_p < 0.82:
                    continue
                f1 = (2 * rec * prec / (rec + prec)) if (rec + prec) > 0 else 0.0
                if f1 > best_obj:
                    best_obj = f1
                    best_thrs = (tr, ty, tg)
                    best_e2e = rep

    if best_e2e is None:
        best_thrs = (0.75, 0.75, 0.75)
        best_e2e = _eval_e2e_thr(*best_thrs)

    lcnn_ckpt = CKPTS / "lightcnn_f3.pt"
    torch.save({
        "model_id": LIGHT_MODEL_ID,
        "labels": list(LIGHT_LABELS),
        "threshold": best_thrs[2],
        "per_state_thresholds": {"red": best_thrs[0], "yellow": best_thrs[1], "green": best_thrs[2]},
        "pad_ratio": 0.08,
        "size_hw": [64, 32],
        "normalization": stats,
        "seed": 42,
        "init_provenance": {
            "type": "own_lightcnn_m2f_detector_roi_adaptation",
            "parent_checkpoint": "checkpoints/m2h/h4/lightcnn_h4_s44.pt",
            "parent_sha256": sha256(Path("checkpoints/m2h/h4/lightcnn_h4_s44.pt")),
            "external_pretrained": False,
        },
        "state_dict": best_state,
    }, lcnn_ckpt)

    summary = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "detector": {
            "checkpoint": f_light_ckpt.as_posix(),
            "checkpoint_sha256": sha256(f_light_ckpt),
            "train_tiles": len(tiled_train),
            "elapsed_sec": det_rec["elapsed_sec"],
            "best_epoch": det_rec["best_epoch"],
            "beta_sweep": beta_sweep,
            "selected_qual_beta": best_beta,
            "selected_det_threshold": best_det_thr,
            "det_threshold_sweep": det_thr_sweep,
        },
        "lightcnn_f3": {
            "checkpoint": lcnn_ckpt.as_posix(),
            "checkpoint_sha256": sha256(lcnn_ckpt),
            "detector_matched_train_rois": dict(det_matched_cnt),
            "detector_hard_negatives": hard_neg_cnt,
            "total_train_crops": int(len(tr_y)),
            "bosch_dev_oracle_ryg_f1": round(best_f1, 5),
            "carla_val_macro_f1": round(carla_f1, 5),
            "selected_per_state_thresholds": {"red": best_thrs[0], "yellow": best_thrs[1], "green": best_thrs[2]},
        },
        "bosch_dev_e2e_f3": {
            "localization_recall": best_e2e["localization_recall"],
            "end_to_end_recall": best_e2e["end_to_end_recall"],
            "end_to_end_precision": best_e2e["end_to_end_precision"],
            "accepted_precision_all": best_e2e["accepted_precision_all"],
            "red_as_green": best_e2e["red_as_green"],
            "per_label": best_e2e["per_label"],
            "matched_confusion": best_e2e["matched_confusion"],
        },
    }
    (RESULTS / "f3_light_results.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary["bosch_dev_e2e_f3"], indent=2))


if __name__ == "__main__":
    main()
