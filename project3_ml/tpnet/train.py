"""Resumable TPNet Trainer (scratch random init, AMP BF16/FP16 + FP32 loss, validation AP)."""
import csv
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import random
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

from project3_ml.gtsrb import sha256
from project3_ml.m2.det_metrics import coco_ap, match
from project3_ml.tpnet.assign import AssignmentStats, assign_image_targets
from project3_ml.tpnet.config import COARSE_CLASSES, DEFAULT_NORM, STRIDES, TPNET_M, TPNET_S, TPNET_S_P2, TPNetConfig
from project3_ml.tpnet.dataset import TPNetDataset, tpnet_collate
from project3_ml.tpnet.loss import TPNetLoss
from project3_ml.tpnet.model import TPNet, decode_predictions


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def make_config(arch: str, variant: str) -> TPNetConfig:
    if arch == "tpnet-m":
        return TPNET_M
    if variant == "T0":
        return TPNET_S_P2
    return TPNET_S


@torch.inference_mode()
def evaluate_loader(
    model: TPNet,
    rows: list[dict],
    out_wh: tuple[int, int],
    eval_classes: list[str],
    device: torch.device,
    norm_stats: dict | None = None,
    batch_size: int = 16,
    num_workers: int = 4,
    score_floor: float = 0.01,
    nms_thresh: float = 0.50,
    max_det: int = 200,
    use_bf16: bool = True,
) -> tuple[dict, dict]:
    """Run FP32-geometry evaluation and return (ap_dict, raw_predictions_by_id)."""
    model.eval()
    ds = TPNetDataset(rows, out_wh=out_wh, annotated_classes=eval_classes, norm_stats=norm_stats, augment=False)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers,
                        pin_memory=(device.type == "cuda"), collate_fn=tpnet_collate)
    allowed_ids = [COARSE_CLASSES.index(c) for c in eval_classes]
    predictions = {}
    for batch in loader:
        imgs = batch["images"].to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=(device.type == "cuda" and use_bf16), dtype=torch.bfloat16):
            outs = model(imgs)
        decoded = decode_predictions(outs, batch["infos"], score_thresh=score_floor, nms_thresh=nms_thresh,
                                     max_det=max_det, allowed_classes=allowed_ids)
        for img_id, pred in zip(batch["ids"], decoded):
            boxes = pred["boxes"].cpu().tolist()
            scores = pred["scores"].cpu().tolist()
            labels = pred["labels"].cpu().tolist()
            predictions[img_id] = [
                {"xyxy": b, "score": float(s), "class": COARSE_CLASSES[int(l)]}
                for b, s, l in zip(boxes, scores, labels)
            ]
    ap = coco_ap(rows, predictions, eval_classes)
    ap50_vals = [v["ap50"] for v in ap.values() if v["ap50"] is not None]
    ap5095_vals = [v["ap50_95"] for v in ap.values() if v["ap50_95"] is not None]
    summary = {
        "per_class": ap,
        "macro_ap50": float(np.mean(ap50_vals)) if ap50_vals else 0.0,
        "macro_ap50_95": float(np.mean(ap5095_vals)) if ap5095_vals else 0.0,
    }
    return summary, predictions


def train_tpnet(
    train_rows: list[dict],
    val_rows: list[dict],
    eval_classes: list[str],
    run_dir: Path,
    ckpt_best_path: Path,
    *,
    arch: str = "tpnet-s",
    variant: str = "T3",
    k_max: int = 3,
    out_wh: tuple[int, int] = (640, 384),
    epochs: int = 50,
    batch_size: int = 16,
    grad_accum: int = 1,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    warmup_epochs: int = 3,
    seed: int = 42,
    num_workers: int = 6,
    eval_interval: int = 5,
    augment: bool = True,
    allow_hflip: bool = True,
    norm_stats: dict | None = None,
    init_from_own_ckpt: Path | None = None,
    resume: bool = True,
    patience: int = 0,
    crop_window_key: str | None = None,
    device_str: str = "cuda",
) -> dict:
    """Train TPNet with full resumability, provenance logging, and curve CSV/JSON."""
    run_dir.mkdir(parents=True, exist_ok=True)
    ckpt_best_path.parent.mkdir(parents=True, exist_ok=True)
    last_ckpt_path = run_dir / "last.pt"
    curve_csv = run_dir / "curves.csv"

    seed_everything(seed)
    device = torch.device(device_str)
    use_bf16 = (device.type == "cuda" and torch.cuda.is_bf16_supported())
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda" and not use_bf16))

    cfg = make_config(arch, variant)
    model = TPNet(cfg).to(device)
    init_provenance = {
        "type": "random_kaiming_scratch",
        "parent_checkpoint": None,
        "parent_sha256": None,
        "external_pretrained": False,
    }
    if init_from_own_ckpt is not None:
        loaded = torch.load(init_from_own_ckpt, map_location="cpu", weights_only=True)
        # Verify own scratch lineage
        assert not loaded.get("init_provenance", {}).get("external_pretrained", True), \
            "Refusing to load external pretrained checkpoint in TPNet scratch route!"
        model.load_state_dict(loaded["state_dict"], strict=True)
        init_provenance = {
            "type": "own_tpnet_scratch_adaptation",
            "parent_checkpoint": str(init_from_own_ckpt),
            "parent_sha256": sha256(init_from_own_ckpt),
            "parent_lineage": loaded.get("init_provenance"),
            "external_pretrained": False,
        }

    norm = norm_stats or DEFAULT_NORM
    train_ds = TPNetDataset(
        train_rows,
        out_wh=out_wh,
        annotated_classes=eval_classes,
        norm_stats=norm,
        augment=augment,
        allow_hflip=allow_hflip,
        crop_window_key=crop_window_key,
    )
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(num_workers > 0),
        drop_last=False,
        collate_fn=tpnet_collate,
    )

    criterion = TPNetLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    steps_per_epoch = max(1, math.ceil(len(train_loader) / grad_accum))
    total_steps = epochs * steps_per_epoch
    warmup_steps = min(warmup_epochs * steps_per_epoch, max(1, total_steps // 10))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(max(1, warmup_steps))
        prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    start_epoch = 0
    global_step = 0
    best_ap50 = -1.0
    best_epoch = -1
    no_improve_evals = 0
    history = []

    if resume and last_ckpt_path.exists():
        state = torch.load(last_ckpt_path, map_location="cpu", weights_only=False)
        model.load_state_dict(state["state_dict"], strict=True)
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state["scaler"])
        start_epoch = int(state["epoch"]) + 1
        global_step = int(state["global_step"])
        best_ap50 = float(state["best_ap50"])
        best_epoch = int(state["best_epoch"])
        history = state.get("history", [])
        if "rng_python" in state:
            random.setstate(state["rng_python"])
            np.random.set_state(state["rng_numpy"])
            torch.set_rng_state(state["rng_torch"])

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    level_shapes = {lvl: (out_wh[1] // STRIDES[lvl], out_wh[0] // STRIDES[lvl]) for lvl in cfg.active_levels}
    t_start = time.perf_counter()
    first_epoch_assign_stats = None

    for epoch in range(start_epoch, epochs):
        model.train()
        ep_start = time.perf_counter()
        ep_loss = 0.0
        ep_cls = 0.0
        ep_giou = 0.0
        ep_reg = 0.0
        n_batches = 0
        assign_stats = AssignmentStats()
        optimizer.zero_grad(set_to_none=True)

        for b_idx, batch in enumerate(train_loader):
            imgs = batch["images"].to(device, non_blocking=True)
            batch_targets = []
            for boxes_lb, labels, info in zip(batch["boxes_lb"], batch["labels"], batch["infos"]):
                tgts, st = assign_image_targets(boxes_lb, labels, info, level_shapes, variant=variant, k_max=k_max)
                batch_targets.append(tgts)
                assign_stats.merge(st)

            with torch.amp.autocast("cuda", enabled=(device.type == "cuda"), dtype=amp_dtype):
                outs = model(imgs)
            losses = criterion(outs, batch_targets, batch["infos"], batch["class_masks"], batch["ignore_lb"])
            loss = losses["loss"] / float(grad_accum)

            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss at epoch {epoch} batch {b_idx}: {losses}")

            scaler.scale(loss).backward()

            if (b_idx + 1) % grad_accum == 0 or (b_idx + 1) == len(train_loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=10.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()
                global_step += 1

            ep_loss += float(losses["loss"].item())
            ep_cls += float(losses["cls_loss"].item())
            ep_giou += float(losses["giou_loss"].item())
            ep_reg += float(losses["reg_loss"].item())
            n_batches += 1

        if first_epoch_assign_stats is None:
            first_epoch_assign_stats = assign_stats.summary()

        ep_sec = time.perf_counter() - ep_start
        row_log = {
            "epoch": epoch,
            "global_step": global_step,
            "lr": float(optimizer.param_groups[0]["lr"]),
            "train_loss": round(ep_loss / max(n_batches, 1), 5),
            "cls_loss": round(ep_cls / max(n_batches, 1), 5),
            "giou_loss": round(ep_giou / max(n_batches, 1), 5),
            "reg_loss": round(ep_reg / max(n_batches, 1), 5),
            "epoch_sec": round(ep_sec, 2),
            "samples_per_sec": round(len(train_rows) / max(ep_sec, 1e-6), 2),
            "val_macro_ap50": None,
            "val_macro_ap50_95": None,
        }

        do_eval = (len(val_rows) > 0) and (((epoch + 1) % eval_interval == 0) or (epoch + 1 == epochs))
        if do_eval:
            val_metrics, _ = evaluate_loader(
                model, val_rows, out_wh=out_wh, eval_classes=eval_classes,
                device=device, norm_stats=norm, batch_size=max(batch_size, 16),
                num_workers=min(num_workers, 4), use_bf16=use_bf16,
            )
            row_log["val_macro_ap50"] = round(val_metrics["macro_ap50"], 5)
            row_log["val_macro_ap50_95"] = round(val_metrics["macro_ap50_95"], 5)
            if val_metrics["macro_ap50"] > best_ap50:
                best_ap50 = val_metrics["macro_ap50"]
                best_epoch = epoch
                no_improve_evals = 0
                torch.save({
                    "model_id": f"{arch}-{variant.lower()}-v1",
                    "config": cfg.to_dict(),
                    "variant": variant,
                    "k_max": k_max,
                    "out_wh": list(out_wh),
                    "eval_classes": list(eval_classes),
                    "norm_stats": norm,
                    "seed": seed,
                    "epoch": epoch,
                    "global_step": global_step,
                    "val_metrics": val_metrics,
                    "init_provenance": init_provenance,
                    "state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
                }, ckpt_best_path)
            else:
                no_improve_evals += 1

        history.append(row_log)

        # Save resumable last checkpoint every epoch
        torch.save({
            "epoch": epoch,
            "global_step": global_step,
            "best_ap50": best_ap50,
            "best_epoch": best_epoch,
            "config": cfg.to_dict(),
            "variant": variant,
            "history": history,
            "state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "scaler": scaler.state_dict(),
            "rng_python": random.getstate(),
            "rng_numpy": np.random.get_state(),
            "rng_torch": torch.get_rng_state(),
        }, last_ckpt_path)

        # Write curves CSV incrementally
        with curve_csv.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(row_log.keys()))
            writer.writeheader()
            writer.writerows(history)

        if patience > 0 and no_improve_evals >= patience:
            break

    elapsed_sec = time.perf_counter() - t_start
    peak_alloc = round(torch.cuda.max_memory_allocated(device) / (1024 ** 2), 2) if device.type == "cuda" else 0.0
    peak_res = round(torch.cuda.max_memory_reserved(device) / (1024 ** 2), 2) if device.type == "cuda" else 0.0

    # If no val_rows (e.g., tiny overfit), save final model as best
    if not ckpt_best_path.exists():
        torch.save({
            "model_id": f"{arch}-{variant.lower()}-v1",
            "config": cfg.to_dict(),
            "variant": variant,
            "k_max": k_max,
            "out_wh": list(out_wh),
            "eval_classes": list(eval_classes),
            "norm_stats": norm,
            "seed": seed,
            "epoch": epochs - 1,
            "global_step": global_step,
            "init_provenance": init_provenance,
            "state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
        }, ckpt_best_path)

    receipt = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "arch": arch,
        "variant": variant,
        "k_max": k_max,
        "out_wh": list(out_wh),
        "eval_classes": list(eval_classes),
        "epochs_planned": epochs,
        "epochs_completed": len(history),
        "batch_size": batch_size,
        "grad_accum": grad_accum,
        "effective_batch": batch_size * grad_accum,
        "lr": lr,
        "weight_decay": weight_decay,
        "seed": seed,
        "precision": "bf16_amp_fp32_geo" if use_bf16 else "fp16_amp_fp32_geo",
        "params": model.parameter_count(),
        "macs": model.estimate_macs((out_wh[1], out_wh[0])),
        "train_images": len(train_rows),
        "val_images": len(val_rows),
        "total_optimizer_steps": global_step,
        "elapsed_sec": round(elapsed_sec, 2),
        "peak_allocated_mib": peak_alloc,
        "peak_reserved_mib": peak_res,
        "best_epoch": best_epoch,
        "best_val_macro_ap50": round(best_ap50, 5) if best_ap50 >= 0 else None,
        "assignment_stats_epoch0": first_epoch_assign_stats,
        "init_provenance": init_provenance,
        "best_checkpoint": str(ckpt_best_path),
        "best_checkpoint_sha256": sha256(ckpt_best_path) if ckpt_best_path.exists() else None,
        "history": history,
    }
    (run_dir / "receipt.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    return receipt
