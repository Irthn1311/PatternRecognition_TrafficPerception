"""Hardware-optimized M2-F Trainer (torch.compile + CPU-worker assignment + vectorized FP32 loss + full resume)."""
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import random
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

from project3_ml.gtsrb import sha256
from project3_ml.m2.det_metrics import coco_ap
from project3_ml.m2f.fast_dataset import FastTPNetDataset, fast_collate, worker_init_fn
from project3_ml.m2f.fast_loss import FastTPNetLoss
from project3_ml.m2f.model_f import TPNetQuality, decode_predictions_f
from project3_ml.tpnet.config import COARSE_CLASSES, DEFAULT_NORM, TPNET_M, TPNetConfig
from project3_ml.tpnet.train import seed_everything


@torch.inference_mode()
def evaluate_quality_loader(
    model: TPNetQuality,
    rows: list[dict],
    out_wh: tuple[int, int],
    eval_classes: list[str],
    device: torch.device,
    norm_stats: dict | None = None,
    batch_size: int = 16,
    num_workers: int = 6,
    score_floor: float = 0.01,
    nms_thresh: float = 0.50,
    max_det: int = 200,
    qual_beta: float = 0.5,
) -> tuple[dict, dict]:
    model.eval()
    ds = FastTPNetDataset(
        rows, out_wh=out_wh, annotated_classes=eval_classes, norm_stats=norm_stats,
        augment=False, compute_targets=False,
    )
    loader = DataLoader(
        ds, batch_size=batch_size, shuffle=False, num_workers=num_workers,
        pin_memory=(device.type == "cuda"), worker_init_fn=worker_init_fn, collate_fn=fast_collate,
    )
    allowed_ids = [COARSE_CLASSES.index(c) for c in eval_classes]
    predictions = {}
    for batch in loader:
        imgs = batch["images"].to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=(device.type == "cuda"), dtype=torch.bfloat16):
            outs = model(imgs)
        decoded = decode_predictions_f(
            outs, batch["infos"], score_thresh=score_floor, nms_thresh=nms_thresh,
            max_det=max_det, allowed_classes=allowed_ids, qual_beta=qual_beta,
        )
        for img_id, pred in zip(batch["ids"], decoded):
            predictions[img_id] = [
                {"xyxy": b, "score": float(s), "class": COARSE_CLASSES[int(l)]}
                for b, s, l in zip(pred["boxes"].cpu().tolist(), pred["scores"].cpu().tolist(), pred["labels"].cpu().tolist())
            ]
    ap = coco_ap(rows, predictions, eval_classes)
    ap50_vals = [v["ap50"] for v in ap.values() if v["ap50"] is not None]
    ap95_vals = [v["ap50_95"] for v in ap.values() if v["ap50_95"] is not None]
    return {
        "per_class": ap,
        "macro_ap50": float(np.mean(ap50_vals)) if ap50_vals else 0.0,
        "macro_ap50_95": float(np.mean(ap95_vals)) if ap95_vals else 0.0,
    }, predictions


def _atomic_save(obj: dict, path: Path) -> None:
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


def train_tpnet_f(
    train_rows: list[dict],
    val_rows: list[dict],
    eval_classes: list[str],
    parent_ckpt: Path,
    run_dir: Path,
    ckpt_best_path: Path,
    *,
    cfg: TPNetConfig = TPNET_M,
    out_wh: tuple[int, int] = (960, 576),
    epochs: int = 25,
    head_warmup_epochs: int = 1,
    batch_size: int = 12,
    grad_accum: int = 3,
    lr_backbone: float = 2.0e-4,
    lr_head: float = 5.0e-4,
    weight_decay: float = 1e-4,
    w_qual: float = 0.5,
    seed: int = 42,
    num_workers: int = 8,
    eval_interval: int = 5,
    allow_hflip: bool = True,
    crop_window_key: str | None = None,
    use_compile: bool = True,
    patience: int = 0,
    resume: bool = True,
    norm_stats: dict | None = None,
) -> dict:
    """Hardware-optimized continuation trainer for TPNetQuality from own M2-H checkpoint."""
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    torch.backends.cudnn.benchmark = True

    run_dir.mkdir(parents=True, exist_ok=True)
    ckpt_best_path.parent.mkdir(parents=True, exist_ok=True)
    last_ckpt_path = run_dir / "last.pt"
    curve_csv = run_dir / "curves.csv"

    seed_everything(seed)
    device = torch.device("cuda")
    norm = norm_stats or DEFAULT_NORM

    raw_model = TPNetQuality(cfg).to(device)
    init_provenance = raw_model.load_from_m2h(parent_ckpt)

    cfg_fingerprint = hashlib.sha256(json.dumps({
        "cfg": cfg.to_dict(), "out_wh": list(out_wh), "eval_classes": list(eval_classes),
        "parent_sha256": init_provenance["parent_sha256"], "seed": seed, "train_n": len(train_rows),
    }, sort_keys=True).encode()).hexdigest()[:16]

    train_ds = FastTPNetDataset(
        train_rows, out_wh=out_wh, annotated_classes=eval_classes, norm_stats=norm,
        augment=True, allow_hflip=allow_hflip, crop_window_key=crop_window_key,
        variant="T3", k_max=3, active_levels=cfg.active_levels, compute_targets=True,
    )
    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers,
        pin_memory=True, persistent_workers=(num_workers > 0), prefetch_factor=2 if num_workers > 0 else None,
        worker_init_fn=worker_init_fn, collate_fn=fast_collate,
    )

    criterion = FastTPNetLoss(w_qual=w_qual)

    # Separate param groups: backbone+FPN vs heads+qual_pred
    head_params, base_params = [], []
    for name, p in raw_model.named_parameters():
        if name.startswith(("head.", "qual_pred.")):
            head_params.append(p)
        else:
            base_params.append(p)

    optimizer = torch.optim.AdamW(
        [{"params": base_params, "lr": lr_backbone}, {"params": head_params, "lr": lr_head}],
        weight_decay=weight_decay, fused=True,
    )

    steps_per_epoch = max(1, math.ceil(len(train_loader) / grad_accum))
    total_steps = epochs * steps_per_epoch
    warmup_steps = min(steps_per_epoch, max(1, total_steps // 12))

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
    no_improve = 0
    history = []

    if resume and last_ckpt_path.exists():
        state = torch.load(last_ckpt_path, map_location="cpu", weights_only=False)
        if state.get("cfg_fingerprint") != cfg_fingerprint:
            raise ValueError("Resume config/data fingerprint mismatch!")
        raw_model.load_state_dict(state["state_dict"], strict=True)
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        start_epoch = int(state["epoch"]) + 1
        global_step = int(state["global_step"])
        best_ap50 = float(state["best_ap50"])
        best_epoch = int(state["best_epoch"])
        history = state.get("history", [])
        random.setstate(state["rng_python"])
        np.random.set_state(state["rng_numpy"])
        torch.set_rng_state(state["rng_torch"])
        if "rng_cuda" in state and torch.cuda.is_available():
            torch.cuda.set_rng_state(state["rng_cuda"])

    train_model = torch.compile(raw_model) if use_compile else raw_model
    torch.cuda.reset_peak_memory_stats(device)
    t_start = time.perf_counter()

    for epoch in range(start_epoch, epochs):
        # Optional brief head warm-up (freeze backbone/FPN only for epoch < head_warmup_epochs)
        freeze_base = (epoch < head_warmup_epochs)
        for p in base_params:
            p.requires_grad_(not freeze_base)

        train_model.train()
        ep_t0 = time.perf_counter()
        ep_loss = ep_cls = ep_giou = ep_reg = ep_qual = 0.0
        n_batches = 0
        optimizer.zero_grad(set_to_none=True)

        for b_idx, batch in enumerate(train_loader):
            imgs = batch["images"].to(device, non_blocking=True)
            with torch.amp.autocast("cuda", enabled=True, dtype=torch.bfloat16):
                outs = train_model(imgs)
            losses = criterion(outs, batch["packed_levels"], batch["class_masks"])
            loss = losses["loss"] / float(grad_accum)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss at epoch {epoch} batch {b_idx}: {losses}")
            loss.backward()

            if (b_idx + 1) % grad_accum == 0 or (b_idx + 1) == len(train_loader):
                torch.nn.utils.clip_grad_norm_(raw_model.parameters(), max_norm=10.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()
                global_step += 1

            ep_loss += float(losses["loss"].item())
            ep_cls += float(losses["cls_loss"].item())
            ep_giou += float(losses["giou_loss"].item())
            ep_reg += float(losses["reg_loss"].item())
            ep_qual += float(losses["qual_loss"].item())
            n_batches += 1

        torch.cuda.synchronize()
        ep_sec = time.perf_counter() - ep_t0
        row_log = {
            "epoch": epoch,
            "global_step": global_step,
            "backbone_frozen": freeze_base,
            "lr_base": float(optimizer.param_groups[0]["lr"]),
            "lr_head": float(optimizer.param_groups[1]["lr"]),
            "train_loss": round(ep_loss / max(n_batches, 1), 5),
            "cls_loss": round(ep_cls / max(n_batches, 1), 5),
            "giou_loss": round(ep_giou / max(n_batches, 1), 5),
            "reg_loss": round(ep_reg / max(n_batches, 1), 5),
            "qual_loss": round(ep_qual / max(n_batches, 1), 5),
            "epoch_sec": round(ep_sec, 2),
            "samples_per_sec": round(len(train_rows) / max(ep_sec, 1e-6), 2),
            "val_macro_ap50_b05": None,
            "val_macro_ap50_95_b05": None,
        }

        do_eval = (len(val_rows) > 0) and (((epoch + 1) % eval_interval == 0) or (epoch + 1 == epochs))
        if do_eval:
            val_m, _ = evaluate_quality_loader(
                raw_model, val_rows, out_wh=out_wh, eval_classes=eval_classes,
                device=device, norm_stats=norm, batch_size=max(batch_size, 16),
                num_workers=min(num_workers, 6), qual_beta=0.5,
            )
            row_log["val_macro_ap50_b05"] = round(val_m["macro_ap50"], 5)
            row_log["val_macro_ap50_95_b05"] = round(val_m["macro_ap50_95"], 5)
            if val_m["macro_ap50"] > best_ap50:
                best_ap50 = val_m["macro_ap50"]
                best_epoch = epoch
                no_improve = 0
                _atomic_save({
                    "model_id": f"{cfg.variant}-quality-m2f-v1",
                    "has_quality_head": True,
                    "config": cfg.to_dict(),
                    "variant": "T3",
                    "k_max": 3,
                    "out_wh": list(out_wh),
                    "eval_classes": list(eval_classes),
                    "norm_stats": norm,
                    "seed": seed,
                    "epoch": epoch,
                    "global_step": global_step,
                    "val_metrics": val_m,
                    "init_provenance": init_provenance,
                    "state_dict": {k: v.cpu() for k, v in raw_model.state_dict().items()},
                }, ckpt_best_path)
            else:
                no_improve += 1

        history.append(row_log)
        _atomic_save({
            "cfg_fingerprint": cfg_fingerprint,
            "epoch": epoch,
            "global_step": global_step,
            "best_ap50": best_ap50,
            "best_epoch": best_epoch,
            "history": history,
            "init_provenance": init_provenance,
            "state_dict": {k: v.cpu() for k, v in raw_model.state_dict().items()},
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "rng_python": random.getstate(),
            "rng_numpy": np.random.get_state(),
            "rng_torch": torch.get_rng_state(),
            "rng_cuda": torch.cuda.get_rng_state(),
        }, last_ckpt_path)

        with curve_csv.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(row_log.keys()))
            writer.writeheader()
            writer.writerows(history)

        print(f"  [ep {epoch:02d}/{epochs}] loss={row_log['train_loss']:.4f} qual={row_log['qual_loss']:.4f} "
              f"sec={row_log['epoch_sec']:.1f} ({row_log['samples_per_sec']:.1f} img/s) "
              f"val_ap50={row_log['val_macro_ap50_b05']}", flush=True)

        if patience > 0 and no_improve >= patience:
            break

    elapsed_sec = time.perf_counter() - t_start
    receipt = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "cfg_fingerprint": cfg_fingerprint,
        "arch": cfg.variant,
        "has_quality_head": True,
        "out_wh": list(out_wh),
        "eval_classes": list(eval_classes),
        "epochs_planned": epochs,
        "epochs_completed": len(history),
        "head_warmup_epochs": head_warmup_epochs,
        "batch_size": batch_size,
        "grad_accum": grad_accum,
        "effective_batch": batch_size * grad_accum,
        "lr_backbone": lr_backbone,
        "lr_head": lr_head,
        "w_qual": w_qual,
        "seed": seed,
        "use_compile": use_compile,
        "precision": "bf16_amp_fp32_geo",
        "params": raw_model.parameter_count(),
        "train_images": len(train_rows),
        "val_images": len(val_rows),
        "total_optimizer_steps": global_step,
        "elapsed_sec": round(elapsed_sec, 2),
        "peak_allocated_mib": round(torch.cuda.max_memory_allocated(device) / (1024 ** 2), 1),
        "peak_reserved_mib": round(torch.cuda.max_memory_reserved(device) / (1024 ** 2), 1),
        "best_epoch": best_epoch,
        "best_val_macro_ap50_b05": round(best_ap50, 5) if best_ap50 >= 0 else None,
        "init_provenance": init_provenance,
        "best_checkpoint": ckpt_best_path.as_posix(),
        "best_checkpoint_sha256": sha256(ckpt_best_path) if ckpt_best_path.exists() else None,
        "history": history,
    }
    (run_dir / "receipt.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    return receipt
