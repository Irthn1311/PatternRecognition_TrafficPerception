"""H3 Controlled Architecture & Assignment Ablation Study (T0, T1, T2, T3) + Throughput Pilot."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

from project3_ml.m2.det_metrics import match, tune_thresholds
from project3_ml.tpnet.assign import assign_image_targets
from project3_ml.tpnet.config import GENERAL_SIX, STRIDES, TPNET_S
from project3_ml.tpnet.dataset import TPNetDataset, tpnet_collate
from project3_ml.tpnet.loss import TPNetLoss
from project3_ml.tpnet.model import TPNet
from project3_ml.tpnet.train import evaluate_loader, make_config, train_tpnet

PROCESSED = Path("datasets/processed/m2h")
RESULTS = Path("results/m2h")
RUNS = Path("runs/m2h/h3")
CKPTS = Path("checkpoints/m2h/h3")


def run_pilot_throughput(train_rows: list[dict], out_wh=(640, 384)) -> dict:
    """Measure real-batch throughput and peak VRAM for batch 8 / 16 / 32 on RTX 5060 Ti."""
    device = torch.device("cuda")
    use_bf16 = torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    sample_rows = train_rows[:256]
    level_shapes = {lvl: (out_wh[1] // STRIDES[lvl], out_wh[0] // STRIDES[lvl]) for lvl in (0, 1, 2, 3)}
    results = {}

    for bs in (8, 16, 32):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        ds = TPNetDataset(sample_rows, out_wh=out_wh, annotated_classes=GENERAL_SIX, augment=True)
        loader = DataLoader(ds, batch_size=bs, shuffle=True, num_workers=6, pin_memory=True, collate_fn=tpnet_collate)
        model = TPNet(TPNET_S).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
        crit = TPNetLoss()
        t0 = time.perf_counter()
        n_imgs = 0
        for batch in loader:
            imgs = batch["images"].to(device, non_blocking=True)
            tgts = [assign_image_targets(b, l, info, level_shapes, variant="T3", k_max=3)[0]
                    for b, l, info in zip(batch["boxes_lb"], batch["labels"], batch["infos"])]
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=True, dtype=amp_dtype):
                outs = model(imgs)
            loss = crit(outs, tgts, batch["infos"], batch["class_masks"], batch["ignore_lb"])["loss"]
            loss.backward()
            opt.step()
            n_imgs += imgs.shape[0]
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - t0
        results[f"batch_{bs}"] = {
            "batch_size": bs,
            "images": n_imgs,
            "elapsed_sec": round(elapsed, 3),
            "samples_per_sec": round(n_imgs / max(elapsed, 1e-6), 2),
            "peak_allocated_mib": round(torch.cuda.max_memory_allocated(device) / (1024 ** 2), 2),
            "peak_reserved_mib": round(torch.cuda.max_memory_reserved(device) / (1024 ** 2), 2),
        }
        del model, opt
    return {"resolution": list(out_wh), "precision": "bf16" if use_bf16 else "fp16", "batches": results}


def summarize_variant(ckpt_path: Path, val_rows: list[dict], out_wh=(640, 384)) -> dict:
    loaded = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    cfg = make_config("tpnet-s", loaded["variant"])
    model = TPNet(cfg).cuda()
    model.load_state_dict(loaded["state_dict"], strict=True)
    ap_summary, preds = evaluate_loader(
        model, val_rows, out_wh=out_wh, eval_classes=list(GENERAL_SIX),
        device=torch.device("cuda"), batch_size=32, num_workers=4,
    )
    tuned = tune_thresholds(val_rows, preds, list(GENERAL_SIX))
    thr_map = {k: v["threshold"] for k, v in tuned.items()}
    op = match(val_rows, preds, list(GENERAL_SIX), thr_map)
    recalls = [op[c]["recall"] for c in GENERAL_SIX if op[c]["recall"] is not None]
    precs = [op[c]["precision"] for c in GENERAL_SIX if op[c]["precision"] is not None]
    return {
        "macro_ap50": round(ap_summary["macro_ap50"], 5),
        "macro_ap50_95": round(ap_summary["macro_ap50_95"], 5),
        "macro_recall": round(float(np.mean(recalls)), 5) if recalls else None,
        "macro_precision": round(float(np.mean(precs)), 5) if precs else None,
        "per_class_ap50": {c: round(ap_summary["per_class"][c]["ap50"], 5) for c in GENERAL_SIX},
        "per_class_recall": {c: round(op[c]["recall"], 5) for c in GENERAL_SIX},
        "per_class_precision": {c: round(op[c]["precision"], 5) for c in GENERAL_SIX},
        "thresholds": thr_map,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1.5e-3)
    parser.add_argument("--skip-pilot", action="store_true")
    args = parser.parse_args()

    RESULTS.mkdir(parents=True, exist_ok=True)
    RUNS.mkdir(parents=True, exist_ok=True)
    CKPTS.mkdir(parents=True, exist_ok=True)

    train_rows = json.loads((PROCESSED / "coco_train_4k.json").read_text(encoding="utf-8"))
    val_rows = json.loads((PROCESSED / "coco_dev_1k.json").read_text(encoding="utf-8"))
    out_wh = (640, 384)

    report = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "dataset": {"train": "coco_train_4k", "train_images": len(train_rows), "val": "coco_dev_1k", "val_images": len(val_rows)},
        "protocol": {"arch": "tpnet-s", "resolution": list(out_wh), "epochs": args.epochs, "batch_size": args.batch_size, "lr": args.lr},
    }

    if not args.skip_pilot:
        print("[H3] Running throughput pilot (batch 8/16/32)...", flush=True)
        report["pilot_throughput"] = run_pilot_throughput(train_rows, out_wh=out_wh)
        (RESULTS / "h3_ablation.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    # Stage 1: Seed 42 screening for T0, T1, T2, T3
    screening = {}
    for variant in ("T0", "T1", "T2", "T3"):
        print(f"[H3] Training screening {variant} seed 42 ({args.epochs} epochs)...", flush=True)
        run_dir = RUNS / f"{variant.lower()}_s42"
        ckpt_path = CKPTS / f"{variant.lower()}_s42_best.pt"
        rec = train_tpnet(
            train_rows, val_rows, eval_classes=list(GENERAL_SIX),
            run_dir=run_dir, ckpt_best_path=ckpt_path,
            arch="tpnet-s", variant=variant, k_max=3, out_wh=out_wh,
            epochs=args.epochs, batch_size=args.batch_size, lr=args.lr,
            warmup_epochs=3, seed=42, num_workers=6, eval_interval=5,
            augment=True, allow_hflip=True, resume=True,
        )
        eval_detail = summarize_variant(ckpt_path, val_rows, out_wh=out_wh)
        screening[variant] = {
            "seed": 42,
            "params": rec["params"],
            "macs": rec["macs"],
            "elapsed_sec": rec["elapsed_sec"],
            "peak_allocated_mib": rec["peak_allocated_mib"],
            "peak_reserved_mib": rec["peak_reserved_mib"],
            "best_epoch": rec["best_epoch"],
            "assignment_stats": rec["assignment_stats_epoch0"],
            "metrics": eval_detail,
            "checkpoint": str(ckpt_path),
            "checkpoint_sha256": rec["best_checkpoint_sha256"],
        }
        report["screening_seed42"] = screening
        (RESULTS / "h3_ablation.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    # Select best variant on dev macro_ap50
    best_variant = max(("T1", "T2", "T3"), key=lambda v: screening[v]["metrics"]["macro_ap50"])
    report["selected_best_variant"] = best_variant

    # Stage 2: Paired multi-seed (42, 43, 44) for T0 baseline and best_variant
    multiseed = {"T0": [screening["T0"]], best_variant: [screening[best_variant]]}
    for variant in ("T0", best_variant):
        for seed in (43, 44):
            print(f"[H3] Training multi-seed {variant} seed {seed} ({args.epochs} epochs)...", flush=True)
            run_dir = RUNS / f"{variant.lower()}_s{seed}"
            ckpt_path = CKPTS / f"{variant.lower()}_s{seed}_best.pt"
            rec = train_tpnet(
                train_rows, val_rows, eval_classes=list(GENERAL_SIX),
                run_dir=run_dir, ckpt_best_path=ckpt_path,
                arch="tpnet-s", variant=variant, k_max=3, out_wh=out_wh,
                epochs=args.epochs, batch_size=args.batch_size, lr=args.lr,
                warmup_epochs=3, seed=seed, num_workers=6, eval_interval=5,
                augment=True, allow_hflip=True, resume=True,
            )
            eval_detail = summarize_variant(ckpt_path, val_rows, out_wh=out_wh)
            multiseed[variant].append({
                "seed": seed,
                "elapsed_sec": rec["elapsed_sec"],
                "peak_reserved_mib": rec["peak_reserved_mib"],
                "best_epoch": rec["best_epoch"],
                "metrics": eval_detail,
                "checkpoint": str(ckpt_path),
                "checkpoint_sha256": rec["best_checkpoint_sha256"],
            })
            report["multiseed_runs"] = multiseed
            (RESULTS / "h3_ablation.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    # Aggregate mean and sample SD (ddof=1)
    agg = {}
    for variant, runs in multiseed.items():
        ap50s = [r["metrics"]["macro_ap50"] for r in runs]
        ap95s = [r["metrics"]["macro_ap50_95"] for r in runs]
        recs = [r["metrics"]["macro_recall"] for r in runs]
        precs = [r["metrics"]["macro_precision"] for r in runs]
        agg[variant] = {
            "n_seeds": len(runs),
            "seeds": [r["seed"] for r in runs],
            "macro_ap50_mean": round(float(np.mean(ap50s)), 5),
            "macro_ap50_sd": round(float(np.std(ap50s, ddof=1)), 5) if len(ap50s) > 1 else None,
            "macro_ap50_95_mean": round(float(np.mean(ap95s)), 5),
            "macro_ap50_95_sd": round(float(np.std(ap95s, ddof=1)), 5) if len(ap95s) > 1 else None,
            "macro_recall_mean": round(float(np.mean(recs)), 5),
            "macro_recall_sd": round(float(np.std(recs, ddof=1)), 5) if len(recs) > 1 else None,
            "macro_precision_mean": round(float(np.mean(precs)), 5),
            "macro_precision_sd": round(float(np.std(precs, ddof=1)), 5) if len(precs) > 1 else None,
        }
    report["multiseed_summary"] = agg
    (RESULTS / "h3_ablation.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"selected_best_variant": best_variant, "multiseed_summary": agg}, indent=2))


if __name__ == "__main__":
    main()
