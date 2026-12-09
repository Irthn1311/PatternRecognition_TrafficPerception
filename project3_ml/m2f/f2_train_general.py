"""F2 Final General TPNet-M Training on 30k COCO @ 960x576 (Quality Head + torch.compile) & Dev Selection."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

import numpy as np
import torch

from project3_ml.gtsrb import sha256
from project3_ml.m2.det_metrics import match
from project3_ml.m2f.fast_trainer import evaluate_quality_loader, train_tpnet_f
from project3_ml.m2f.model_f import TPNetQuality
from project3_ml.tpnet.config import GENERAL_SIX, TPNET_M

PROCESSED_H = Path("datasets/processed/m2h")
PROCESSED_F = Path("datasets/processed/m2f")
RESULTS = Path("results/m2f")
RUNS = Path("runs/m2f/f2_general")
CKPTS = Path("checkpoints/m2f")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=12)
    parser.add_argument("--grad-accum", type=int, default=3)
    args = parser.parse_args()

    RESULTS.mkdir(parents=True, exist_ok=True)
    RUNS.mkdir(parents=True, exist_ok=True)
    CKPTS.mkdir(parents=True, exist_ok=True)

    train_30k = json.loads((PROCESSED_F / "coco_train_30k.json").read_text(encoding="utf-8"))
    dev_1k = json.loads((PROCESSED_H / "coco_dev_1k.json").read_text(encoding="utf-8"))
    h_ckpt = Path("checkpoints/m2h/h4/tpnet_m_coco12k_960.pt")
    f_ckpt = CKPTS / "tpnet_m_general_f2.pt"

    print(f"[F2] Continuing TPNet-M Quality Head from M2-H on {len(train_30k)} COCO train images ({args.epochs} epochs, 960x576)...", flush=True)
    rec = train_tpnet_f(
        train_30k, dev_1k, eval_classes=list(GENERAL_SIX),
        parent_ckpt=h_ckpt, run_dir=RUNS, ckpt_best_path=f_ckpt,
        cfg=TPNET_M, out_wh=(960, 576), epochs=args.epochs, head_warmup_epochs=1,
        batch_size=args.batch_size, grad_accum=args.grad_accum,
        lr_backbone=2.0e-4, lr_head=5.0e-4, w_qual=0.5,
        seed=42, num_workers=8, eval_interval=5, allow_hflip=True,
        use_compile=True, resume=True,
    )

    # Evaluate qual_beta in {0.0, 0.5, 1.0} strictly on coco_dev_1k
    loaded = torch.load(f_ckpt, map_location="cpu", weights_only=True)
    model = TPNetQuality(TPNET_M).cuda()
    model.load_state_dict(loaded["state_dict"], strict=True)

    beta_eval = {}
    best_beta, best_ap50, best_preds = 0.5, -1.0, None
    for beta in (0.0, 0.5, 1.0):
        ap_s, preds = evaluate_quality_loader(
            model, dev_1k, out_wh=(960, 576), eval_classes=list(GENERAL_SIX),
            device=torch.device("cuda"), batch_size=16, num_workers=6, qual_beta=beta,
        )
        beta_eval[str(beta)] = {
            "macro_ap50": round(ap_s["macro_ap50"], 5),
            "macro_ap50_95": round(ap_s["macro_ap50_95"], 5),
            "per_class_ap50": {c: round(ap_s["per_class"][c]["ap50"], 5) for c in GENERAL_SIX},
        }
        if ap_s["macro_ap50"] > best_ap50:
            best_ap50 = ap_s["macro_ap50"]
            best_beta = beta
            best_preds = preds

    # Tune per-class operating thresholds strictly on coco_dev_1k (Pareto balance: precision >= 0.65 if possible, else max F1)
    tuned_thresholds = {}
    per_class_op = {}
    for c in GENERAL_SIX:
        best_f1 = (-1.0, 0.25, 0.0, 0.0)
        best_p65 = (-1.0, 0.25, 0.0, 0.0)
        for thr in (0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55):
            st = match(dev_1k, best_preds, [c], {c: thr})[c]
            r, p = st["recall"] or 0.0, st["precision"] or 0.0
            f1 = (2 * p * r / (p + r)) if (p + r) > 0 else 0.0
            best_f1 = max(best_f1, (f1, thr, r, p))
            if p >= 0.65:
                f2 = (5 * p * r / (4 * p + r)) if (p + r) > 0 else 0.0
                best_p65 = max(best_p65, (f2, thr, r, p))
        chosen = best_p65 if best_p65[0] > 0 and best_p65[2] >= 0.40 else best_f1
        tuned_thresholds[c] = chosen[1]
        per_class_op[c] = {"threshold": chosen[1], "recall": round(chosen[2], 5), "precision": round(chosen[3], 5)}

    macro_rec = round(float(np.mean([v["recall"] for v in per_class_op.values()])), 5)
    macro_prec = round(float(np.mean([v["precision"] for v in per_class_op.values()])), 5)

    report = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "checkpoint": f_ckpt.as_posix(),
        "checkpoint_sha256": sha256(f_ckpt),
        "parent_checkpoint": h_ckpt.as_posix(),
        "parent_sha256": sha256(h_ckpt),
        "train_images": len(train_30k),
        "dev_images": len(dev_1k),
        "epochs_completed": rec["epochs_completed"],
        "best_epoch": rec["best_epoch"],
        "total_optimizer_steps": rec["total_optimizer_steps"],
        "elapsed_sec": rec["elapsed_sec"],
        "peak_allocated_mib": rec["peak_allocated_mib"],
        "peak_reserved_mib": rec["peak_reserved_mib"],
        "beta_sweep_dev": beta_eval,
        "selected_qual_beta": best_beta,
        "dev_macro_ap50": round(best_ap50, 5),
        "dev_macro_ap50_95": beta_eval[str(best_beta)]["macro_ap50_95"],
        "dev_macro_recall": macro_rec,
        "dev_macro_precision": macro_prec,
        "selected_thresholds": tuned_thresholds,
        "per_class_dev_operating": per_class_op,
    }
    (RESULTS / "f2_general_results.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({
        "dev_macro_ap50": report["dev_macro_ap50"],
        "dev_macro_recall": macro_rec,
        "dev_macro_precision": macro_prec,
        "selected_qual_beta": best_beta,
        "thresholds": tuned_thresholds,
    }, indent=2))


if __name__ == "__main__":
    main()
