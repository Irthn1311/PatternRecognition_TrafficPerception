"""F2 Step 1: Frozen M2-H TPNet-M error breakdown & per-class threshold sweep on coco_dev_1k (DEV ONLY)."""
from collections import Counter, defaultdict
from datetime import datetime, timezone
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from perception_core.detectors import iou
from perception_core.tpnet_runtime import TPNetDetectorAdapter
from project3_ml.m2.det_metrics import coco_ap, match
from project3_ml.tpnet.config import GENERAL_SIX

RESULTS = Path("results/m2f")
CACHE = Path("runs/m2f/dev_cache")


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    CACHE.mkdir(parents=True, exist_ok=True)

    dev_rows = json.loads(Path("datasets/processed/m2h/coco_dev_1k.json").read_text(encoding="utf-8"))
    ckpt = Path("checkpoints/m2h/h4/tpnet_m_coco12k_960.pt")
    adapter = TPNetDetectorAdapter(ckpt, "cuda", allowed_classes=list(GENERAL_SIX), score_floor=0.01, nms_thresh=0.50, max_det=200)

    preds = {}
    for row in dev_rows:
        with Image.open(row["file"]) as raw:
            preds[row["id"]] = adapter.detect(raw)

    # Cache raw dev predictions locally for fast post-hoc analysis without re-running GPU
    (CACHE / "m2h_coco_dev_preds.json").write_text(json.dumps(preds), encoding="utf-8")

    # 1. Ranked AP & proposal coverage
    ap = coco_ap(dev_rows, preds, list(GENERAL_SIX))
    h_thr = {c: 0.20 for c in GENERAL_SIX}
    op_h = match(dev_rows, preds, list(GENERAL_SIX), h_thr)

    # 2. Detailed error breakdown at operating point 0.20
    error_breakdown = {}
    for c in GENERAL_SIX:
        fp_cats = Counter()
        missed_cats = Counter()
        matched_scores, matched_ious = [], []
        for row in dev_rows:
            gts_same = [b for b in row["boxes"] if b["class"] == c and not b.get("crowd", False)]
            gts_other = [b for b in row["boxes"] if b["class"] != c and not b.get("crowd", False)]
            crowds = [b for b in row["boxes"] if b["class"] == c and b.get("crowd", False)]
            cands = sorted([p for p in preds[row["id"]] if p["class"] == c and p["score"] >= 0.20], key=lambda p: -p["score"])
            used = set()
            for p in cands:
                overlaps = [(iou(p["xyxy"], g["xyxy"]), i) for i, g in enumerate(gts_same)]
                best_iou, best_i = max(overlaps, default=(0.0, -1))
                if best_iou >= 0.50 and best_i not in used:
                    used.add(best_i)
                    matched_scores.append(p["score"])
                    matched_ious.append(best_iou)
                elif best_iou >= 0.50 and best_i in used:
                    fp_cats["duplicate_same_class"] += 1
                elif best_iou >= 0.10:
                    fp_cats["localization_iou_01_to_05"] += 1
                elif any(iou(p["xyxy"], g["xyxy"]) >= 0.50 for g in gts_other):
                    fp_cats["wrong_class"] += 1
                elif any(iou(p["xyxy"], g["xyxy"]) >= 0.50 for g in crowds):
                    fp_cats["crowd_ignored"] += 1
                else:
                    fp_cats["background_fp"] += 1

            # Missed GT diagnosis across ALL ranked proposals (>=0.01)
            all_cands = [p for p in preds[row["id"]] if p["class"] == c]
            for i, g in enumerate(gts_same):
                if i not in used:
                    best_all = max((iou(p["xyxy"], g["xyxy"]) for p in all_cands), default=0.0)
                    if best_all >= 0.50:
                        missed_cats["missed_below_threshold_ranked_exists"] += 1
                    elif best_all >= 0.20:
                        missed_cats["missed_poor_localization"] += 1
                    else:
                        missed_cats["missed_no_proposal"] += 1

        corr = float(np.corrcoef(matched_scores, matched_ious)[0, 1]) if len(matched_scores) > 5 else 0.0
        error_breakdown[c] = {
            "ap50": round(ap[c]["ap50"], 5),
            "ap50_95": round(ap[c]["ap50_95"], 5),
            "tp": op_h[c]["tp"], "fp": op_h[c]["fp"], "gt": op_h[c]["gt"],
            "recall_at_020": round(op_h[c]["recall"], 5),
            "precision_at_020": round(op_h[c]["precision"], 5),
            "score_vs_iou_corr": round(corr, 4),
            "fp_breakdown": dict(fp_cats),
            "missed_breakdown": dict(missed_cats),
        }

    # 3. Dev-only threshold sweep (maximizing F1 and precision-constrained F2 >= 0.65)
    best_f1_thr = {}
    best_p65_thr = {}
    for c in GENERAL_SIX:
        bf1 = (-1.0, 0.20, 0.0, 0.0)
        bp65 = (-1.0, 0.20, 0.0, 0.0)
        for thr in (0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55):
            st = match(dev_rows, preds, [c], {c: thr})[c]
            r = st["recall"] or 0.0
            p = st["precision"] or 0.0
            f1 = (2 * p * r / (p + r)) if (p + r) > 0 else 0.0
            bf1 = max(bf1, (f1, thr, r, p))
            if p >= 0.65:
                bp65 = max(bp65, (r, thr, r, p))
        best_f1_thr[c] = {"thr": bf1[1], "f1": round(bf1[0], 4), "recall": round(bf1[2], 4), "precision": round(bf1[3], 4)}
        best_p65_thr[c] = {"thr": bp65[1], "recall": round(bp65[2], 4), "precision": round(bp65[3], 4)}

    report = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "cohort": "coco_dev_1k (DEV ONLY)",
        "baseline_checkpoint": ckpt.as_posix(),
        "macro_ap50": round(float(np.mean([ap[c]["ap50"] for c in GENERAL_SIX])), 5),
        "macro_ap50_95": round(float(np.mean([ap[c]["ap50_95"] for c in GENERAL_SIX])), 5),
        "macro_recall_at_020": round(float(np.mean([op_h[c]["recall"] for c in GENERAL_SIX])), 5),
        "macro_precision_at_020": round(float(np.mean([op_h[c]["precision"] for c in GENERAL_SIX])), 5),
        "per_class_error_breakdown": error_breakdown,
        "dev_threshold_sweep_f1": best_f1_thr,
        "dev_threshold_sweep_prec_ge_65": best_p65_thr,
    }
    (RESULTS / "f2_dev_error_analysis.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({
        "macro_ap50": report["macro_ap50"],
        "macro_recall_020": report["macro_recall_at_020"],
        "macro_precision_020": report["macro_precision_at_020"],
        "per_class_corr": {c: v["score_vs_iou_corr"] for c, v in error_breakdown.items()},
        "dev_sweep_f1": best_f1_thr,
    }, indent=2))


if __name__ == "__main__":
    main()
