"""F4 Fail-Closed Freeze & Fresh Paired Confirmation (M2-F vs M2-H on 600 fresh COCO val2017 + Bosch diagnostic + Sign parity)."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import urllib.request

import numpy as np
from PIL import Image
import torch

from perception_core.contracts import FrameIdentity
from perception_core.m2f_runtime import build_m2f_engine
from perception_core.refinement import ROI_LIMITS
from perception_core.tpnet_runtime import build_tpnet_engine
from project3_ml.gtsrb import sha256
from project3_ml.m2.det_metrics import match
from project3_ml.m2r.metrics import fine_report, paired_recall_interval, ranked_report
from project3_ml.tpnet.config import COARSE_CLASSES, GENERAL_SIX

PROCESSED_H = Path("datasets/processed/m2h")
PROCESSED_F = Path("datasets/processed/m2f")
RESULTS_H = Path("results/m2h")
RESULTS_F = Path("results/m2f")
FREEZE_PATH = RESULTS_F / "freeze.json"

COCO_VAL_HTTPS = "https://s3.amazonaws.com/images.cocodataset.org/val2017/"
COCO_TRAIN_HTTPS = "https://s3.amazonaws.com/images.cocodataset.org/train2017/"

FROZEN_CODE_FILES = [
    "perception_core/m2f_runtime.py",
    "perception_core/tpnet_runtime.py",
    "project3_ml/m2f/model_f.py",
    "project3_ml/m2f/f4_confirm.py",
    "project3_ml/m2r/metrics.py",
]


def _git_head() -> str:
    return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()


def _download_confirm_https(file_name: str, out_dir: Path, source: str) -> tuple[str, bool]:
    dest = out_dir / file_name
    if dest.exists() and dest.stat().st_size > 1000:
        return file_name, True
    base = COCO_TRAIN_HTTPS if "train2017" in source else COCO_VAL_HTTPS
    url = base + file_name
    for _ in range(3):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "TrafficPerception-F4/1.0"})
            with urllib.request.urlopen(req, timeout=20) as resp:
                data = resp.read()
            tmp = dest.with_suffix(".tmp")
            tmp.write_bytes(data)
            with Image.open(tmp) as im:
                im.verify()
            tmp.replace(dest)
            return file_name, True
        except Exception:
            continue
    return file_name, False


def build_freeze() -> dict:
    """Select best deployable checkpoints strictly on DEV (comparing F vs H) and write freeze.json."""
    h_freeze = json.loads((RESULTS_H / "freeze.json").read_text(encoding="utf-8"))
    f2 = json.loads((RESULTS_F / "f2_general_results.json").read_text(encoding="utf-8"))
    f3 = json.loads((RESULTS_F / "f3_light_results.json").read_text(encoding="utf-8"))
    f2_audit = json.loads((RESULTS_F / "f2_dev_error_analysis.json").read_text(encoding="utf-8"))

    # General selection strictly on coco_dev_1k: compare F2 vs H
    h_dev_ap = f2_audit["macro_ap50"]
    f_dev_ap = f2["dev_macro_ap50"]
    use_f2_general = f_dev_ap >= h_dev_ap
    if use_f2_general:
        gen_path = Path(f2["checkpoint"])
        gen_thresholds = f2["selected_thresholds"]
        gen_beta = f2["selected_qual_beta"]
        gen_version = "tpnet-m-quality-general-m2f-v1"
    else:
        gen_path = Path(h_freeze["models"]["general"]["path"])
        gen_thresholds = {c: h_freeze["thresholds"][c] for c in GENERAL_SIX}
        gen_beta = 0.0
        gen_version = h_freeze["model_versions"][0]

    # Light selection strictly on 732-frame Bosch dev: compare F3 E2E vs H E2E (0.6031 / 0.6258)
    f3_e2e_rec = f3["bosch_dev_e2e_f3"]["end_to_end_recall"] or 0.0
    f3_e2e_prec = f3["bosch_dev_e2e_f3"]["end_to_end_precision"] or 0.0
    f3_rag = f3["bosch_dev_e2e_f3"]["red_as_green"]
    use_f3_light = (f3_e2e_rec >= 0.6030) and (f3_rag == 0)
    if use_f3_light:
        light_det_path = Path(f3["detector"]["checkpoint"])
        light_cls_path = Path(f3["lightcnn_f3"]["checkpoint"])
        light_thr = f3["detector"]["selected_det_threshold"]
        light_beta = f3["detector"]["selected_qual_beta"]
        light_det_ver = "tpnet-light-quality-m2f-v1"
        light_cls_ver = "lightcnn-f3-detroi-v1"
    else:
        light_det_path = Path(h_freeze["models"]["light_detector"]["path"])
        light_cls_path = Path(h_freeze["models"]["light"]["path"])
        light_thr = h_freeze["thresholds"]["traffic_light"]
        light_beta = 0.0
        light_det_ver = h_freeze["model_versions"][2]
        light_cls_ver = h_freeze["model_versions"][4]

    # Sign & E3 are ALWAYS frozen unchanged from M2-H / M1!
    sign_det_path = Path(h_freeze["models"]["sign_detector"]["path"])
    sign_cls_path = Path(h_freeze["models"]["sign"]["path"])

    models = {
        "general": {"path": gen_path.as_posix(), "sha256": sha256(gen_path), "external_pretrained": False},
        "sign_detector": {"path": sign_det_path.as_posix(), "sha256": sha256(sign_det_path), "external_pretrained": False},
        "light_detector": {"path": light_det_path.as_posix(), "sha256": sha256(light_det_path), "external_pretrained": False},
        "sign": {"path": sign_cls_path.as_posix(), "sha256": sha256(sign_cls_path), "external_pretrained": False},
        "light": {"path": light_cls_path.as_posix(), "sha256": sha256(light_cls_path), "external_pretrained": False},
    }

    thresholds = {
        **gen_thresholds,
        "traffic_sign": h_freeze["thresholds"]["traffic_sign"],
        "traffic_light": light_thr,
        "fine_sign": 0.9,
    }

    freeze = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "profile": "m2f",
        "precision": "FP32",
        "roi_caps": ROI_LIMITS,
        "full_frame_categories": list(COARSE_CLASSES),
        "general_classes": list(GENERAL_SIX),
        "models": models,
        "model_versions": [gen_version, h_freeze["model_versions"][1], light_det_ver, h_freeze["model_versions"][3], light_cls_ver],
        "thresholds": thresholds,
        "score_floors": {"general": 0.01, "traffic_sign": 0.01, "traffic_light": 0.01},
        "general_runtime": {"qual_beta": gen_beta, "nms_thresh": 0.50, "max_det": 100},
        "sign_runtime": h_freeze["sign_runtime"],
        "light_runtime": {"qual_beta": light_beta, "tiled": True, "tile_size": 640, "tile_overlap": 0.25, "nms_thresh": 0.45, "max_det": 100},
        "selection_decisions": {
            "general_selected": "m2f" if use_f2_general else "m2h_fallback",
            "general_dev_ap50_h_vs_f": [h_dev_ap, f_dev_ap],
            "light_selected": "m2f" if use_f3_light else "m2h_fallback",
            "light_dev_e2e_rec_h_vs_f": [0.60307, f3_e2e_rec],
            "sign_unchanged_from_m2h": True,
        },
        "confirmation_plan_hashes": {
            "coco_confirm_f_plan": sha256(PROCESSED_F / "coco_confirm_f_plan.json"),
            "f1_dataset_audit": sha256(RESULTS_F / "f1_dataset_audit.json"),
        },
        "frozen_code_sha256": {p: sha256(Path(p)) for p in FROZEN_CODE_FILES},
        "pre_freeze_git_head": _git_head(),
    }
    FREEZE_PATH.write_text(json.dumps(freeze, indent=2), encoding="utf-8")
    print(json.dumps(freeze["selection_decisions"], indent=2))
    return freeze


def verify_freeze_fail_closed(freeze: dict, expected_commit: str) -> dict:
    """Fail-closed verifier: validates commit ancestry, every code SHA-256, checkpoint SHA-256, and plan SHA-256."""
    head = _git_head()
    # Verify expected_commit is an ancestor of HEAD (or equals HEAD)
    rc = subprocess.run(["git", "merge-base", "--is-ancestor", expected_commit, head]).returncode
    if rc != 0:
        raise RuntimeError(f"Freeze commit {expected_commit} is not an ancestor of HEAD {head}")

    # Verify every frozen code file matches exact SHA-256 recorded in freeze.json
    for rel, expected_sha in freeze["frozen_code_sha256"].items():
        actual = sha256(Path(rel))
        if actual != expected_sha:
            raise RuntimeError(f"Frozen source tampered or modified after freeze: {rel} ({actual} != {expected_sha})")

    # Verify every checkpoint matches SHA-256
    for key, row in freeze["models"].items():
        actual = sha256(Path(row["path"]))
        if actual != row["sha256"]:
            raise RuntimeError(f"Frozen checkpoint mismatch: {key} ({actual} != {row['sha256']})")

    # Verify confirmation plan SHA-256
    plan_path = PROCESSED_F / "coco_confirm_f_plan.json"
    if sha256(plan_path) != freeze["confirmation_plan_hashes"]["coco_confirm_f_plan"]:
        raise RuntimeError("Confirmation plan hash mismatch!")

    return {"verified": True, "freeze_commit": expected_commit, "head": head}


def _run_e2e_predictions(engine, rows: list[dict]) -> dict:
    preds = {}
    for idx, row in enumerate(rows):
        with Image.open(row["file"]) as raw:
            img = raw.convert("RGB")
        ident = FrameIdentity(episode_id="confirm-f", frame_id=idx, captured_monotonic_s=float(idx) * 0.1, source="eval")
        res = engine.analyze(img, ident)
        preds[row["id"]] = [
            {
                "xyxy": list(d.bbox_xyxy_px),
                "class": d.coarse_class,
                "score": float(d.detector_score),
                "label": d.classifier_label if d.classifier_status == "known" else None,
                "classifier_status": d.classifier_status,
            }
            for d in res.detections
        ]
    return preds


def run_paired_confirmation(freeze_commit: str) -> dict:
    freeze = json.loads(FREEZE_PATH.read_text(encoding="utf-8"))
    h_freeze = json.loads((RESULTS_H / "freeze.json").read_text(encoding="utf-8"))

    # Strict fail-closed verification BEFORE touching a single confirmation pixel!
    ver = verify_freeze_fail_closed(freeze, freeze_commit)
    print(f"[F4] Fail-closed freeze verification PASS: {ver}", flush=True)

    # Materialize 600 fresh untouched COCO confirmation images over S3 HTTPS
    coco_plan = json.loads((PROCESSED_F / "coco_confirm_f_plan.json").read_text(encoding="utf-8"))
    coco_dir = PROCESSED_F / "confirm_coco_f"
    coco_dir.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=24) as pool:
        futs = [pool.submit(_download_confirm_https, r["file_name"], coco_dir, r["source"]) for r in coco_plan]
        ok = {fn for fn, status in (f.result() for f in futs) if status}
    coco_rows = []
    for r in coco_plan:
        if r["file_name"] in ok:
            r["file"] = (coco_dir / r["file_name"]).as_posix()
            coco_rows.append(r)
    print(f"[F4] Materialized fresh COCO val2017 confirmation: {len(coco_rows)}/{len(coco_plan)}", flush=True)

    f_engine = build_m2f_engine(freeze, "cuda")
    h_engine = build_tpnet_engine(h_freeze, "cuda")

    # 1. Paired Fresh COCO 6-class confirmation (M2-F vs M2-H)
    print("[F4] Evaluating 600 fresh COCO val2017 (M2-F vs M2-H)...", flush=True)
    f_gen_ranked, h_gen_ranked = {}, {}
    for row in coco_rows:
        with Image.open(row["file"]) as raw:
            img = raw.convert("RGB")
        f_gen_ranked[row["id"]] = f_engine.general.detect(img)
        h_gen_ranked[row["id"]] = h_engine.general.detect(img)

    id_tr = lambda r, w, h: (w, h)
    f_coco = ranked_report(coco_rows, f_gen_ranked, list(GENERAL_SIX), freeze["thresholds"], id_tr)
    h_coco = ranked_report(coco_rows, h_gen_ranked, list(GENERAL_SIX), h_freeze["thresholds"], id_tr)

    coco_groups = {}
    for row in coco_rows:
        fm = match([row], f_gen_ranked, list(GENERAL_SIX), freeze["thresholds"])
        hm = match([row], h_gen_ranked, list(GENERAL_SIX), h_freeze["thresholds"])
        coco_groups[row["id"]] = [[hm[c]["tp"], fm[c]["tp"], hm[c]["gt"]] for c in GENERAL_SIX]
    coco_boot = paired_recall_interval(coco_groups)

    # 2. Sign parity check on 20 non-test GTSDB dev golden images (confirming exact M2-H sign behavior!)
    gtsdb_dev = json.loads((PROCESSED_H / "gtsdb_dev.json").read_text(encoding="utf-8"))[:20]
    f_sign_p = _run_e2e_predictions(f_engine, gtsdb_dev)
    h_sign_p = _run_e2e_predictions(h_engine, gtsdb_dev)
    sign_exact_matches = 0
    for row in gtsdb_dev:
        fs = [(p["xyxy"], p["label"]) for p in f_sign_p[row["id"]] if p["class"] == "traffic_sign"]
        hs = [(p["xyxy"], p["label"]) for p in h_sign_p[row["id"]] if p["class"] == "traffic_sign"]
        if fs == hs:
            sign_exact_matches += 1

    # 3. Bosch Traffic Light: check if Zenodo is still 403; run paired DIAGNOSTIC on 732 Bosch dev (M2-F vs M2-H)
    z_probe = subprocess.run(
        ["curl", "-sIL", "--max-time", "10", "https://zenodo.org/records/12706046/files/dataset_test_rgb.zip?download=1"],
        capture_output=True, text=True,
    )
    z_status = z_probe.stdout.splitlines()[0] if z_probe.stdout else f"rc={z_probe.returncode}"
    bosch_dev = json.loads((PROCESSED_H / "bosch_dev.json").read_text(encoding="utf-8"))
    print(f"[F4] Bosch Zenodo test status: {z_status} -> running paired DIAGNOSTIC on 732 Bosch dev (M2-F vs M2-H)...", flush=True)
    f_l_ranked, h_l_ranked = {}, {}
    for row in bosch_dev:
        with Image.open(row["file"]) as raw:
            img = raw.convert("RGB")
        f_l_ranked[row["id"]] = f_engine.light_det.detect(img)
        h_l_ranked[row["id"]] = h_engine.light_det.detect(img)
    f_bosch_det = ranked_report(bosch_dev, f_l_ranked, ["traffic_light"], freeze["thresholds"], id_tr)
    h_bosch_det = ranked_report(bosch_dev, h_l_ranked, ["traffic_light"], h_freeze["thresholds"], id_tr)
    l_map = lambda b: b["label"].casefold() if b["label"].casefold() in {"red", "yellow", "green"} else None
    f_bosch_e2e = fine_report(bosch_dev, _run_e2e_predictions(f_engine, bosch_dev), "traffic_light", l_map, id_tr)
    h_bosch_e2e = fine_report(bosch_dev, _run_e2e_predictions(h_engine, bosch_dev), "traffic_light", l_map, id_tr)

    def _macro(rep):
        ap50 = [rep["ap"][c]["ap50"] for c in GENERAL_SIX if rep["ap"][c]["ap50"] is not None]
        ap95 = [rep["ap"][c]["ap50_95"] for c in GENERAL_SIX if rep["ap"][c]["ap50_95"] is not None]
        rec = [rep["operating"][c]["recall"] for c in GENERAL_SIX if rep["operating"][c]["recall"] is not None]
        prec = [rep["operating"][c]["precision"] for c in GENERAL_SIX if rep["operating"][c]["precision"] is not None]
        return {
            "macro_ap50": round(float(np.mean(ap50)), 5),
            "macro_ap50_95": round(float(np.mean(ap95)), 5),
            "macro_recall": round(float(np.mean(rec)), 5),
            "macro_precision": round(float(np.mean(prec)), 5),
        }

    report = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "freeze_verification": ver,
        "device": "cuda (RTX 5060 Ti 16GB)",
        "cohorts": {
            "coco_fresh_frames": len(coco_rows),
            "bosch_fresh_test_status": f"BLOCKED ({z_status})",
            "bosch_diagnostic_dev_frames": len(bosch_dev),
            "sign_parity_dev_golden_frames": len(gtsdb_dev),
        },
        "summary_comparison": {
            "coco_6class_fresh": {
                "m2h_baseline": _macro(h_coco),
                "m2f_final": _macro(f_coco),
                "paired_bootstrap_recall": coco_boot,
                "m2f_per_class": {
                    c: {
                        "ap50": round(f_coco["ap"][c]["ap50"], 5),
                        "recall": round(f_coco["operating"][c]["recall"], 5),
                        "precision": round(f_coco["operating"][c]["precision"], 5),
                    }
                    for c in GENERAL_SIX
                },
            },
            "bosch_light_diagnostic_dev": {
                "m2h_ap50": h_bosch_det["ap"]["traffic_light"]["ap50"],
                "m2f_ap50": f_bosch_det["ap"]["traffic_light"]["ap50"],
                "m2h_loc_recall": h_bosch_e2e["localization_recall"],
                "m2f_loc_recall": f_bosch_e2e["localization_recall"],
                "m2h_e2e_recall": h_bosch_e2e["end_to_end_recall"],
                "m2f_e2e_recall": f_bosch_e2e["end_to_end_recall"],
                "m2h_e2e_precision": h_bosch_e2e["end_to_end_precision"],
                "m2f_e2e_precision": f_bosch_e2e["end_to_end_precision"],
                "m2h_accepted_precision": h_bosch_e2e["accepted_precision_all"],
                "m2f_accepted_precision": f_bosch_e2e["accepted_precision_all"],
                "m2f_per_state": f_bosch_e2e["per_label"],
                "m2h_per_state": h_bosch_e2e["per_label"],
                "m2f_red_as_green": f_bosch_e2e["red_as_green"],
                "m2h_red_as_green": h_bosch_e2e["red_as_green"],
            },
            "sign_golden_dev_parity": {
                "exact_matches": sign_exact_matches,
                "total_frames": len(gtsdb_dev),
                "parity_pass": sign_exact_matches == len(gtsdb_dev),
            },
        },
        "details": {
            "coco": {"m2h": h_coco, "m2f": f_coco},
            "bosch_diagnostic": {"m2h_det": h_bosch_det, "m2f_det": f_bosch_det, "m2h_e2e": h_bosch_e2e, "m2f_e2e": f_bosch_e2e},
        },
    }
    (RESULTS_F / "confirmation.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report["summary_comparison"], indent=2))
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--freeze", action="store_true")
    parser.add_argument("--confirm", type=str, default=None)
    args = parser.parse_args()
    if args.freeze:
        build_freeze()
    if args.confirm:
        run_paired_confirmation(args.confirm)


if __name__ == "__main__":
    main()
