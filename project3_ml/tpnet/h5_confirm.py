"""H5 Freeze Builder and Fresh Paired Confirmation Evaluator (TPNet M2-H vs M2-R on same untouched cohorts)."""
import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import urllib.request
from zipfile import ZipFile

import numpy as np
from PIL import Image
import torch

from perception_core.contracts import FrameIdentity
from perception_core.refinement import ROI_LIMITS, build_refined
from perception_core.tpnet_runtime import TPNetDetectorAdapter, build_tpnet_engine
from project3_ml.gtsrb import LABELS as GTSRB_LABELS, sha256
from project3_ml.m2.det_metrics import coco_ap, match, tune_thresholds
from project3_ml.m2r.metrics import fine_report, paired_recall_interval, ranked_report
from project3_ml.tpnet.config import COARSE_CLASSES, GENERAL_SIX
from project3_ml.tpnet.h1_data import BOSCH_TEST_SIZE, BOSCH_TEST_URL, COCO_VAL_IMG_BASE, RemoteZipIndex, _download_one_coco

PROCESSED = Path("datasets/processed/m2h")
DOWNLOADS = Path("datasets/downloads/m2h")
RESULTS = Path("results/m2h")
FREEZE_PATH = RESULTS / "freeze.json"


def _git_head() -> str:
    return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()


def build_freeze() -> dict:
    """Tune operating thresholds strictly on DEV splits and write immutable results/m2h/freeze.json."""
    h4 = json.loads((RESULTS / "h4_results.json").read_text(encoding="utf-8"))
    gen_ckpt = Path(h4["selected_general"]["checkpoint"])
    sign_ckpt = Path(h4["sign_specialist"]["checkpoint"])
    light_ckpt = Path(h4["light_specialist"]["checkpoint"])
    lightcnn_ckpt = Path(h4["lightcnn_h4"]["selected"]["checkpoint"])
    sign_e3_ckpt = Path("checkpoints/m1/sign.pt")

    # Tune general 6-class operating thresholds on coco_dev_1k (DEV ONLY!)
    coco_dev = json.loads((PROCESSED / "coco_dev_1k.json").read_text(encoding="utf-8"))
    gen_adapter = TPNetDetectorAdapter(gen_ckpt, "cuda", allowed_classes=list(GENERAL_SIX), score_floor=0.01, max_det=200)
    gen_preds = {}
    for row in coco_dev:
        with Image.open(row["file"]) as raw:
            gen_preds[row["id"]] = gen_adapter.detect(raw)
    gen_tuned = tune_thresholds(coco_dev, gen_preds, list(GENERAL_SIX))
    thresholds = {k: v["threshold"] for k, v in gen_tuned.items()}

    # Sign threshold from dev (choose tiled vs full-frame based on dev AP50)
    sign_ff_ap = h4["sign_specialist"]["full_frame_1280_dev"]["ap50"]
    sign_tiled_ap = h4["sign_specialist"]["tiled_plus_full_dev"]["ap50"]
    use_sign_tiled = (sign_tiled_ap or 0.0) > (sign_ff_ap or 0.0)
    thresholds["traffic_sign"] = (
        h4["sign_specialist"]["tiled_plus_full_dev"]["tuned_threshold"]
        if use_sign_tiled else h4["sign_specialist"]["full_frame_1280_dev"]["threshold"]
    )

    # Light threshold from Bosch dev
    thresholds["traffic_light"] = h4["light_specialist"]["bosch_dev_tiled"]["tuned_threshold"]

    models = {
        "general": {"path": gen_ckpt.as_posix(), "sha256": sha256(gen_ckpt), "external_pretrained": False},
        "sign_detector": {"path": sign_ckpt.as_posix(), "sha256": sha256(sign_ckpt), "external_pretrained": False},
        "light_detector": {"path": light_ckpt.as_posix(), "sha256": sha256(light_ckpt), "external_pretrained": False},
        "sign": {"path": sign_e3_ckpt.as_posix(), "sha256": sha256(sign_e3_ckpt), "external_pretrained": False},
        "light": {"path": lightcnn_ckpt.as_posix(), "sha256": sha256(lightcnn_ckpt), "external_pretrained": False},
    }

    freeze = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "profile": "m2h",
        "precision": "FP32",
        "roi_caps": ROI_LIMITS,
        "full_frame_categories": list(COARSE_CLASSES),
        "general_classes": list(GENERAL_SIX),
        "models": models,
        "model_versions": [
            f"tpnet-{h4['selected_general']['arch']}-general-v1",
            "tpnet-sign-specialist-v1",
            "tpnet-light-specialist-v1",
            "gtsrb-e3-rescnn-s44-v1",
            "lightcnn-h4-bosch-carla-v1",
        ],
        "thresholds": thresholds,
        "score_floors": {"general": 0.01, "traffic_sign": 0.01, "traffic_light": 0.01},
        "sign_runtime": {"tiled": use_sign_tiled, "tile_size": 704, "tile_overlap": 0.20},
        "light_runtime": {"tiled": True, "tile_size": 640, "tile_overlap": 0.20},
        "confirmation_plan_hashes": {
            "gtsdb_confirm_plan": sha256(PROCESSED / "gtsdb_confirm_plan.json"),
            "bosch_confirm_plan": sha256(PROCESSED / "bosch_confirm_plan.json"),
            "coco_confirm_plan": sha256(PROCESSED / "coco_confirm_plan.json"),
            "preregistration": sha256(RESULTS / "h1_confirmation_preregistration.json"),
        },
        "pre_freeze_git_head": _git_head(),
    }
    FREEZE_PATH.write_text(json.dumps(freeze, indent=2), encoding="utf-8")
    print(json.dumps(freeze, indent=2))
    return freeze


def materialize_confirmation_pixels() -> tuple[list[dict], list[dict], list[dict]]:
    """Decode fresh confirmation pixels ONLY after freeze commit is pushed."""
    # 1. GTSDB (35 untouched official test frames from FullIJCNN2013.zip)
    gtsdb_plan = json.loads((PROCESSED / "gtsdb_confirm_plan.json").read_text(encoding="utf-8"))
    gtsdb_dir = PROCESSED / "confirm_gtsdb"
    gtsdb_dir.mkdir(parents=True, exist_ok=True)
    with ZipFile(DOWNLOADS / "FullIJCNN2013.zip") as zf:
        for row in gtsdb_plan:
            dest = gtsdb_dir / f"{row['id']:05d}.png"
            if not dest.exists():
                with zf.open(row["member"]) as fh:
                    with Image.open(fh) as im:
                        im.convert("RGB").save(dest)
            row["file"] = dest.as_posix()

    # 2. COCO val2017 (500 untouched images)
    coco_plan = json.loads((PROCESSED / "coco_confirm_plan.json").read_text(encoding="utf-8"))
    coco_dir = PROCESSED / "confirm_coco"
    coco_dir.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=24) as pool:
        futs = [pool.submit(_download_one_coco, r["file_name"], coco_dir, COCO_VAL_IMG_BASE) for r in coco_plan]
        ok = {fn for fn, status in (f.result() for f in futs) if status}
    coco_rows = []
    for r in coco_plan:
        if r["file_name"] in ok:
            r["file"] = (coco_dir / r["file_name"]).as_posix()
            coco_rows.append(r)

    # 3. Bosch test (untouched blocks via pure-Linux parallel HTTP Range requests)
    bosch_plan = json.loads((PROCESSED / "bosch_confirm_plan.json").read_text(encoding="utf-8"))
    bosch_dir = PROCESSED / "confirm_bosch"
    bosch_dir.mkdir(parents=True, exist_ok=True)
    missing_bosch = [r for r in bosch_plan if not (bosch_dir / f"{r['id']:05d}.png").exists()]
    bosch_blocked_reason = None
    if missing_bosch:
        try:
            test_idx = RemoteZipIndex(BOSCH_TEST_URL, BOSCH_TEST_SIZE, DOWNLOADS / "bosch_test_index.json")
            # Quick single-frame probe before launching pool
            first = missing_bosch[0]
            (bosch_dir / f"{first['id']:05d}.png").write_bytes(test_idx.read_member(first["member"]))
            def _dl_b(r):
                dest = bosch_dir / f"{r['id']:05d}.png"
                dest.write_bytes(test_idx.read_member(r["member"]))
            with ThreadPoolExecutor(max_workers=4) as pool:
                list(pool.map(_dl_b, missing_bosch[1:]))
        except Exception as exc:
            bosch_blocked_reason = f"BLOCKED_ZENODO_403: {exc}"
            bosch_plan = []
    for r in bosch_plan:
        r["file"] = (bosch_dir / f"{r['id']:05d}.png").as_posix()

    return coco_rows, gtsdb_plan, bosch_plan, bosch_blocked_reason


def _run_e2e_predictions(engine, rows: list[dict]) -> dict:
    preds = {}
    for idx, row in enumerate(rows):
        with Image.open(row["file"]) as raw:
            img = raw.convert("RGB")
        ident = FrameIdentity(episode_id="confirm", frame_id=idx, captured_monotonic_s=float(idx) * 0.1, source="eval")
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


def _sign_mapper(box: dict) -> str | None:
    cid = box.get("fine_id", box.get("class_id"))
    if cid is not None and 0 <= int(cid) < len(GTSRB_LABELS):
        return GTSRB_LABELS[int(cid)]
    lbl = box.get("label")
    return lbl if lbl in GTSRB_LABELS else None


def _light_mapper(box: dict) -> str | None:
    lbl = str(box.get("label", "")).casefold()
    return lbl if lbl in {"red", "yellow", "green"} else None


def _identity_transform(row, w, h):
    return (w, h)


def run_paired_confirmation(freeze_commit: str) -> dict:
    freeze = json.loads(FREEZE_PATH.read_text(encoding="utf-8"))
    m2r_freeze = json.loads(Path("results/m2r/freeze.json").read_text(encoding="utf-8"))

    print("[H5] Materializing fresh confirmation cohorts (post-freeze)...", flush=True)
    coco_rows, gtsdb_rows, bosch_rows, bosch_blocked_reason = materialize_confirmation_pixels()
    bosch_mode = "fresh_confirmation"
    if not bosch_rows:
        print(f"[H5] Fresh Bosch test blocked ({bosch_blocked_reason}); running clearly labeled paired DIAGNOSTIC on 732-frame Bosch dev...", flush=True)
        bosch_rows = json.loads((PROCESSED / "bosch_dev.json").read_text(encoding="utf-8"))
        bosch_mode = "DIAGNOSTIC_DEV_ONLY_FRESH_TEST_BLOCKED_ZENODO_403"
    print(f"[H5] Materialized: COCO={len(coco_rows)}, GTSDB={len(gtsdb_rows)}, Bosch={len(bosch_rows)} ({bosch_mode})", flush=True)

    # Load both frozen engines on the SAME desktop RTX 5060 Ti
    tpnet_engine = build_tpnet_engine(freeze, "cuda")
    m2r_engine = build_refined(m2r_freeze, "cuda")

    # 1. COCO 6-class General Detection (ranked AP + operating point)
    print("[H5] Evaluating COCO confirmation (TPNet vs M2-R)...", flush=True)
    tpnet_gen_ranked = {}
    m2r_gen_ranked = {}
    for row in coco_rows:
        with Image.open(row["file"]) as raw:
            img = raw.convert("RGB")
        tpnet_gen_ranked[row["id"]] = tpnet_engine.general.detect(img)
        m2r_gen_ranked[row["id"]] = [p for p in m2r_engine.d0.detect(img) if p["class"] in GENERAL_SIX]

    tpnet_coco = ranked_report(coco_rows, tpnet_gen_ranked, list(GENERAL_SIX), freeze["thresholds"], _identity_transform)
    m2r_coco = ranked_report(coco_rows, m2r_gen_ranked, list(GENERAL_SIX), m2r_freeze["thresholds"], _identity_transform)

    # Paired image bootstrap for COCO 6-class macro recall
    coco_groups = {}
    for row in coco_rows:
        t_m = match([row], tpnet_gen_ranked, list(GENERAL_SIX), freeze["thresholds"])
        m_m = match([row], m2r_gen_ranked, list(GENERAL_SIX), m2r_freeze["thresholds"])
        coco_groups[row["id"]] = [[m_m[c]["tp"], t_m[c]["tp"], m_m[c]["gt"]] for c in GENERAL_SIX]
    coco_boot = paired_recall_interval(coco_groups)

    # 2. GTSDB Sign Detection + E2E (with frozen E3)
    print("[H5] Evaluating GTSDB confirmation (TPNet vs M2-R)...", flush=True)
    tpnet_sign_ranked, m2r_sign_ranked = {}, {}
    for row in gtsdb_rows:
        with Image.open(row["file"]) as raw:
            img = raw.convert("RGB")
        tpnet_sign_ranked[row["id"]] = tpnet_engine.sign_det.detect(img)
        m2r_sign_ranked[row["id"]] = m2r_engine.d1.detect(img)

    tpnet_gtsdb_det = ranked_report(gtsdb_rows, tpnet_sign_ranked, ["traffic_sign"], freeze["thresholds"], _identity_transform)
    m2r_gtsdb_det = ranked_report(gtsdb_rows, m2r_sign_ranked, ["traffic_sign"], m2r_freeze["thresholds"], _identity_transform)
    tpnet_gtsdb_e2e = fine_report(gtsdb_rows, _run_e2e_predictions(tpnet_engine, gtsdb_rows), "traffic_sign", _sign_mapper, _identity_transform)
    m2r_gtsdb_e2e = fine_report(gtsdb_rows, _run_e2e_predictions(m2r_engine, gtsdb_rows), "traffic_sign", _sign_mapper, _identity_transform)

    # 3. Bosch Light Detection + E2E (with own LightCNN)
    print("[H5] Evaluating Bosch confirmation (TPNet vs M2-R)...", flush=True)
    tpnet_light_ranked, m2r_light_ranked = {}, {}
    for row in bosch_rows:
        with Image.open(row["file"]) as raw:
            img = raw.convert("RGB")
        tpnet_light_ranked[row["id"]] = tpnet_engine.light_det.detect(img)
        m2r_light_ranked[row["id"]] = m2r_engine.lights.detect(img)

    tpnet_bosch_det = ranked_report(bosch_rows, tpnet_light_ranked, ["traffic_light"], freeze["thresholds"], _identity_transform)
    m2r_bosch_det = ranked_report(bosch_rows, m2r_light_ranked, ["traffic_light"], m2r_freeze["thresholds"], _identity_transform)
    tpnet_bosch_e2e = fine_report(bosch_rows, _run_e2e_predictions(tpnet_engine, bosch_rows), "traffic_light", _light_mapper, _identity_transform)
    m2r_bosch_e2e = fine_report(bosch_rows, _run_e2e_predictions(m2r_engine, bosch_rows), "traffic_light", _light_mapper, _identity_transform)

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
        "freeze_commit": freeze_commit,
        "device": "cuda (RTX 5060 Ti 16GB)",
        "cohorts": {
            "coco_frames": len(coco_rows),
            "gtsdb_frames": len(gtsdb_rows),
            "bosch_frames": len(bosch_rows),
            "bosch_mode": bosch_mode,
            "bosch_fresh_blocked_reason": bosch_blocked_reason,
        },
        "summary_comparison": {
            "coco_6class": {"m2r_ref_pretrained": _macro(m2r_coco), "tpnet_m2h_scratch": _macro(tpnet_coco), "paired_bootstrap": coco_boot},
            "gtsdb_sign": {
                "m2r_ap50": m2r_gtsdb_det["ap"]["traffic_sign"]["ap50"],
                "tpnet_ap50": tpnet_gtsdb_det["ap"]["traffic_sign"]["ap50"],
                "m2r_e2e_recall": m2r_gtsdb_e2e["end_to_end_recall"],
                "tpnet_e2e_recall": tpnet_gtsdb_e2e["end_to_end_recall"],
                "m2r_e2e_precision": m2r_gtsdb_e2e["end_to_end_precision"],
                "tpnet_e2e_precision": tpnet_gtsdb_e2e["end_to_end_precision"],
            },
            "bosch_light": {
                "m2r_ap50": m2r_bosch_det["ap"]["traffic_light"]["ap50"],
                "tpnet_ap50": tpnet_bosch_det["ap"]["traffic_light"]["ap50"],
                "m2r_e2e_recall": m2r_bosch_e2e["end_to_end_recall"],
                "tpnet_e2e_recall": tpnet_bosch_e2e["end_to_end_recall"],
                "m2r_e2e_precision": m2r_bosch_e2e["end_to_end_precision"],
                "tpnet_e2e_precision": tpnet_bosch_e2e["end_to_end_precision"],
                "tpnet_per_state": tpnet_bosch_e2e["per_label"],
                "m2r_per_state": m2r_bosch_e2e["per_label"],
                "tpnet_red_as_green": tpnet_bosch_e2e["red_as_green"],
                "m2r_red_as_green": m2r_bosch_e2e["red_as_green"],
            },
        },
        "details": {
            "coco": {"m2r": m2r_coco, "tpnet": tpnet_coco},
            "gtsdb": {"m2r_det": m2r_gtsdb_det, "tpnet_det": tpnet_gtsdb_det, "m2r_e2e": m2r_gtsdb_e2e, "tpnet_e2e": tpnet_gtsdb_e2e},
            "bosch": {"m2r_det": m2r_bosch_det, "tpnet_det": tpnet_bosch_det, "m2r_e2e": m2r_bosch_e2e, "tpnet_e2e": tpnet_bosch_e2e},
        },
    }
    (RESULTS / "confirmation.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report["summary_comparison"], indent=2))
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--freeze", action="store_true")
    parser.add_argument("--confirm", type=str, default=None, help="Immutable freeze commit SHA")
    args = parser.parse_args()
    if args.freeze:
        build_freeze()
    if args.confirm:
        run_paired_confirmation(args.confirm)


if __name__ == "__main__":
    main()
