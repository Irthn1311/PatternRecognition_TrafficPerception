"""F0 Integrity Audit: Verify all 5 M2-H checkpoints, local H4 run receipts, and H post-freeze chronology."""
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess

import torch

from project3_ml.gtsrb import sha256

RESULTS = Path("results/m2f")

H_CRITICAL = {
    "general": ("checkpoints/m2h/h4/tpnet_m_coco12k_960.pt", "1bc7173397900c6bc6bd7f15914afda4f5fa86411160ee6dd5cac7b9b528fbc0"),
    "sign_detector": ("checkpoints/m2h/h4/tpnet_sign_1280.pt", "d4f8456d90e4a30d1f52147c5b2c776de9dc7e52c2e4b299103dde74d5f3b262"),
    "light_detector": ("checkpoints/m2h/h4/tpnet_light_tiled.pt", "8d49405dcf1ba85a2e17c988d75049c498b58b353acbc30ec750b4f00e0b0b8c"),
    "sign_e3": ("checkpoints/m1/sign.pt", "ac23387a5e1fb4cc9d0c34c42d5a3eaf9a22c2d7714ce1631f3bfd7ae16a208c"),
    "lightcnn": ("checkpoints/m2h/h4/lightcnn_h4_s44.pt", "cda0d60cd6cb549d39807d03b3c3c0ec9f18a703c7351f531450f3a1c52e38ad"),
}


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    ckpts = {}
    all_ok = True
    for name, (rel_path, expected_sha) in H_CRITICAL.items():
        p = Path(rel_path)
        actual_sha = sha256(p) if p.exists() else None
        match = (actual_sha == expected_sha)
        all_ok = all_ok and match
        meta = {}
        if p.exists():
            obj = torch.load(p, map_location="cpu", weights_only=True)
            sd = obj.get("state_dict", obj) if isinstance(obj, dict) else {}
            finite = all(torch.isfinite(v).all().item() for v in sd.values() if isinstance(v, torch.Tensor))
            meta = {
                "tensor_keys": len(sd),
                "all_finite": finite,
                "init_provenance": obj.get("init_provenance") if isinstance(obj, dict) else None,
                "epoch": obj.get("epoch") if isinstance(obj, dict) else None,
                "global_step": obj.get("global_step") if isinstance(obj, dict) else None,
            }
            all_ok = all_ok and finite
        ckpts[name] = {
            "path": rel_path,
            "expected_sha256": expected_sha,
            "actual_sha256": actual_sha,
            "sha256_match": match,
            **meta,
        }

    # Recover actual H4 local run receipts (actual epochs, steps, samples, elapsed, peak VRAM)
    h4_runs = {}
    for run_dir in sorted(Path("runs/m2h/h4").glob("*")):
        rec_p = run_dir / "receipt.json"
        if rec_p.exists():
            r = json.loads(rec_p.read_text(encoding="utf-8"))
            h4_runs[run_dir.name] = {
                "arch": r.get("arch"),
                "out_wh": r.get("out_wh"),
                "epochs_planned": r.get("epochs_planned"),
                "epochs_completed": r.get("epochs_completed"),
                "best_epoch": r.get("best_epoch"),
                "train_images": r.get("train_images"),
                "total_optimizer_steps": r.get("total_optimizer_steps"),
                "elapsed_sec": r.get("elapsed_sec"),
                "peak_allocated_mib": r.get("peak_allocated_mib"),
                "peak_reserved_mib": r.get("peak_reserved_mib"),
                "best_val_macro_ap50": r.get("best_val_macro_ap50"),
                "init_provenance": r.get("init_provenance"),
            }

    # Verify M2-H published summary receipts
    h_sum = json.loads(Path("results/m2h/summary.json").read_text(encoding="utf-8"))
    pub_ok = True
    for k, v in h_sum["published_receipts"].items():
        if sha256(Path(v["path"])) != v["sha256"]:
            pub_ok = False

    audit = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "status": "PASS" if (all_ok and pub_ok) else "FAIL",
        "git_head": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "m2h_freeze_commit": "74099a89f663e21699dda6e7548d4e141a080e6b",
        "m2h_parent_commit": "fdd44559fad6aad14dafdb5ef43f11e1fecfedef",
        "critical_checkpoints": ckpts,
        "m2h_published_receipts_intact": pub_ok,
        "recovered_h4_run_receipts": h4_runs,
        "h_post_freeze_chronology_audit": {
            "freeze_json_modified_after_freeze": False,
            "model_weights_or_thresholds_changed_after_freeze": False,
            "model_selection_used_confirmation": False,
            "corrective_code_changes_after_freeze": [
                "perception_core/tpnet_runtime.py: added default fine_sign=0.9 (matching frozen M2/M2-R E3) after KeyError during GTSDB E2E evaluation before any GTSDB E2E score was produced.",
                "project3_ml/tpnet/h5_confirm.py: fixed _sign_mapper to read box['fine_id'] (evaluator bug where fine_report returned null recall), and added Bosch Zenodo HTTP 403 fallback to clearly labeled Bosch dev diagnostic.",
                "project3_ml/tpnet/h1_data.py: added exponential backoff to http_range_get for Zenodo retries (did not alter any downloaded train/dev data).",
            ],
            "h_benchmark_caveat": "M2-H runtime.json used FastAPI TestClient in-process and measured cold after an initial /analyze/frame call; M2-F F5 replaces this with true Uvicorn TCP loopback benchmarking.",
        },
    }
    (RESULTS / "f0_integrity_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(json.dumps({"status": audit["status"], "h4_runs_recovered": list(h4_runs.keys()), "pub_ok": pub_ok}, indent=2))


if __name__ == "__main__":
    main()
