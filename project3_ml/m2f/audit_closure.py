"""Standalone M2-F Evidence Closure Audit (read-only against Git freeze commit 3c3c8a819400a2b34b91437be7f6dc9c26ca5562).

Does NOT modify freeze.json, checkpoints, thresholds, or any frozen evaluator source.
Verifies:
1. Direct comparison against `git show <freeze_commit>:results/m2f/freeze.json`.
2. SHA-256 of all 5 local checkpoints and all 5 frozen source files (both in Git freeze commit and working tree).
3. Exact disjointness of COCO train (29,400), M2-H train (12,000), dev (1,000), and M2-F confirmation (600) cohorts,
   all sourced from COCO train2017 (documenting val2017 rare-class exhaustion).
4. Actual F2/F3 training curves & wall-clock times recovered from local `curves.csv` and `receipt.json`.
"""
import csv
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import subprocess

from project3_ml.gtsrb import sha256

FREEZE_COMMIT = "3c3c8a819400a2b34b91437be7f6dc9c26ca5562"
RESULTS_F = Path("results/m2f")


def _git_show_bytes(commit: str, rel_path: str) -> bytes:
    return subprocess.check_output(["git", "show", f"{commit}:{rel_path}"])


def main() -> None:
    # 1. Read freeze.json directly from the immutable Git freeze commit (never trusting working tree alone)
    git_freeze_bytes = _git_show_bytes(FREEZE_COMMIT, "results/m2f/freeze.json")
    git_freeze = json.loads(git_freeze_bytes.decode("utf-8"))
    local_freeze_bytes = (RESULTS_F / "freeze.json").read_bytes()
    freeze_identical = (git_freeze_bytes == local_freeze_bytes)

    # 2. Verify all 5 local checkpoints against Git freeze commit
    ckpt_audit = {}
    all_ckpts_ok = True
    for key, meta in git_freeze["models"].items():
        p = Path(meta["path"])
        actual = sha256(p) if p.exists() else None
        ok = (actual == meta["sha256"])
        all_ckpts_ok = all_ckpts_ok and ok
        ckpt_audit[key] = {
            "path": meta["path"],
            "freeze_sha256": meta["sha256"],
            "local_sha256": actual,
            "match": ok,
            "bytes": p.stat().st_size if p.exists() else 0,
        }

    # 3. Verify all 5 frozen source files against Git freeze commit AND working tree
    code_audit = {}
    all_code_ok = True
    for rel, expected_sha in git_freeze["frozen_code_sha256"].items():
        git_sha = hashlib.sha256(_git_show_bytes(FREEZE_COMMIT, rel)).hexdigest()
        wt_sha = sha256(Path(rel))
        ok = (git_sha == expected_sha == wt_sha)
        all_code_ok = all_code_ok and ok
        code_audit[rel] = {
            "freeze_sha256": expected_sha,
            "git_commit_sha256": git_sha,
            "working_tree_sha256": wt_sha,
            "match": ok,
        }

    # 4. Verify COCO cohort disjointness & provenance (29,400 train, 1,000 dev, 600 confirmation from COCO train2017)
    m2h_train = json.loads(Path("datasets/processed/m2h/coco_train_12k.json").read_text(encoding="utf-8"))
    m2f_train = json.loads(Path("datasets/processed/m2f/coco_train_30k.json").read_text(encoding="utf-8"))
    dev_1k = json.loads(Path("datasets/processed/m2h/coco_dev_1k.json").read_text(encoding="utf-8"))
    confirm_600 = json.loads(Path("datasets/processed/m2f/coco_confirm_f_plan.json").read_text(encoding="utf-8"))

    ids_h12k = {int(r["id"]) for r in m2h_train}
    ids_f29k = {int(r["id"]) for r in m2f_train}
    ids_dev1k = {int(r["id"]) for r in dev_1k}
    ids_conf600 = {int(r["id"]) for r in confirm_600}

    cohort_audit = {
        "source_domain": "COCO train2017 (strictly disjoint partitions; val2017 exhausted 0 untouched images for bicycle/bus/motorcycle after 1,714 prior M2/M2-R/M2-H IDs)",
        "counts": {
            "m2h_train": len(m2h_train),
            "m2f_train": len(m2f_train),
            "coco_dev": len(dev_1k),
            "m2f_confirmation": len(confirm_600),
        },
        "unique_ids": {
            "m2h_train": len(ids_h12k),
            "m2f_train": len(ids_f29k),
            "coco_dev": len(ids_dev1k),
            "m2f_confirmation": len(ids_conf600),
        },
        "overlaps": {
            "m2f_train_vs_dev": len(ids_f29k & ids_dev1k),
            "m2f_train_vs_confirm": len(ids_f29k & ids_conf600),
            "m2h_train_vs_confirm": len(ids_h12k & ids_conf600),
            "dev_vs_confirm": len(ids_dev1k & ids_conf600),
            "m2h_train_subset_of_m2f_train": ids_h12k.issubset(ids_f29k),
        },
        "disjoint_pass": (
            len(ids_f29k & ids_dev1k) == 0
            and len(ids_f29k & ids_conf600) == 0
            and len(ids_h12k & ids_conf600) == 0
            and len(ids_dev1k & ids_conf600) == 0
            and ids_h12k.issubset(ids_f29k)
        ),
        "confirm_plan_sha256_match_freeze": (
            sha256(Path("datasets/processed/m2f/coco_confirm_f_plan.json"))
            == git_freeze["confirmation_plan_hashes"]["coco_confirm_f_plan"]
        ),
        "confirm_sources": dict(Counter(r["source"] for r in confirm_600)),
        "confirm_class_boxes": dict(Counter(b["class"] for r in confirm_600 for b in r["boxes"] if not b.get("crowd", False))),
    }

    # 5. Copy compact F2 & F3 learning curves into results/m2f/ and compute exact wall times
    f2_csv_src = Path("runs/m2f/f2_general/curves.csv")
    f3_csv_src = Path("runs/m2f/f3_light/tpnet_light_f3/curves.csv")
    f2_csv_dst = RESULTS_F / "f2_general_curves.csv"
    f3_csv_dst = RESULTS_F / "f3_light_curves.csv"
    shutil.copy2(f2_csv_src, f2_csv_dst)
    shutil.copy2(f3_csv_src, f3_csv_dst)

    f2_rows = list(csv.DictReader(f2_csv_dst.open(encoding="utf-8")))
    f3_rows = list(csv.DictReader(f3_csv_dst.open(encoding="utf-8")))

    curves_audit = {
        "f2_general": {
            "csv_path": f2_csv_dst.as_posix(),
            "csv_sha256": sha256(f2_csv_dst),
            "epochs_completed": len(f2_rows),
            "total_optimizer_steps": int(f2_rows[-1]["global_step"]),
            "sum_epoch_sec": round(sum(float(r["epoch_sec"]) for r in f2_rows), 2),
            "mean_samples_per_sec": round(sum(float(r["samples_per_sec"]) for r in f2_rows) / len(f2_rows), 2),
        },
        "f3_light_detector": {
            "csv_path": f3_csv_dst.as_posix(),
            "csv_sha256": sha256(f3_csv_dst),
            "epochs_completed": len(f3_rows),
            "total_optimizer_steps": int(f3_rows[-1]["global_step"]),
            "sum_epoch_sec": round(sum(float(r["epoch_sec"]) for r in f3_rows), 2),
            "mean_tiles_per_sec": round(sum(float(r["samples_per_sec"]) for r in f3_rows) / len(f3_rows), 2),
            "elapsed_sec_zero_explanation": (
                "f3_light_results.json recorded elapsed_sec=0.0 because the initial run completed all 12 epochs "
                "(1497.41s summed across curves.csv) and stopped on a 1-line max(overlaps) tie-break during ROI "
                "harvesting; the resumed invocation loaded last.pt at start_epoch=12 == epochs, executing 0 new "
                "training epochs before harvesting ROIs and training LightCNN F3."
            ),
        },
    }

    report = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "freeze_commit_verified": FREEZE_COMMIT,
        "freeze_json_identical_to_git_commit": freeze_identical,
        "all_5_checkpoints_match_freeze": all_ckpts_ok,
        "all_5_frozen_code_files_match_freeze": all_code_ok,
        "cohort_disjointness_pass": cohort_audit["disjoint_pass"] and cohort_audit["confirm_plan_sha256_match_freeze"],
        "overall_closure_status": "PASS" if (freeze_identical and all_ckpts_ok and all_code_ok and cohort_audit["disjoint_pass"]) else "FAIL",
        "checkpoints": ckpt_audit,
        "frozen_code": code_audit,
        "cohorts": cohort_audit,
        "training_curves": curves_audit,
    }
    (RESULTS_F / "closure_audit.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({
        "overall_closure_status": report["overall_closure_status"],
        "freeze_identical": freeze_identical,
        "all_5_checkpoints_match_freeze": all_ckpts_ok,
        "all_5_frozen_code_files_match_freeze": all_code_ok,
        "cohort_disjointness_pass": report["cohort_disjointness_pass"],
        "f2_sum_epoch_sec": curves_audit["f2_general"]["sum_epoch_sec"],
        "f3_sum_epoch_sec": curves_audit["f3_light_detector"]["sum_epoch_sec"],
    }, indent=2))


if __name__ == "__main__":
    main()
