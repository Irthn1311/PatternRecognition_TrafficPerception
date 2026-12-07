"""Freeze on validation, then evaluate exactly the committed checkpoint list."""
import argparse
import csv
import io
import json
import shutil
import statistics
import subprocess
from collections import defaultdict
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image

from perception_core.sign_m1 import ARCHITECTURES, load_m1
from project3_ml.gtsrb import LABELS, TEST, TEST_GT, sha256
from project3_ml.m1.data import (DOWNLOADS, MANIFEST_HASH, RESULTS, SIZE, SOURCE_HASHES,
                                 digest_json, read_json, transform, write_json)
from project3_ml.m1.train import RUNS, evaluate, norm_tensors, seed_everything

BRANCH = "feat/m1-sign-recognition"
FREEZE = RESULTS / "freeze.json"
DEPLOYMENT = Path("checkpoints/m1/sign.pt")
CONFIG = Path("experiments/m1_sign.json")
TEST_COUNT = 12630
METRICS = ("macro_f1", "accuracy", "macro_precision", "macro_recall")


def git(*args):
    return subprocess.check_output(["git", *args], text=True).strip()


def aggregate(runs, key):
    groups = defaultdict(list)
    for row in runs:
        groups[row["experiment"]].append(row)
    return {experiment: {
        "seeds": sorted(row["seed"] for row in rows),
        "metrics": {metric: {
            "mean": statistics.mean(row[key][metric] for row in rows),
            "sample_sd": statistics.stdev(row[key][metric] for row in rows) if len(rows) > 1 else None,
        } for metric in METRICS},
    } for experiment, rows in sorted(groups.items())}


def freeze(seeds, stop_reason):
    if FREEZE.exists() or (RESULTS / "test.json").exists():
        raise ValueError("A freeze or official test result already exists")
    config = read_json(CONFIG)
    if seeds != config["seed_schedule"][:len(seeds)]:
        raise ValueError("Freeze seeds must be the first balanced rounds in the declared schedule")
    if len(seeds) < len(config["seed_schedule"]) and not stop_reason:
        raise ValueError("Document the practical resource-bounded stop before a partial freeze")
    data = read_json(RESULTS / "data.json")
    runs = [read_json(RUNS / f"{key}-seed{seed}" / "run.json")
            for seed in seeds for key in ARCHITECTURES]
    for row in runs:
        if (row["manifest_sha256"] != MANIFEST_HASH or row["config_sha256"] != digest_json(config)
                or row["preprocess_sha256"] != data["preprocess_sha256"]
                or sha256(Path(row["best_checkpoint"])) != row["best_checkpoint_sha256"]):
            raise ValueError(f"Unverified run: {row['run_id']}")
    stats = aggregate(runs, "validation")
    ranking = sorted(ARCHITECTURES, key=lambda key: (-stats[key]["metrics"]["macro_f1"]["mean"],
                                                    next(row["parameters"] for row in runs
                                                         if row["experiment"] == key), key))
    selected = min((row for row in runs if row["experiment"] == ranking[0]),
                   key=lambda row: (-row["validation"]["macro_f1"], row["seed"]))
    if DEPLOYMENT.exists() and sha256(DEPLOYMENT) != selected["best_checkpoint_sha256"]:
        raise ValueError("An incompatible checkpoint already exists at the M1 deployment path")
    if not DEPLOYMENT.exists():
        DEPLOYMENT.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(selected["best_checkpoint"], DEPLOYMENT)
    _, artifact = load_m1(DEPLOYMENT)
    assert artifact["experiment"] == selected["experiment"] and artifact["seed"] == selected["seed"]
    receipt = {
        "state": "VALIDATION_FROZEN_TEST_UNOPENED", "branch": BRANCH,
        "validation_ranking": ranking, "seed_schedule": config["seed_schedule"], "completed_seeds": seeds,
        "resource_bounded_stop": stop_reason, "validation_summary": stats,
        "selection_rule": "Mean best validation macro-F1 across matched seeds; tie: fewer parameters, then ID",
        "checkpoint_rule": "Highest validation macro-F1 within the selected configuration; tie: lower seed",
        "primary_metric": "43-class macro-F1 with zero division = 0",
        "secondary_metrics": list(METRICS[1:]),
        "test_protocol": "All listed checkpoints once, same crop/resize/normalization, no augmentation or selection",
        "archive_sha256": SOURCE_HASHES, "manifest_sha256": MANIFEST_HASH,
        "preprocess_sha256": data["preprocess_sha256"], "config": config, "config_sha256": digest_json(config),
        "selected_run": selected["run_id"], "selected_experiment": selected["experiment"],
        "deployment_checkpoint": DEPLOYMENT.as_posix(), "deployment_sha256": sha256(DEPLOYMENT),
        "runs": [{key: row[key] for key in ("experiment", "seed", "run_id", "best_epoch", "epochs",
                                          "best_checkpoint", "best_checkpoint_sha256", "source_commit",
                                          "resume_checkpoint_sha256")}
                 | {"validation": {metric: row["validation"][metric] for metric in METRICS}}
                 for row in runs],
    }
    e0 = RUNS / "E0" / "validation.json"
    if e0.exists():
        classical = read_json(e0)
        path = Path(classical["checkpoint"])
        if sha256(path) != classical["checkpoint_sha256"] or classical["manifest_sha256"] != MANIFEST_HASH:
            raise ValueError("Unverified supplemental checkpoint")
        receipt["supplemental_e0"] = classical
    write_json(RESULTS / "validation_runs.json", runs)
    write_json(FREEZE, receipt)
    return receipt


def verified_freeze(commit):
    if len(commit) != 40 or any(char not in "0123456789abcdef" for char in commit):
        raise ValueError("Provide the full freeze commit SHA")
    if git("rev-parse", "HEAD") != commit:
        raise ValueError("Evaluate from the pushed freeze HEAD")
    remote = git("ls-remote", "origin", f"refs/heads/{BRANCH}").split()
    if not remote or subprocess.run(["git", "merge-base", "--is-ancestor", commit, remote[0]],
                                    check=False).returncode != 0:
        raise ValueError("The evaluated freeze must already be published on the candidate branch")
    receipt = json.loads(git("show", f"{commit}:{FREEZE.as_posix()}"))
    if receipt != read_json(FREEZE) or git("status", "--porcelain", "--untracked-files=no"):
        raise ValueError("Tracked code and freeze receipt must match the published commit")
    if receipt["state"] != "VALIDATION_FROZEN_TEST_UNOPENED" or len(receipt["runs"]) < 3:
        raise ValueError("A complete validation selection is required for the official test")
    if sha256(DEPLOYMENT) != receipt["deployment_sha256"]:
        raise ValueError("Deployment artifact differs from the freeze")
    for row in receipt["runs"]:
        if sha256(Path(row["best_checkpoint"])) != row["best_checkpoint_sha256"]:
            raise ValueError("Frozen checkpoint differs from the local artifact")
    return receipt


def official_arrays():
    """Used only by the evaluator after verifying the pushed freeze."""
    for name in (TEST, TEST_GT):
        if sha256(DOWNLOADS / name) != SOURCE_HASHES[name]:
            raise ValueError(f"Held-out archive hash mismatch: {name}")
    with ZipFile(DOWNLOADS / TEST_GT) as archive:
        csv_members = [name for name in archive.namelist() if name.lower().endswith(".csv")]
        member, = csv_members
        text = archive.read(member).decode("utf-8-sig")
        table = csv.DictReader(io.StringIO(text), delimiter=";")
        table.fieldnames = [name.strip().casefold() for name in table.fieldnames]
        required = {"filename", "width", "height", "roi.x1", "roi.y1", "roi.x2", "roi.y2", "classid"}
        if len(set(table.fieldnames)) != len(table.fieldnames) or not required <= set(table.fieldnames):
            raise ValueError("Unexpected official test GT columns")
        labels = list(table)
    images = np.empty((TEST_COUNT, SIZE, SIZE, 3), dtype=np.uint8)
    targets = np.empty(TEST_COUNT, dtype=np.int64)
    names = [row["filename"] for row in labels]
    if len(names) != TEST_COUNT or len(set(names)) != TEST_COUNT:
        raise ValueError("Test GT does not contain 12,630 unique image identities")
    with ZipFile(DOWNLOADS / TEST) as archive:
        ppm = [name for name in archive.namelist() if name.lower().endswith(".ppm")]
        members = {Path(name).name: name for name in ppm}
        if len(ppm) != TEST_COUNT or set(members) != set(names):
            raise ValueError("Official test image/GT bijection failed")
        for i, row in enumerate(labels):
            targets[i] = int(row["classid"])
            if not 0 <= targets[i] < len(LABELS):
                raise ValueError("Test ground truth class outside ontology")
            with Image.open(io.BytesIO(archive.read(members[row["filename"]]))) as image:
                if (image.width, image.height) != (int(row["width"]), int(row["height"])):
                    raise ValueError(f"Test image dimensions disagree with GT: {row['filename']}")
                x1, y1, x2, y2 = (int(row[f"roi.{axis}"]) for axis in ("x1", "y1", "x2", "y2"))
                images[i] = transform(image, (x1, y1, x2 + 1, y2 + 1))
    if set(targets) != set(range(len(LABELS))):
        raise ValueError("Expected all 43 classes in the official test")
    return images, targets, names


def official_test(commit):
    output = RESULTS / "test.json"
    if output.exists():
        raise ValueError("Official test results already exist")
    receipt = verified_freeze(commit)
    device = receipt["config"]["device"]
    import torch
    seed_everything(42, device)
    images, targets, names = official_arrays()
    batch = receipt["config"]["batch"]
    runs = []
    for row in receipt["runs"]:
        model, artifact = load_m1(Path(row["best_checkpoint"]))
        model.to(device, memory_format=torch.channels_last)
        norm = norm_tensors(artifact["preprocess"], device)
        batches = ((torch.from_numpy(images[i:i + batch]), torch.from_numpy(targets[i:i + batch]))
                   for i in range(0, len(images), batch))
        metrics, actual, predictions = evaluate(model, batches, norm, device, receipt["config"]["amp"])
        errors = np.flatnonzero(actual != predictions)[:24].tolist()
        np.save(RUNS / f"test_predictions_{row['run_id']}.npy", predictions, allow_pickle=False)
        runs.append({**row, "test": metrics,
                     "examples": [{"member": names[i], "actual": int(actual[i]),
                                   "prediction": int(predictions[i])} for i in errors]})
        print(json.dumps({"run_id": row["run_id"], **{key: metrics[key] for key in METRICS}}), flush=True)
    result = {"freeze_commit": commit, "freeze_sha256": sha256(FREEZE), "count": len(images),
              "archive_sha256": SOURCE_HASHES, "selected_run": receipt["selected_run"],
              "device": device, "test_summary": aggregate(runs, "test"), "runs": runs}
    if "supplemental_e0" in receipt:
        from project3_ml.m1.classical import frozen_test
        result["supplemental_e0"] = frozen_test(receipt["supplemental_e0"], images, targets)
    write_json(output, result)
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="command", required=True)
    selection = sub.add_parser("freeze")
    selection.add_argument("--seeds", required=True, type=int, nargs="+")
    selection.add_argument("--resource-stop")
    test = sub.add_parser("test")
    test.add_argument("--freeze-commit", required=True)
    args = cli.parse_args()
    if args.command == "freeze":
        print(json.dumps(freeze(args.seeds, args.resource_stop), indent=2))
    else:
        official_test(args.freeze_commit)
