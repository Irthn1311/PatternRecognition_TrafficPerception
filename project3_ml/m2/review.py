"""Lock M2 artifacts, splits and operating rules before the held-out evaluator."""
import argparse
import random
import subprocess
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from perception_core.detectors import D0_PATH, D1_PATH, COCO_CLASSES
from perception_core.sign import normalize, pixels
from perception_core.sign_m1 import load_m1
from project3_ml.gtsrb import sha256
from project3_ml.m1.data import development_arrays, read_json, write_json
from project3_ml.m2.detection_data import read_frame
from project3_ml.m2.lights import LIGHT_PATH
from project3_ml.m2.lights_data import CACHE, RESULTS
from project3_ml.m2.preflight import SIGN_PATH

FREEZE = RESULTS / "freeze.json"
BRANCH = "feat/m2-traffic-perception"


def git(*args):
    return subprocess.check_output(["git", *args], text=True).strip()


@torch.inference_mode()
def sign_calibration(device):
    model, artifact = load_m1(SIGN_PATH)
    model.to(device).eval()
    images, labels = development_arrays("val")
    selected = np.concatenate([np.flatnonzero(labels == label)[:12] for label in range(43)])
    positive = [Image.fromarray(x) for x in images[selected]]
    # These validator crops come from GTSDB development images without annotated signs.
    background = []
    rng = random.Random(42)
    for row in read_json(CACHE / "gtsdb_manifest.json"):
        if row["split"] == "val" and not row["boxes"]:
            image = read_frame(row)
            for _ in range(12):
                side = rng.choice((24, 40, 64, 96))
                x, y = rng.randrange(image.width - side), rng.randrange(image.height - side)
                background.append(image.crop((x, y, x + side, y + side)))
    samples = positive + background
    stats = artifact["preprocess"]["stats"]
    confidences, choices = [], []
    for start in range(0, len(samples), 64):
        inputs = torch.stack([normalize(pixels(x), stats) for x in samples[start:start + 64]]).to(device)
        value, label = model(inputs).softmax(1).max(1)
        confidences.extend(value.cpu().tolist())
        choices.extend(label.cpu().tolist())
    n = len(positive)
    correct = np.asarray(choices[:n]) == labels[selected]
    confidences = np.array(confidences)
    curve = []
    for threshold in (.50, .65, .80, .90, .95, .975, .99, .995, .999):
        strong = confidences[:n] >= threshold
        curve.append({"threshold": threshold, "positive_coverage": float(strong.mean()),
                      "positive_selected_accuracy": float(correct[strong].mean()) if strong.any() else None,
                      "background_accept_rate": float((confidences[n:] >= threshold).mean()) if background else None})
    eligible = [item for item in curve if item["positive_selected_accuracy"] is not None
                and item["positive_selected_accuracy"] >= .98
                and item["background_accept_rate"] is not None and item["background_accept_rate"] <= .15]
    selected = max(eligible, key=lambda x: x["positive_coverage"]) if eligible else curve[-1]
    report = {"m1_checkpoint_sha256": sha256(SIGN_PATH), "positive_scope": "GTSRB development validation only",
              "negative_scope": "Deterministic crops in GTSDB no-annotated-sign development val frames",
              "positive_n": n, "background_n": len(background), "search": curve, "selected": selected,
              "development_target_met": bool(eligible), "score_semantics": "Uncalibrated max softmax"}
    write_json(RESULTS / "sign_rejection.json", report)
    return selected["threshold"]


def freeze(device):
    if FREEZE.exists():
        raise ValueError("M2 freeze already exists")
    light = read_json(RESULTS / "light_validation.json")
    d0, d1 = (read_json(RESULTS / f"{exp}_validation.json") for exp in ("d0", "d1"))
    torch.set_num_threads(2)
    threshold = sign_calibration(device)
    models = {"sign": (SIGN_PATH, read_json(Path("results/m1/freeze.json"))["deployment_sha256"]),
              "light": (LIGHT_PATH, light["selected_sha256"]), "d0": (D0_PATH, d0["checkpoint_sha256"]),
              "d1": (D1_PATH, d1["checkpoint_sha256"])}
    for path, digest in models.values():
        if sha256(path) != digest:
            raise ValueError(f"Checkpoint drift: {path.name}")
    audits = ("carla", "gtsdb", "coco", "bosch")
    manifests = {}
    for source in audits:
        path = CACHE / f"{source}_manifest.json"
        digest = read_json(RESULTS / f"{source}_data.json")["manifest_sha256"]
        if sha256(path) != digest:
            raise ValueError(f"Data drift: {source}")
        manifests[source] = {"path": path.as_posix(), "sha256": digest}
    config = {
        "state": "DEVELOPMENT_FROZEN_BEFORE_HELDOUT_EVAL", "branch": BRANCH,
        "models": {key: {"path": path.as_posix(), "sha256": digest} for key, (path, digest) in models.items()},
        "light_seed_checkpoints": [{key: row[key] for key in ("seed", "checkpoint", "sha256")}
                                   for row in light["L1"]],
        "manifests": manifests,
        "full_frame_categories": [label for label in COCO_CLASSES.values() if label != "stop_sign"] + ["traffic_sign"],
        "thresholds": {label: item["threshold"] for label, item in
                       (d0["thresholds"] | d1["validation_threshold"]).items()} | {"fine_sign": threshold},
        "protocol": {"ap": "COCO evaluator AP50 and AP50:95, maxDets100, all-area, crowd flag honored",
                     "detector_nms_iou": {"D0": .55, "D1": .45},
                     "ranked_score_floor": {"D0": .001, "D1": .01},
                     "operating_point": "Highest development F1 per class; tied threshold prefers higher score",
                     "sizes_max_side_px": ["<16", "16-31", "32-63", "64+"],
                     "fine_matching": "Class-agnostic within the target sign/light box family, ranked greedy IoU>=.5",
                     "dedup": "D1 generic sign takes precedence over overlapping D0 stop sign at IoU>=.5",
                     "light_filter": "Red one, yellow two, green three consecutive accepted observations on one track",
                     "heldout_light": "CARLA all frozen seeds and L0; Bosch selected LightCNN and L0 on compatible classes",
                     "heldout_detectors": "COCO D0 and GTSDB D1 plus integrated sign routes; no test tuning"},
        "d2": "NOT_RUN; BDD acquisition/terms unavailable in this session; keep fixed D0 and tested sign-specific D1",
    }
    write_json(FREEZE, config)
    print(config["thresholds"])


def verified_freeze(commit):
    if commit != git("rev-parse", "HEAD") or len(commit) != 40:
        raise ValueError("Use the published freeze checkout")
    remote = git("ls-remote", "origin", f"refs/heads/{BRANCH}").split()
    if not remote or subprocess.run(["git", "merge-base", "--is-ancestor", commit, remote[0]]).returncode != 0:
        raise ValueError("Freeze is not published")
    frozen = read_json(FREEZE)
    import json
    if frozen != json.loads(git("show", f"{commit}:{FREEZE.as_posix()}")) or git(
        "status", "--porcelain", "--untracked-files=no"
    ):
        raise ValueError("Tracked worktree differs from the freeze")
    for item in list(frozen["models"].values()) + list(frozen["manifests"].values()):
        if sha256(Path(item["path"])) != item["sha256"]:
            raise ValueError("Frozen material differs")
    return frozen


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--device", default="cuda", choices=("cpu", "cuda"))
    freeze(cli.parse_args().device)
