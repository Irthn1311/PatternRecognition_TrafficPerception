"""Locked simulation cohort and visible-box diagnostics. GT stays outside the API."""

import argparse
import json
import subprocess
import time
from collections import Counter
from pathlib import Path

from .m4_transport import Perception, sha

TAXONOMY = {"sign": "traffic_sign", "pedestrian": "person", "cyclist": "bicycle"}


def write(path, value):
    with path.open("x", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2)
        handle.write("\n")


def iou(a, b):
    x1, y1, x2, y2 = a
    u1, v1, u2, v2 = b
    intersection = max(0, min(x2, u2) - max(x1, u1)) * max(0, min(y2, v2) - max(y1, v1))
    union = (x2 - x1) * (y2 - y1) + (u2 - u1) * (v2 - v1) - intersection
    return intersection / union if union else 0.


def score(truth, detections):
    scores = {}
    confusion = Counter()
    sizes = Counter()
    for kind in sorted({row["coarse_class"] for row in truth + detections}):
        eligible = [row for row in truth if row["coarse_class"] == kind and row["visibility"] == "visible"]
        ignored = [row for row in truth if row["coarse_class"] == kind and row["visibility"] == "ignored"]
        candidates = [row for row in detections if row["coarse_class"] == kind]
        row = Counter(support=len(eligible), ignored=len(ignored))
        unmatched = set(range(len(eligible)))
        for obj in eligible:
            x1, y1, x2, y2 = obj["bbox_xyxy_px"]
            side = min(x2 - x1, y2 - y1)
            sizes[f"{kind}:{'<16' if side < 16 else '16-31' if side < 32 else '>=32'}"] += 1
        for pred in sorted(candidates, key=lambda value: -value["detector_score"]):
            accepted = pred.get("classifier_status") == "known" and pred.get("classifier_label") is not None
            overlaps = [(iou(pred["bbox_xyxy_px"], eligible[index]["bbox_xyxy_px"]), -index) for index in unmatched]
            overlap, neg_idx = max(overlaps, default=(0, 0))
            if overlap >= .5:
                row["tp"] += 1
                index = -neg_idx
                unmatched.remove(index)
                expected = eligible[index]["fine"]
                if expected is not None:
                    label = pred.get("classifier_label")
                    if accepted and kind == "traffic_sign":
                        label = 14 if label in ("Stop", "stop", "14") else label
                    row["fine_accepted"] += int(accepted)
                    row["fine_correct"] += int(accepted and label == expected)
                    row["fine_wrong"] += int(accepted and label != expected)
                    row["fine_reject"] += int(not accepted)
                    confusion[f"{kind}:{expected}->{label if accepted else 'reject'}"] += 1
            elif any(iou(pred["bbox_xyxy_px"], obj["bbox_xyxy_px"]) >= .5 for obj in ignored):
                row["suppressed"] += 1
            else:
                row["fp"] += 1
                row["fine_fp_accepted"] += int(accepted)
        row["fn"] = len(unmatched)
        for index in unmatched:
            expected = eligible[index]["fine"]
            if expected is not None:
                confusion[f"{kind}:{expected}->miss"] += 1
        scores[kind] = row
    return scores, confusion, sizes


def ratios(classes):
    def divide(x, y):
        return x / y if y else None
    return {kind: dict(row) | {
        "precision": divide(row["tp"], row["tp"] + row["fp"]),
        "recall": divide(row["tp"], row["support"]),
        "f1": divide(2 * row["tp"], 2 * row["tp"] + row["fn"] + row["fp"]),
        **({"fine_recall": divide(row["fine_correct"], row["support"]),
            "fine_precision": divide(row["fine_correct"], row["fine_accepted"] + row["fine_fp_accepted"])}
           if kind in {"traffic_sign", "traffic_light"} else {}),
    } for kind, row in classes.items()}


def annotations(world, rgb):
    import numpy as np

    from .world_smoke import projected_box

    rows = []
    for obj in world.objects:
        node = world.faces[obj.fine] if obj.coarse == "traffic_light" else obj.node
        project = projected_box(node, world.camera, world.env.engine.render)
        row = {"coarse_class": TAXONOMY.get(obj.coarse, obj.coarse), "instance": obj.instance, "fine": obj.fine}
        if not project:
            rows.append(row | {"visibility": "out_of_view"})
            continue
        x1, y1, x2, y2 = project["bbox_xyxy_px"]
        node.hide()
        try:
            absent, _ = world.rgb()
        finally:
            node.show()
        crop = (slice(y1, y2), slice(x1, x2))
        diff = np.max(np.abs(rgb[crop].astype("int16") - absent[crop].astype("int16")), axis=2)
        ys, xs = np.nonzero(diff >= 14)
        pixels = len(xs)
        box = [int(x1 + xs.min()), int(y1 + ys.min()), int(x1 + xs.max() + 1), int(y1 + ys.max() + 1)] if pixels else None
        visible = box and pixels >= 10 and min(box[2] - box[0], box[3] - box[1]) >= 3
        rows.append(row | {"bbox_xyxy_px": box if visible else [x1, y1, x2, y2],
                           "projection": project, "changed_pixels": pixels,
                           "visibility": "visible" if visible else "ignored" if pixels else "invisible"})
    return rows


def record(output):
    import io

    from PIL import Image

    from .m4_world import EVAL_SEEDS, EVAL_TICKS, SCENES, TrafficWorld, scenario

    root = Path(__file__).resolve().parents[2]
    lock = subprocess.check_output(
        ["git", "log", "--diff-filter=A", "-1", "--format=%H", "--", "docs/M4_EVALUATION_PROTOCOL.md"],
        cwd=root, text=True).strip()
    if not lock:
        raise RuntimeError("Commit the protocol before recording")
    output.mkdir(parents=True, exist_ok=False)
    write(output / "manifest.json", {"lock_commit": lock, "slots": EVAL_TICKS,
                                     "scenarios": [scenario(scene, seed) for scene in SCENES for seed in EVAL_SEEDS]})
    evidence = []
    for scene in SCENES:
        for seed in EVAL_SEEDS:
            episode = f"{scene}-{seed}"
            print("Capturing", episode, flush=True)
            world = TrafficWorld(scene, seed)
            try:
                write(output / f"{episode}.json", world.setup | {"graphics": world.graphics()})
                alive = True
                for tick in EVAL_TICKS:
                    while alive and world.tick < tick:
                        alive = world.step()
                    row = {"episode": episode, "tick": tick, "scene": scene, "seed": seed}
                    if not alive:
                        evidence.append(row | {"missing": "World terminated before scheduled slot"})
                        continue
                    rgb, _ = world.rgb()
                    with io.BytesIO() as encoded:
                        Image.fromarray(rgb).save(encoded, format="JPEG", quality=88)
                        image = encoded.getvalue()
                    name = f"{episode}-{tick:03d}.jpg"
                    (output / name).write_bytes(image)
                    evidence.append(row | {"path": name, "sha256": sha(image), "bytes": len(image),
                                           "annotations": annotations(world, rgb), "telemetry": world.telemetry()})
            finally:
                world.close()
    write(output / "ground_truth.json", evidence)


def evaluate(output, port, receipts):
    truths = json.loads((output / "ground_truth.json").read_text("utf-8"))
    client = Perception(port)
    model = client.registry()
    with (output / "predictions.jsonl").open("x", encoding="utf-8") as raw:
        for row in truths:
            episode = row["episode"]
            if "missing" in row:
                continue
            image = (output / row["path"]).read_bytes()
            if sha(image) != row["sha256"]:
                raise RuntimeError(f"Image digest differs: {row['path']}")
            started = time.monotonic()
            response = client.infer(image, model)
            duration = (time.monotonic() - started) * 1000
            info = {"episode": episode, "tick": row["tick"], "sha256": row["sha256"], "tcp_ms": duration}
            raw.write(json.dumps(info | {"model": model, "response": response}) + "\n")
            raw.flush()
            print(episode, row["tick"], len(response["detections"]), round(duration), flush=True)
    report(output, receipts)


def report(output, receipts):
    manifest = output / "manifest.json"
    truths = json.loads((output / "ground_truth.json").read_text("utf-8"))
    raw = (output / "predictions.jsonl").read_bytes()
    predictions = [json.loads(line) for line in raw.splitlines()]
    indexed = {(row["episode"], row["tick"]): row for row in predictions}
    if len(indexed) != len(predictions):
        raise ValueError("Duplicate raw prediction identities")
    counts, episodes = {}, {}
    confusion, sizes, visibility, negatives = Counter(), Counter(), Counter(), Counter()
    missing = []
    model = predictions[0]["model"]
    for row in truths:
        episode = row["episode"]
        per = episodes.setdefault(episode, {"valid": 0, "classes": {}})
        prediction = indexed.pop((episode, row["tick"]), None)
        if not prediction:
            missing.append(row if "missing" in row else
                           {"episode": episode, "tick": row["tick"], "missing": "Prediction unavailable"})
            continue
        if prediction["sha256"] != row["sha256"] or prediction["model"] != model:
            raise ValueError("Raw prediction digest or provenance does not match")
        per["valid"] += 1
        stats, labels, bins = score(row["annotations"], prediction["response"]["detections"])
        for obj in row["annotations"]:
            visibility[f"{obj['coarse_class']}:{obj['fine']}:{obj['visibility']}"] += 1
        for kind, data in stats.items():
            counts.setdefault(kind, Counter()).update(data)
            per["classes"].setdefault(kind, Counter()).update(data)
            if not data["support"] and not data["ignored"]:
                negatives[kind] += data["fp"]
        confusion.update(labels)
        sizes.update(bins)
    if indexed:
        raise ValueError("Unexpected raw prediction identities")
    eligible = [row["f1"] for row in ratios(counts).values() if row["support"]]
    result = {"status": "PASS" if len(predictions) == 90 and not missing else "PARTIAL", "planned": 90,
              "valid": len(predictions), "missing": missing, "model": model,
              "manifest_sha256": sha(manifest.read_bytes()), "protocol_lock": json.loads(manifest.read_bytes())["lock_commit"],
              "ground_truth_sha256": sha((output / "ground_truth.json").read_bytes()),
              "predictions_sha256": sha(raw),
              "fine_acceptance": "API classifier_status=known plus non-null classifier_label",
              "classes": ratios(counts), "macro_f1": sum(eligible) / len(eligible) if eligible else None,
              "fine_confusion": dict(confusion), "size_support": dict(sizes), "visibility": dict(visibility),
              "negative_frame_fp_by_class": dict(negatives),
              "episodes": {key: value | {"classes": ratios(value["classes"])} for key, value in episodes.items()}}
    receipts.mkdir(parents=True, exist_ok=True)
    write(receipts / "evaluation.json", result)
    write(receipts / "evaluation_manifest.json", json.loads(manifest.read_bytes()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=("record", "evaluate", "report"))
    parser.add_argument("--output", type=Path, default=Path("runs/m4/evaluation"))
    parser.add_argument("--receipts", type=Path, default=Path("results/m4"))
    parser.add_argument("--api-port", type=int, default=8043)
    args = parser.parse_args()
    if args.operation == "record":
        record(args.output)
    elif args.operation == "evaluate":
        evaluate(args.output, args.api_port, args.receipts)
    else:
        report(args.output, args.receipts)
