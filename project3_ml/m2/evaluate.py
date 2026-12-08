"""Score only frozen M2 candidates on the bounded held-out cohorts."""
import argparse
import statistics
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from perception_core.contracts import Detection, FrameIdentity
from perception_core.detectors import iou, pixel_box
from perception_core.full_frame import FullFrame
from perception_core.light import LIGHT_LABELS, LightModel, roi_pixels
from perception_core.sign_m1 import load_m1
from perception_core.tracking import Tracker
from project3_ml.gtsrb import LABELS, sha256
from project3_ml.m1.data import read_json, write_json
from project3_ml.m1.train import resources
from project3_ml.m2.det_metrics import coco_ap, compact, match
from project3_ml.m2.detection_data import COCO_CLASSES, read_frame
from project3_ml.m2.lights import hsv_features, hsv_rule, probabilities, rejection, scores
from project3_ml.m2.lights_data import CACHE, RESULTS
from project3_ml.m2.review import verified_freeze

RUN = Path("runs/m2")


def loaded_engine(config, device):
    def path(key):
        data = config["models"][key]
        candidate = Path(data["path"])
        if sha256(candidate) != data["sha256"]:
            raise ValueError(f"Runtime artifact mismatch: {key}")
        return candidate

    sign, artifact = load_m1(path("sign"))
    sign.to(device)
    light = LightModel(path("light"), device)
    return FullFrame(path("d0"), path("d1"), light, sign, artifact["preprocess"]["stats"], config["thresholds"], device)


def hsv_eval(images, baseline):
    area, brightness = hsv_features(images, baseline["saturation"], baseline["value"])
    return hsv_rule(area, brightness, baseline["minimum"], baseline["dominance"], baseline["cover"])


def eval_carla(config, device):
    audit = read_json(RESULTS / "carla_data.json")
    path = CACHE / "carla_test.npz"
    if sha256(path) != audit["cache_sha256"]["test"]:
        raise ValueError("CARLA holdout cache differs")
    with np.load(path, allow_pickle=False) as archive:
        images, labels = archive["images"], archive["labels"]
    validation = read_json(RESULTS / "light_validation.json")
    original = hsv_eval(images, validation["L0"])
    results = []
    for checkpoint in config["light_seed_checkpoints"]:
        path = Path(checkpoint["checkpoint"])
        if sha256(path) != checkpoint["sha256"]:
            raise ValueError("Frozen LightCNN seed checkpoint differs")
        light = LightModel(path, device)
        probs = probabilities(light.model, images, light.stats, device)
        results.append({"seed": checkpoint["seed"], "raw": scores(labels, probs.argmax(1)),
                        "operating": rejection(probs, labels, light.threshold)})
    f1 = [record["raw"]["macro_f1"] for record in results]
    return {"holdout": "CARLA prefix-disjoint in-domain proxy", "L0": scores(labels, original),
            "L1": results, "L1_macro_f1_mean": statistics.mean(f1), "L1_macro_f1_sample_sd": statistics.stdev(f1)}


def identity(fid=0, source="m2_eval", clock=None):
    return FrameIdentity(episode_id="m2-heldout", source=source, frame_id=fid,
                         captured_monotonic_s=clock if clock is not None else time.monotonic())


def bboxes(result):
    return [{"xyxy": list(d.bbox_xyxy_px), "class": d.coarse_class, "score": d.detector_score,
             "label": d.classifier_label, "classifier_status": d.classifier_status,
             "classifier_score": d.classifier_score} for d in result.detections]


def fine_metrics(rows, predictions, category, mapper, oracle):
    matches = match(rows, predictions, [category], {})[category]
    compatible = sum(mapper(gt) is not None for row in rows for gt in row["boxes"] if gt["class"] == category)
    localized = accepted = correct = incompatible_matches = 0
    failures = []
    for row, gt, pred in matches["pairs"]:
        label = mapper(gt)
        if label is None:
            incompatible_matches += 1
            continue
        localized += 1
        if pred["label"] is not None:
            accepted += 1
            correct += pred["label"] == label
        if pred["label"] != label and len(failures) < 24:
            failures.append({"source_id": row["id"], "truth": label, "prediction": pred["label"],
                             "detector_score": pred["score"], "classifier_score": pred["classifier_score"]})
    pred_n = matches["predictions"] - incompatible_matches
    return {"compatible_gt": compatible, "localized_compatible": localized, "localization_recall": localized / compatible,
            "conditional_accepted_accuracy": correct / accepted if accepted else None,
            "conditional_coverage": accepted / localized if localized else None, "end_to_end_tp": correct,
            "end_to_end_recall": correct / compatible, "end_to_end_precision": correct / pred_n if pred_n else None,
            "total_relevant_detections": pred_n, "ignored_matched_incompatible": incompatible_matches,
            "missing_or_wrong": compatible - correct, "wrong_or_unmatched_predictions": pred_n - correct,
            "oracle": oracle, "errors": failures}


def sign_label(gt):
    return LABELS[gt["fine_id"]]


def bosch_label(gt):
    return gt["label"] if gt["label"] in LIGHT_LABELS[:3] else None


def eval_detection(engine, config):
    thresholds = config["thresholds"]
    coco = [row for row in read_json(CACHE / "coco_manifest.json") if row["split"] == "holdout"]
    gtsdb = [row for row in read_json(CACHE / "gtsdb_manifest.json") if row["split"] == "holdout"]
    coco_predictions = {row["id"]: engine.d0.detect(read_frame(row)) for row in coco}
    signs, integrated = {}, {}
    oracle_total = oracle_known = oracle_correct = 0
    for row in gtsdb:
        image = read_frame(row)
        signs[row["id"]] = engine.d1.detect(image)
        integrated[row["id"]] = bboxes(engine.analyze(image, identity()))
        crops = [image.crop(gt["xyxy"]) for gt in row["boxes"]]
        outputs = engine.sign_classifications(crops) if crops else []
        oracle_total += len(outputs)
        oracle_known += sum(item["label"] is not None for item in outputs)
        oracle_correct += sum(item["label"] == sign_label(gt) for item, gt in zip(outputs, row["boxes"]))
    torch.cuda.synchronize() if engine.device == "cuda" else None
    classes = list(COCO_CLASSES.values())
    sign_classes = ["traffic_sign"]
    oracle = {"gt": oracle_total, "accepted": oracle_known, "correct": oracle_correct,
              "accuracy_at_coverage": oracle_correct / oracle_known if oracle_known else None,
              "coverage": oracle_known / oracle_total}
    return {"D0": {"images": len(coco), "AP": coco_ap(coco, coco_predictions, classes),
                   "operating": compact(match(coco, coco_predictions, classes, thresholds))},
            "D1": {"images": len(gtsdb), "AP": coco_ap(gtsdb, signs, sign_classes),
                   "operating": compact(match(gtsdb, signs, sign_classes, thresholds))},
            "gtsdb_full_pipeline": fine_metrics(gtsdb, integrated, "traffic_sign", sign_label, oracle)}


def three_class(labels, ids):
    result = scores(labels, ids)
    result["compatible_3class_macro_f1"] = statistics.mean(result["per_class"][label]["f1"]
                                                            for label in LIGHT_LABELS[:3])
    result.pop("macro_f1")
    return result


def tracked_eval(engine, rows, frame_ids):
    tracker, oracle_tracker = Tracker(), Tracker()
    series, oracle_series = [], []
    for frame_index in frame_ids:
        row = next(value for value in rows if value["id"] == frame_index)
        frame = identity(frame_index, "bosch_clip", 1. + frame_index / 15)
        picture = read_frame(row)
        result = engine.analyze(picture, frame)
        detections, states = tracker.update(frame, result.detections)
        lights = [gt for gt in row["boxes"] if bosch_label(gt)]
        oracle_results = engine.light.classify([picture.crop(gt["xyxy"]) for gt in lights]) if lights else []
        oracle_detections = []
        for gt, prediction in zip(lights, oracle_results):
            box = pixel_box(gt["xyxy"], *picture.size)
            oracle_detections.append(Detection(bbox_xyxy_px=box, coarse_class="traffic_light",
                                               detector_score=1., model_id="oracle_localization_diagnostic",
                                               classifier_status=prediction["status"], classifier_label=prediction["label"],
                                               classifier_score=prediction["score"]))
        oracle_tracked, oracle_states = oracle_tracker.update(frame, tuple(oracle_detections))
        for output, tracked, signal_states in ((series, detections, states),
                                               (oracle_series, oracle_tracked, oracle_states)):
            state_labels = {state["track_id"]: state["label"] for state in signal_states}
            output.append({"index": frame_index, "gt": [{"xyxy": gt["xyxy"], "label": gt["label"]} for gt in lights],
                           "detections": [{"id": d.track_id, "class": d.coarse_class,
                                           "bbox": list(d.bbox_xyxy_px), "raw": d.classifier_label,
                                           "filtered": state_labels.get(d.track_id)} for d in tracked]})
    return {"scope": "Contiguous official Bosch frames at nominal 15 FPS. GT identity not provided.",
            "full_frame": track_metrics(series), "oracle_localization_diagnostic": track_metrics(oracle_series),
            "series": series, "oracle_series": oracle_series}


def track_metrics(series):
    matched = {"raw": [], "filtered": []}
    gt_total = 0
    times = {"red_to_green": {"raw": [], "filtered": []}, "green_to_red": {"raw": [], "filtered": []}}
    previous_truth = []
    next_proxy_id = 0
    previous = {}
    flips = {"raw": 0, "filtered": 0}
    consecutive = {"raw": 0, "filtered": 0}
    pending = []
    event_counts = {"red_to_green": 0, "green_to_red": 0}
    for row in series:
        gt_total += len(row["gt"])
        used = set()
        associations = []
        for gt in row["gt"]:
            options = [(iou(gt["xyxy"], item["bbox"]), index, item)
                       for index, item in enumerate(row["detections"])
                       if item["class"] == "traffic_light" and index not in used]
            similarity, index, detection = max(options, default=(0., -1, None))
            if similarity >= .5:
                used.add(index)
                associations.append((gt, detection))
            else:
                associations.append((gt, None))
        current = {}
        current_truth = []
        paired_ids = set()
        for gt, detection in associations:
            candidates = [(iou(gt["xyxy"], prior["xyxy"]), -proxy)
                          for proxy, prior in previous_truth if proxy not in paired_ids]
            similarity, neg_id = max(candidates, default=(0., 0))
            if similarity >= .3:
                proxy = -neg_id
                paired_ids.add(proxy)
                prior = next(old for number, old in previous_truth if number == proxy)
                event = f"{prior['label']}_to_{gt['label']}"
                if event in event_counts:
                    event_counts[event] += 1
                    pending.extend({"event": event, "key": key, "track": proxy, "label": gt["label"],
                                    "start": row["index"]} for key in matched)
            else:
                proxy = next_proxy_id
                next_proxy_id += 1
            current_truth.append((proxy, gt))
            for key in matched:
                prediction = detection[key] if detection else None
                matched[key].append((gt["label"], prediction))
                if detection:
                    pair = (detection["id"], key)
                    if pair in previous and previous[pair] is not None and prediction is not None:
                        consecutive[key] += 1
                        flips[key] += previous[pair] != prediction
                    current[pair] = prediction
            for event in pending[:]:
                if event["track"] != proxy:
                    continue
                if gt["label"] != event["label"]:
                    pending.remove(event)
                elif detection is not None and detection[event["key"]] == event["label"]:
                    times[event["event"]][event["key"]].append((row["index"] - event["start"]) * 1000 / 15)
                    pending.remove(event)
        previous = current
        previous_truth = current_truth
    return {"frames": len(series), "compatible_gt": gt_total,
            "tracked_detections": sum(len(row["detections"]) for row in series),
            "track_instances": len({det["id"] for row in series for det in row["detections"]}),
            "states": {key: {"state_matches": sum(a == b for a, b in pairs),
                             "abstained": sum(b is None for _, b in pairs),
                             "wrong_accept": sum(b is not None and a != b for a, b in pairs),
                             "observed_flicker": flips[key], "consecutive_valid_labels": consecutive[key]}
                       for key, pairs in matched.items()},
            "direct_transition_observed_delays_ms": times,
            "direct_transition_gt_counts_iou_proxy": event_counts,
            "tracking_identity_metrics": "NOT_RUN; no annotated track IDs"}


def eval_bosch(engine, baseline):
    source = read_json(CACHE / "bosch_manifest.json")
    rows = []
    images, labels = [], []
    for row in source["images"]:
        picture = read_frame(row)
        for gt in row["boxes"]:
            if gt["oracle_cohort"] and bosch_label(gt):
                images.append(roi_pixels(picture.crop(gt["xyxy"])))
                labels.append(LIGHT_LABELS.index(gt["label"]))
        rows.append({**row, "id": row["index"], "boxes": [
            {**gt, "class": "traffic_light", "crowd": False} for gt in row["boxes"]]})
    x, y = np.asarray(images), np.asarray(labels)
    l0 = hsv_eval(x, baseline)
    p = probabilities(engine.light.model, x, engine.light.stats, engine.device)
    oracle = {"L0": three_class(y, l0), "L1": three_class(y, p.argmax(1)),
              "L1_operating": rejection(p, y, engine.light.threshold), "denominator": len(y),
              "scope": "Compatible red/yellow/green crops from official sequence, balanced cohort"}
    integrated = {row["id"]: bboxes(engine.analyze(read_frame(row), identity())) for row in rows}
    return {"oracle": oracle, "full_pipeline": fine_metrics(rows, integrated, "traffic_light", bosch_label, oracle),
            "tracking": {name: tracked_eval(engine, rows, clip) for name, clip in source["clips"].items()}}


def evaluate(commit, device):
    if (RESULTS / "heldout.json").exists():
        raise ValueError("Frozen evaluation output already exists")
    config = verified_freeze(commit)
    torch.set_num_threads(2)
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    engine = loaded_engine(config, device)
    carla = eval_carla(config, device)
    print("CARLA held-out complete", flush=True)
    detection = eval_detection(engine, config)
    print("COCO and GTSDB held-out complete", flush=True)
    bosch = eval_bosch(engine, read_json(RESULTS / "light_validation.json")["L0"])
    report = {"freeze_commit": commit, "freeze_sha256": sha256(RESULTS / "freeze.json"),
              "device": device, "precision": "FP32", "carla": carla, "detection": detection, "bosch": bosch,
              "seconds": time.perf_counter() - started, **resources(device)}
    write_json(RESULTS / "heldout.json", report)
    print("Frozen evaluation complete", flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--freeze-commit", required=True)
    cli.add_argument("--device", default="cuda", choices=("cpu", "cuda"))
    args = cli.parse_args()
    evaluate(args.freeze_commit, args.device)
