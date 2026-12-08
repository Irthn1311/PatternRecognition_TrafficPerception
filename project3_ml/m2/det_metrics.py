"""Detection AP and operating-point matching using frozen evaluator rules."""
import contextlib
import io
from collections import defaultdict

import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

from perception_core.detectors import iou
from project3_ml.m2.detection_data import size_bin


def xywh(box):
    x, y, xx, yy = box
    return [x, y, xx - x, yy - y]


def match(rows, predictions, classes, thresholds, min_iou=.5):
    metrics = {}
    for category in classes:
        localized, false_positive, ignored = 0, 0, 0
        pairs = []
        size = {key: [0, 0] for key in ("<16", "16-31", "32-63", "64+")}
        for row in rows:
            targets = [box for box in row["boxes"] if box["class"] == category and not box.get("crowd", False)]
            crowds = [box for box in row["boxes"] if box["class"] == category and box.get("crowd", False)]
            for box in targets:
                size[size_bin(box["xyxy"])][1] += 1
            used = set()
            proposals = [pred for pred in predictions[row["id"]] if pred["class"] == category
                         and pred["score"] >= thresholds.get(category, 0)]
            for pred in sorted(proposals, key=lambda p: -p["score"]):
                overlaps = [(iou(pred["xyxy"], gt["xyxy"]), -i) for i, gt in enumerate(targets) if i not in used]
                similarity, negative_i = max(overlaps, default=(0., 0))
                if similarity >= min_iou:
                    i = -negative_i
                    used.add(i)
                    localized += 1
                    size[size_bin(targets[i]["xyxy"])][0] += 1
                    pairs.append((row, targets[i], pred))
                elif any(crowd_overlap(pred["xyxy"], gt["xyxy"]) >= min_iou for gt in crowds):
                    ignored += 1
                else:
                    false_positive += 1
        support = sum(value[1] for value in size.values())
        denom = localized + false_positive
        metrics[category] = {"tp": localized, "fp": false_positive, "gt": support, "predictions": denom,
                             "crowd_ignored": ignored, "missed": support - localized,
                             "precision": localized / denom if denom else None,
                             "recall": localized / support if support else None,
                             "recall_by_max_side": {key: {"tp": tp, "gt": gt, "recall": tp / gt if gt else None}
                                                    for key, (tp, gt) in size.items()}, "pairs": pairs}
    return metrics


def crowd_overlap(pred, crowd):
    x, y, xx, yy = pred
    a, b, aa, bb = crowd
    area = (xx - x) * (yy - y)
    return max(0., min(xx, aa) - max(x, a)) * max(0., min(yy, bb) - max(y, b)) / area if area else 0.


def coco_ap(rows, predictions, classes):
    ids = {name: i for i, name in enumerate(classes, 1)}
    entries = [(row, box) for row in rows for box in row["boxes"] if box["class"] in ids]
    ground = COCO()
    ground.dataset = {"info": {}, "images": [{key: row[key] for key in ("id", "width", "height")} for row in rows],
                      "categories": [{"id": value, "name": name} for name, value in ids.items()],
                      "annotations": [{"id": i, "image_id": row["id"], "category_id": ids[box["class"]],
                                       "bbox": xywh(box["xyxy"]), "iscrowd": int(box.get("crowd", False)),
                                       "area": box.get("area", xywh(box["xyxy"])[2] * xywh(box["xyxy"])[3])}
                                      for i, (row, box) in enumerate(entries, 1)]}
    results = [{"image_id": row["id"], "category_id": ids[pred["class"]],
                "bbox": xywh(pred["xyxy"]), "score": pred["score"]}
               for row in rows for pred in predictions[row["id"]] if pred["class"] in ids]
    if not results:
        return {name: {"ap50": 0.0, "ap50_95": 0.0} if any(box["class"] == name for _, box in entries)
                else {"ap50": None, "ap50_95": None} for name in ids}
    with contextlib.redirect_stdout(io.StringIO()):
        ground.createIndex()
        evaluation = COCOeval(ground, ground.loadRes(results), "bbox")
        evaluation.params.catIds = list(ids.values())
        evaluation.params.imgIds = [row["id"] for row in rows]
        evaluation.evaluate()
        evaluation.accumulate()
    precision = evaluation.eval["precision"][:, :, :, 0, -1]

    def average(values):
        values = values[values >= 0]
        return float(values.mean()) if len(values) else None

    return {name: {"ap50": average(precision[0, :, i]), "ap50_95": average(precision[:, :, i])}
            for i, name in enumerate(ids)}


def tune_thresholds(rows, predictions, classes):
    result = {}
    for label in classes:
        best = (-1., .01)
        for threshold in (.03, .05, .10, .15, .20, .30, .40, .50, .65):
            stats = match(rows, predictions, [label], {label: threshold})[label]
            denominator = stats["gt"] + stats["predictions"]
            f1 = 2 * stats["tp"] / denominator if denominator else 0.
            best = max(best, (f1, threshold))
        result[label] = {"threshold": best[1], "development_f1": best[0]}
    return result


def compact(metrics):
    return {key: {k: v for k, v in value.items() if k != "pairs"} for key, value in metrics.items()}
