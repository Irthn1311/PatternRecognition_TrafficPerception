"""Paired detection/ROI metrics, including thin-object size and occlusion."""
from collections import Counter, defaultdict

import numpy as np

from perception_core.detectors import iou
from project3_ml.m2.det_metrics import coco_ap, compact, match
from project3_ml.m2r.data import box_size


def sizes(rows, matched, family, transform):
    hits = {(row["id"], tuple(gt["xyxy"])) for row, gt, _ in matched}
    counts = defaultdict(lambda: [0, 0])
    for row in rows:
        for gt in row["boxes"]:
            if gt["class"] != family or gt.get("crowd", False):
                continue
            w,h = box_size(gt)
            hit = (row["id"], tuple(gt["xyxy"])) in hits
            px = transform(row,w,h)
            keys = [("width", width_bin(w)), ("min_side",width_bin(min(w,h))),
                    ("input_min_side",width_bin(min(px))), ("input_width",width_bin(px[0])),
                    ("aspect", "thin" if min(w/h,h/w)<.5 else "compact")]
            if "occluded" in gt:
                keys.append(("occlusion", "occluded" if gt["occluded"] else "visible"))
            if "label" in gt:
                keys.append(("state",gt["label"]))
            for key in keys:
                counts[key][0] += hit
                counts[key][1] += 1
    result=defaultdict(dict)
    for (family,value),(hits,total) in sorted(counts.items()):
        result[family][value]={"tp":hits,"gt":total,"recall":hits/total}
    return dict(result)


def width_bin(value):
    if value < 8:
        return "<8"
    if value < 16:
        return "8-15"
    if value < 32:
        return "16-31"
    return "32+"


def ranked_report(rows,predictions,classes,thresholds,transform):
    operating=match(rows,predictions,classes,thresholds)
    output={"frames":len(rows),"ap":coco_ap(rows,predictions,classes),"operating":compact(operating),"sizes":{}}
    for label in classes:
        output["sizes"][label]=sizes(rows,operating[label]["pairs"],label,transform)
        contexts = {}
        for context, frames in (
            ("annotated_empty", [row for row in rows if not row["boxes"]]),
            ("annotated_busy", [row for row in rows if len(row["boxes"]) >= 5]),
            ("annotated_1_to_4", [row for row in rows if 1 <= len(row["boxes"]) < 5]),
        ):
            subset = match(frames, predictions, [label], thresholds)[label]
            contexts[context] = {"frames": len(frames), **{key: subset[key] for key in ("tp", "fp", "gt")}}
        output["sizes"][label]["frame_context"] = contexts
        misses=Counter()
        for row in rows:
            candidates=[p for p in predictions[row["id"]] if p["class"]==label]
            for gt in row["boxes"]:
                if gt["class"]!=label or gt.get("crowd",False):
                    continue
                best=max((iou(p["xyxy"],gt["xyxy"]) for p in candidates),default=0)
                if best>=.5:
                    misses["proposal_iou_ge_05"]+=1
                elif best>=.2:
                    misses["proposal_iou_02_to_05"]+=1
                else:
                    misses["proposal_iou_lt_02"]+=1
        output["operating"][label]["localization_diagnostic"] = dict(misses)
    return output


def fine_report(rows,predictions,category,mapper,transform):
    category_predictions = {row["id"]: [p for p in predictions[row["id"]] if p["class"] == category]
                            for row in rows}
    matched=match(rows,category_predictions,[category],{})[category]
    gt_total=Counter(mapper(box) for row in rows for box in row["boxes"] if box["class"]==category)
    correct=accepted=localized=ignored=0
    confusion=Counter()
    per_category=defaultdict(Counter)
    per_size=defaultdict(Counter)
    for row in rows:
        for gt in row["boxes"]:
            if gt["class"]!=category or mapper(gt) is None:
                continue
            per_category[mapper(gt)]["gt"]+=1
            per_size[width_bin(box_size(gt)[0])]["gt"]+=1
    for _,gt,pred in matched["pairs"]:
        label=mapper(gt)
        observed=pred["label"]
        if label is None:
            ignored+=1
            confusion[f"non_actionable->{observed or 'unknown'}"]+=1
            continue
        localized+=1
        accepted+=observed is not None
        correct+=observed==label
        per_category[label]["localized"]+=1
        per_category[label]["fine_correct"]+=observed==label
        per_size[width_bin(box_size(gt)[0])]["localized"]+=1
        per_size[width_bin(box_size(gt)[0])]["fine_correct"]+=observed==label
        confusion[f"{label}->{observed or 'unknown'}"]+=1
    total=sum(v for k,v in gt_total.items() if k is not None)
    predicted=matched["predictions"]-ignored
    known = sum(p["label"] is not None for items in category_predictions.values() for p in items)
    wrong_non_actionable = sum(count for key, count in confusion.items()
                               if key.startswith("non_actionable->") and key != "non_actionable->unknown")
    return {"compatible_gt":total,"localized_compatible":localized,"fine_accepted":accepted,
            "correct":correct,"predictions":predicted,"missing_or_wrong":total-correct,
            "wrong_or_unmatched":predicted-correct,
            "localization_recall":localized/total if total else None,
            "conditional_accuracy":correct/accepted if accepted else None,
            "conditional_coverage":accepted/localized if localized else None,
            "end_to_end_recall":correct/total if total else None,
            "end_to_end_precision":correct/predicted if predicted else None,
            "accepted_predictions_all":known,"accepted_precision_all":correct/known if known else None,
            "accepted_off_or_unsupported":wrong_non_actionable,
            "excluded_incompatible_gt":gt_total[None],"ignored_matched_incompatible":ignored,
            "red_as_green":confusion["red->green"],"red_gt":gt_total["red"],"matched_confusion":dict(confusion),
            "per_label":{k:dict(v) for k,v in per_category.items()},"per_width":{k:dict(v) for k,v in per_size.items()},
            "box_localization_strata":sizes(rows,matched["pairs"],category,transform)}


def paired_recall_interval(groups, samples=2000):
    """Bootstrap held-out groups jointly; groups hold per-class [baseline TP, refined TP, GT]."""
    values = np.asarray(list(groups.values()), dtype=np.int64)
    totals = values.sum(axis=0)
    usable = totals[:, 2] > 0
    if not usable.any():
        return {"method": "descriptive; no positive labels", "groups": len(values)}
    values = values[:, usable, :]
    observed = totals[usable]
    result = {"groups": len(values), "baseline_tp": observed[:, 0].tolist(),
              "refined_tp": observed[:, 1].tolist(), "gt": observed[:, 2].tolist(),
              "observed_delta": float(np.mean((observed[:, 1] - observed[:, 0]) / observed[:, 2]))}
    if len(values) < 10:
        return result | {"method": "descriptive; fewer than ten source blocks"}
    rng = np.random.default_rng(2303)
    aggregates = values[rng.integers(0, len(values), size=(samples, len(values)))].sum(axis=1)
    complete = (aggregates[:, :, 2] > 0).all(axis=1)
    good = aggregates[complete]
    delta = ((good[:, :, 1] - good[:, :, 0]) / good[:, :, 2]).mean(axis=1)
    return result | {"method": "paired percentile bootstrap over dataset grouping proxies",
                     "replicates": int(complete.sum()),
                     "interval95": np.percentile(delta, [2.5, 97.5]).tolist() if len(delta) else None}
