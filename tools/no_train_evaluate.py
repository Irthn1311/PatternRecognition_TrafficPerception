"""Summarize recorded runtime/control comparisons without using truth in the policy."""

import argparse
from collections import Counter
import json
import math
from pathlib import Path
import statistics


def read(path):
    return json.loads(path.read_bytes())


def p95(series):
    return sorted(series)[math.ceil(.95 * len(series)) - 1] if series else None


def performance(directory):
    protocol = read(directory / "protocol.json")
    candidate = protocol["candidate"]
    blocks = []
    for index in range(3):
        a, b = [read(directory / f"b{index}-{profile}.json") for profile in ("fp32", candidate)]
        assert [r["id"] for r in a["samples"]] == [r["id"] for r in b["samples"]] == protocol["request_order"]
        blocks.append({"block": index, "order": protocol["block_order"][index],
                       **{key: [a[key], b[key]] for key in ("p50_ms", "p95_ms", "throughput", "startup_ms",
                                                           "cold_request_ms", "peaks", "gpu_sampled_mib")}})
    a, b = [[r["wall_ms"] for i in range(3) for r in read(directory / f"b{i}-{profile}.json")["samples"]]
            for profile in ("fp32", candidate)]
    pairs = read(directory / "parity.json")["comparisons"]
    return {"protocol": protocol, "blocks": blocks, "requests_per_profile": len(a),
            "pooled_p50_ms": [statistics.median(a), statistics.median(b)],
            "pooled_p95_ms": [p95(a), p95(b)],
            "p50_improvement_pct": 100 * (1 - statistics.median(b) / statistics.median(a)),
            "peak_allocated_bytes": [max(row["peaks"][i]["allocated_bytes"] for row in blocks) for i in (0, 1)],
            "peak_reserved_bytes": [max(row["peaks"][i]["reserved_bytes"] for row in blocks) for i in (0, 1)],
            "peak_rss_bytes": [max(row["peaks"][i]["rss_bytes"] for row in blocks) for i in (0, 1)],
            "peak_sampled_gpu_mib": [max(v for row in blocks for v in row["gpu_sampled_mib"][i]) for i in (0, 1)],
            "serial_throughput_requests_per_s": [len(v) * 1000 / sum(v) for v in (a, b)],
            "parity": {"cases": len(pairs), "exact": sum(row["exact"] for row in pairs),
                       "unmatched_baseline": sum(row.get("baseline_count", 0) - row.get("matched", 0) for row in pairs),
                       "unmatched_candidate": sum(row.get("candidate_count", 0) - row.get("matched", 0) for row in pairs),
                       "fine_mismatch": sum(row.get("fine_mismatch", 0) for row in pairs),
                       "roi_mismatch": sum(not row.get("label_equal", True) for row in pairs),
                       "red_to_green": sum(row.get("red_to_green", 0) for row in pairs),
                       "largest_score_delta": max(row["score_delta"] for row in pairs),
                       "minimum_matched_iou": min((r["min_iou"] for r in pairs if r.get("min_iou") is not None), default=None)}}


def iou(p, q):
    intersection = max(0, min(p[2], q[2]) - max(p[0], q[0])) * max(0, min(p[3], q[3]) - max(p[1], q[1]))
    union = (p[2] - p[0]) * (p[3] - p[1]) + (q[2] - q[0]) * (q[3] - q[1]) - intersection
    return intersection / union if union > 0 else 0.


def calibration(directory):
    receipt = read(directory / "calibration.json")
    rows = []
    for capture in receipt["rows"]:
        actor, = capture["actors"]
        box = actor["truth_bbox"]
        category = "person" if actor["class"] == "pedestrian" else actor["class"]
        candidates = [(iou(box["bbox_xyxy_px"], det["bbox_xyxy_px"]), measurement)
                      for det, measurement in zip(capture["detections"], capture["ranges"])
                      if box and det["coarse_class"] == category]
        overlap, measurement = max(candidates, default=(0., None), key=lambda pair: pair[0])
        row = {"id": capture["id"], "class": category, "gt_gap_m": actor["forward_gap_m"],
               "gt_overlap": actor["lateral_gap_m"] <= 0., "iou": overlap, "status": "detection_unmatched"}
        if overlap >= .5:
            row["status"] = measurement["status"]
            if measurement["status"] == "valid":
                lo, hi = measurement["lateral_m"]
                row["estimated_overlap"] = lo <= 1.12 and hi >= -1.12
                row["error_m"] = measurement["gap_m"] - actor["forward_gap_m"]
        rows.append(row)
    relevant = [r for r in rows if 2.98 <= r["gt_gap_m"] <= 15.02]
    valid = [r for r in relevant if r["status"] == "valid"]
    errors = [abs(r["error_m"]) for r in valid]
    confusion = Counter((r["gt_overlap"], r["estimated_overlap"]) for r in valid)
    def by_group(field):
        groups = {}
        for group in sorted({r[field] for r in relevant}):
            subset = [r for r in relevant if r[field] == group]
            supported = [r["error_m"] for r in subset if r["status"] == "valid"]
            groups[str(group)] = {"n": len(subset), "valid": len(supported),
                                  "bias_m": statistics.mean(supported) if supported else None}
        return groups

    for row in rows:
        row["distance_bin_m"] = round(row["gt_gap_m"])
    return {"captures": len(rows), "by_class": by_group("class"), "by_distance_m": by_group("distance_bin_m"), "in_3_to_15m": len(relevant), "valid_in_3_to_15m": len(valid),
            "statuses_in_3_to_15m": dict(Counter(r["status"] for r in relevant)),
            "median_absolute_error_m": statistics.median(errors) if errors else None,
            "p95_absolute_error_m": p95(errors), "signed_bias_m": statistics.mean(r["error_m"] for r in valid) if valid else None,
            "lane_confusion_matched_valid_only": {f"truth_{a}_estimated_{b}": confusion[a, b]
                                                  for a in (False, True) for b in (False, True)}, "rows": rows}


def outcomes(directory):
    summaries = []
    for path in sorted(directory.glob("*/receipt.json")):
        receipt = read(path)
        frames = receipt["frames"]
        physics = [step for frame in frames for step in frame["physics"]]
        relevant = [actor["box_clearance_m"] for step in physics for actor in step["evaluator"]["actors"]]
        counters = Counter(frame["hazard_reason"] for frame in frames)
        in_envelope, missed, false_release = 0, 0, 0
        previous_hold = False
        for frame in frames:
            speed = frame["speed_mps"]
            threshold = 1.75 + speed * .3 + speed ** 2 / (2 * receipt["brake_bound_mps2"])
            hazard = any(row["ahead"] and row["forward_gap_m"] <= threshold and row["lateral_gap_m"] <= 0
                         for row in frame["evaluator"]["actors"])
            hard_braking = bool(frame["physics"]) and frame["physics"][0]["action"][1] <= -.99
            in_envelope += hazard
            missed += hazard and not hard_braking
            false_release += hazard and previous_hold and not hard_braking
            previous_hold = hard_braking
        summaries.append({"id": path.parent.name, "baseline": receipt["baseline"], "outcome": receipt["outcome"],
            "wall_s": receipt["wall_s"], "valid_api_frames": len(frames), "error": receipt["error"],
            "sim_s": physics[-1]["tick"] * .1 if physics else 0.,
            "distance_m": physics[-1]["evaluator"]["ego_xy"][0] - receipt["world"]["start_x"] if physics else 0.,
            "near_stop_samples": sum(frame["speed_mps"] < .15 for frame in frames[1:]),
            "minimum_axis_aligned_clearance_m": min(relevant, default=None), "hazard_reasons": dict(counters),
            "truth_inside_braking_envelope_frames": in_envelope,
            "truth_inside_envelope_without_full_brake_frames": missed,
            "release_into_truth_envelope_frames": false_release,
            "green_and_hazard_brake": sum(frame["base_reason"] == "signal_observed_green"
                                          and frame["hazard_reason"] in ("brake_for_lead", "yield_to_person", "hazard_unknown_hold")
                                          for frame in frames),
            "valid_range_frames": sum(any(r["status"] == "valid" for r in frame["ranges"]) for frame in frames),
            "hard_brake_frames": sum(bool(frame["physics"]) and frame["physics"][0]["action"][1] <= -.99 for frame in frames),
            "contacts": receipt["terminal_contacts"]})
    return summaries


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("kind", choices=("performance", "calibration", "outcomes"))
    cli.add_argument("source", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    result = {"performance": performance, "calibration": calibration, "outcomes": outcomes}[args.kind](args.source)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8", newline="\n")
