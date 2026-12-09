"""Audit the locked J01 attempts without importing MetaDrive or the controller."""

import argparse
import hashlib
import json
import math
from collections import Counter
from pathlib import Path
from statistics import median


def summarize(directory):
    records = []
    for name in ("A0", "B0", "B1", "B2"):
        attempt = json.loads((directory / f"{name}.json").read_bytes())
        frames = {row["frame"]["packet_id"]: row for row in attempt["timeline"]}
        actions = attempt["actions"]
        latencies = sorted(row["capture_response_ms"] for row in (actions or frames.values()))
        events = Counter(action["reason"] for action in actions)
        checks = {}
        for event in actions:
            frame = frames[event["packet_id"]]
            assert frame["frame"]["sha256"] == event["sha256"]
            assert frame["frame"]["sim_time_s"] == event["sim_time_s"]
            assert frame["outcome"] == "accepted"
            assert frame["metadata"]["clock_domain"] == "media"
            assert frame["metadata"]["source_timestamp_s"] == event["sim_time_s"]
            assert 1 <= event["steps"] <= 3
            reason = event["reason"]
            if reason.startswith("signal_observed"):
                phase = (round(event["sim_time_s"] * 10) + (0, 27, 59)[attempt["variant"]]) % 130
                actual = "red" if phase < 55 else "green" if phase < 112 else "yellow"
                assert event["light_label"] == actual
                assert event["state_before"]["signal_offset_m"] > 0
                longitudinal = event["actual_action"][1]
                assert longitudinal > 0 if actual == "green" else longitudinal < 0
                checks.setdefault(actual, []).append({"sim_time_s": event["sim_time_s"],
                                                       "offset_m": event["state_before"]["signal_offset_m"],
                                                       "speed_mps": event["state_before"]["speed_mps"],
                                                       "longitudinal": event["actual_action"][1]})
            if reason == "stop_observed_release":
                assert event["state_before"]["speed_mps"] < .15
                assert event["state_before"]["stop_offset_m"] > 0
                assert event["actual_action"][1] > 0
                checks["stop"] = {"sim_time_s": event["sim_time_s"],
                                  "offset_m": event["state_before"]["stop_offset_m"],
                                  "speed_mps": event["state_before"]["speed_mps"]}
        photo_pairs = 0
        for path in directory.glob(f"{name}-*.jpg"):
            record = json.loads(path.with_suffix(".json").read_bytes())
            source = record["frame"]
            actual_hash = hashlib.sha256(path.read_bytes()).hexdigest()
            assert actual_hash == source["sha256"] == frames[source["packet_id"]]["frame"]["sha256"]
            assert record["model"]["device"] == "cuda"
            photo_pairs += 1
        final = attempt["final"]
        records.append({"id": name, "mode": attempt["mode"], "wall_s": attempt["wall_s"],
                        "simulation_s": final["sim_time_s"], "wall_per_sim": attempt["wall_s"] / final["sim_time_s"],
                        "travelled_m": final["travelled_m"], "outcome": final["outcome"] or "wall_limit",
                        "frames": len(frames), "actions": len(actions), "matched_photo_pairs": photo_pairs,
                        "sampled_peak_gpu_mib": max(row["vram_mib"] for row in attempt["sampled_gpu"]),
                        "capture_response_ms": {"median": median(latencies),
                                                "p95_nearest_rank": latencies[math.ceil(len(latencies) * .95) - 1]},
                        "reasons": events, "stop_and_signal": checks})
    return {"status": "PASS", "scope": "Join recorded packets and actions, verify color schedule independently",
            "attempts": records}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    print(json.dumps(summarize(args.directory), indent=2))
