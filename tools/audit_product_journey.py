"""Collect every predeclared journey attempt from the real bridge and CUDA model."""

import argparse
import hashlib
import json
import subprocess
import time
from pathlib import Path

import requests

ATTEMPTS = (("A0", "observe", 0, 130), ("B0", "synchronous", 0, 145),
            ("B1", "synchronous", 1, 145), ("B2", "synchronous", 2, 145))


def main(port, destination):
    destination.mkdir(parents=True, exist_ok=False)
    session = requests.Session()
    session.trust_env = False
    base = f"http://127.0.0.1:{port}/sim-live/"
    protocol = Path("docs/PRODUCT_JOURNEY_PROTOCOL.md").read_bytes()

    def get(subpath):
        response = session.get(base + subpath, timeout=6)
        response.raise_for_status()
        return response

    def post(action, **values):
        response = session.post(base + "command", json={"action": action, **values}, timeout=6)
        response.raise_for_status()

    index = []
    for name, mode, variant, budget in ATTEMPTS:
        began = time.monotonic()
        series, packets, marks, devices = [], set(), set(), []
        signals_at = stop_at = None
        status = {}
        try:
            post("start", scene="J01", mode=mode, variant=variant)
            epoch = None
            prev_tick = -1
            while time.monotonic() - began < budget:
                status = get("status").json()
                if status["state"] in {"error", "ended"}:
                    break
                if status["state"] != "running":
                    time.sleep(.18)
                    continue
                epoch = status["episode"]
                snap = status["telemetry"]
                tick = snap["tick"]
                if tick != prev_tick:
                    series.append(snap)
                    prev_tick = tick
                if len(series) % 30 == 3 and (not devices or len(series) != devices[-1]["observations"]):
                    used = subprocess.check_output(["nvidia-smi", "--query-gpu=memory.used",
                                                    "--format=csv,noheader,nounits"], text=True, timeout=4).strip()
                    devices.append({"observations": len(series), "vram_mib": int(used), "tick": tick})
                decision = snap["decision"] or {}
                reason = decision.get("reason")
                if reason and reason not in marks and decision.get("packet_id"):
                    packet = decision["packet_id"]
                    row = get("result/" + packet).json()
                    jpeg = get("frame/" + packet).content
                    assert hashlib.sha256(jpeg).hexdigest() == decision["sha256"] == row["frame"]["sha256"]
                    (destination / f"{name}-{reason}.jpg").write_bytes(jpeg)
                    (destination / f"{name}-{reason}.json").write_text(json.dumps(row, indent=2), encoding="utf-8")
                    marks.add(reason)
                    packets.add(packet)
                if reason and reason.startswith("signal_") and "approach" not in reason:
                    signals_at = tick if signals_at is None else signals_at
                    if tick - signals_at >= 160 and any(str(reason).startswith(x) for x in ("signal_unknown", "signal_observed_red", "signal_observed_yellow")):
                        break
                if reason == "stop_unknown_hold":
                    stop_at = tick if stop_at is None else stop_at
                    if tick - stop_at >= 60:
                        break
                time.sleep(.18)
            diagnostics = get("diagnostics").json()
            timeline = [row for row in diagnostics["timeline"] if row["frame"]["world_episode"] == epoch]
            actions = [row for row in diagnostics["actions"] if row["packet_id"].startswith(str(epoch) + "-")]
            record = {"name": name, "mode": mode, "variant": variant, "wall_s": time.monotonic() - began,
                      "simulation_ended": status.get("state") == "ended", "final": status.get("telemetry"),
                      "error": status.get("error"), "series": series, "timeline": timeline, "actions": actions,
                      "sampled_gpu": devices}
            (destination / f"{name}.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
            row = {k: record[k] for k in ("name", "mode", "variant", "wall_s", "simulation_ended", "final", "error")}
            index.append(row | {"outcomes": sorted(marks), "requests": len(timeline), "actions": len(actions)})
            print(name, sorted(marks), row["final"], flush=True)
        finally:
            if status.get("state") in {"running", "ended", "paused", "error"}:
                post("stop")
                for _ in range(80):
                    if get("status").json()["state"] == "idle":
                        break
                    time.sleep(.2)
    result = {"protocol_sha256": hashlib.sha256(protocol).hexdigest(), "attempts": index}
    (destination / "summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8494)
    parser.add_argument("--output", type=Path, default=Path("runs/product_demo/attempts"))
    args = parser.parse_args()
    main(args.port, args.output)
