"""Terminate and restart a CUDA API owned by this diagnostic while the world remains active."""

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import requests

from project3_ml.team_handoff import sha


def until(callback, seconds=55):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        try:
            value = callback()
            if value:
                return value
        except (requests.RequestException, KeyError):
            pass
        time.sleep(.08)
    raise TimeoutError(f"No response for {callback.__name__}")


def run(api_port, bridge_port, output):
    output.mkdir(parents=True, exist_ok=False)
    env = {key: val for key, val in os.environ.items() if not key.startswith("TRAFFIC_")}
    env |= {"TRAFFIC_PERCEPTION_PROFILE": "m2f", "TRAFFIC_M2_DEVICE": "cuda",
            "OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2"}
    http = requests.Session()
    http.trust_env = False
    api = f"http://127.0.0.1:{api_port}"
    bridge = f"http://127.0.0.1:{bridge_port}/sim-live"

    def get(url):
        response = http.get(url, timeout=1)
        response.raise_for_status()
        return response

    def launch(name):
        with (output / f"{name}.log").open("x") as log:
            proc = subprocess.Popen([sys.executable, "-m", "uvicorn", "project1_api.app:app", "--host",
                                     "127.0.0.1", "--port", str(api_port), "--workers", "1"],
                                    env=env, stdout=log, stderr=subprocess.STDOUT)
        return proc

    def stop(proc):
        # Close the owned Python venv process tree before allocating a second CUDA model.
        if proc.poll() is None:
            subprocess.run(["taskkill.exe", "/PID", str(proc.pid), "/T", "/F"], check=True, capture_output=True)
        proc.wait(10)

    def status():
        return get(bridge + "/status").json()

    def ready():
        model = get(api + "/models").json()
        full = model["full_frame"]
        return model if (full["status"], full["profile"], full["device"]) == ("ready", "m2f", "cuda") else None

    def current(instance):
        info = status()
        latest = info["latest"]
        if latest and latest["instance_id"] == instance:
            return latest["packet_id"], info
        return None

    def command(action, **kwargs):
        response = http.post(bridge + "/command", json={"action": action, **kwargs}, timeout=2)
        response.raise_for_status()

    # The orchestration starts the bridge independently before running this probe.
    assert status()["state"] == "idle"
    try:
        get(api + "/models")
    except requests.ConnectionError:
        pass
    else:
        raise RuntimeError("API port is already occupied")
    proc = launch("first-api")
    try:
        old = until(ready)["instance_id"]
        command("start", scene="S03")
        first, info = until(lambda: current(old))
        old_result = get(bridge + "/result/" + first).content
        old_jpeg = get(bridge + "/frame/" + first).content
        old_episode = json.loads(old_result)["request"]["episode_id"]
        until(lambda: status()["inflight"], seconds=12)
        old_pid = proc.pid
        stop(proc)
        until(lambda: status()["api"]["status"] in {"unavailable", "recovering"})
        proc = launch("second-api")
        new = until(ready)["instance_id"]
        assert new != old
        subsequent, updated = until(lambda: current(new))
        assert updated["episode"] == info["episode"]
        after = get(bridge + "/result/" + subsequent).json()
        assert after["model"]["device"] == "cuda" and after["request"]["episode_id"] != old_episode
        assert get(bridge + "/result/" + first).content == old_result
        assert get(bridge + "/frame/" + first).content == old_jpeg
        timelines = get(bridge + "/diagnostics").json()["timeline"]
        events = [evt for evt in timelines if evt["frame"]["world_episode"] == info["episode"]]
        fresh = next(evt for evt in events if evt["metadata"]["episode_id"] == after["request"]["episode_id"])
        assert fresh["metadata"]["frame_id"] == 0 and fresh["metadata"]["reset"] and fresh["metadata"]["strict_session"]
        packets = [evt["frame"]["packet_id"] for evt in events]
        assert len(set(packets)) == len(packets)
        failed = [evt for evt in events if evt["outcome"] == "failed"]
        assert failed
        report = {"status": "PASS", "device": "cuda", "old_instance": old, "new_instance": new,
                  "old_owned_launcher_pid": old_pid, "new_owned_launcher_pid": proc.pid,
                  "world_episode": info["episode"], "old_tracking_episode": old_episode,
                  "fresh_tracking_frame0": fresh, "first_new_result": after,
                  "old_packet": first, "old_jpeg_sha256": sha(old_jpeg), "old_response_sha256": sha(old_result),
                  "cached_bytes_equal": True, "failed": failed, "no_duplicate_submissions": True}
        (output / "restart.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    finally:
        if status()["state"] in {"running", "paused", "ended", "error"}:
            command("stop")
            until(lambda: status()["state"] == "idle")
        stop(proc)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("api_port", type=int)
    parser.add_argument("bridge_port", type=int)
    args = parser.parse_args()
    run(args.api_port, args.bridge_port, Path("runs/m4handoff/restart"))
