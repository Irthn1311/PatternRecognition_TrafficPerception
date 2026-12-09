"""Acceptance probes against running local M4 services and a declared renderer fault."""

import json
import time
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4

import psutil
import requests

from .m4_evaluate import write
from .m4_live import Owner
from .m4_transport import Exchange, Perception, sha
from .m4_verify import Bridge


def probe(api_port=8043, bridge_port=8093, negative_port=8098):
    receipts = Path("results/m4")
    client = Perception(api_port)
    model = client.registry()
    base = f"http://127.0.0.1:{api_port}"
    historical = json.loads(Path("results/m3i/api_samples.json").read_bytes())["requests"]
    old_samples = {}
    for key in ("sign", "light", "coco_dev_0"):
        item = historical[key]
        source = Path(item["input"])
        if not source.is_file():
            source = Path("runs/m3i") / source
        data = source.read_bytes()
        assert sha(data) == item["sha256"]
        body, instance = client.request(item["endpoint"], files={"file": (source.name, data)})
        assert instance == model["instance_id"]
        old_samples[key] = {"endpoint": item["endpoint"], "sha256": sha(data),
                            "input": source.as_posix(), "response": body}
    frame = json.loads(Path("runs/m4/concurrency/first-frame.json").read_bytes())
    raw = Path("runs/m4/concurrency/match-4.jpg").read_bytes()
    assert sha(raw) == frame["sha256"]
    assert model["instance_id"] == frame["model"]["instance_id"]
    checks = {}
    files = {"file": ("camera.jpg", raw, "image/jpeg")}
    old_instance = client.http.post(base + "/analyze/frame", files=files,
                                    data={"metadata": json.dumps(frame["request"])},
                                    headers={"X-Traffic-Instance": "deliberately-old"}, timeout=3)
    assert old_instance.status_code == 409 and old_instance.headers["X-Traffic-Error"] == "instance_changed"
    checks["old_instance_header"] = {"status": 409, "test": "deliberately supplied stale header against real Uvicorn"}
    invalid_time = dict(frame["request"], source_timestamp_s=time.monotonic() + 5)
    future = client.http.post(base + "/analyze/frame", files=files, data={"metadata": json.dumps(invalid_time)}, timeout=3)
    assert future.status_code == 422
    checks["future_capture_time"] = {"status": 422}
    with_gt = client.http.post(base + "/analyze/frame", files=files, timeout=3, data={
        "metadata": json.dumps(dict(frame["request"], episode_id="m4-validation-" + uuid4().hex)),
        "ground_truth": "must be rejected",
    })
    assert with_gt.status_code == 422
    checks["disallowed_ground_truth_field"] = {"status": 422}

    bridge = Bridge(bridge_port)
    for body, wanted in (({"action": "start", "scene": ".."}, 422), ({"action": "resume"}, 409)):
        fault = bridge.session.post(bridge.url + "command", json=body, timeout=3)
        assert fault.status_code == wanted
    expired = next(Path("runs/m4/soak").glob("S01-live-*.json"))
    packet = json.loads(expired.read_bytes())["frame"]["packet_id"]
    old = bridge.session.get(bridge.url + "frame/" + packet, timeout=3)
    assert old.status_code == 410
    checks["bridge_request_validation"] = {"invalid_scene": 422, "resume_while_idle": 409, "evicted_packet": 410}

    negative = Bridge(negative_port)
    status = negative.get("status").json()
    assert status["api"]["status"] == "unavailable"
    negative.command("start", scene="S01")
    try:
        deadline = time.monotonic() + 8
        while time.monotonic() < deadline:
            status = negative.get("status").json()
            if status["counts"].get("captured", 0) >= 3:
                break
            time.sleep(.2)
        assert status["counts"]["captured"] >= 3 and not status["counts"].get("submitted")
        checks["unavailable_m2f_cuda"] = {"camera_frames": status["counts"]["captured"], "api": status["api"],
                                          "variant": "real partial CPU API", "submissions": 0}
    finally:
        negative.command("stop")

    exchange = Exchange()
    owner = Owner(exchange, step_hz=6, capture_hz=5, enabled=True)
    exchange.commands.append((1, "start", "S01"))
    with patch("project2_ui.simulator.m4_live.TrafficWorld", side_effect=RuntimeError("declared renderer fault")):
        owner.iterate()
    assert exchange.state == "error" and owner.world is None and not exchange.applying
    exchange.commands.append((2, "stop", None))
    owner.iterate()
    assert exchange.state == "idle" and not exchange.closed
    checks["renderer_failure"] = {"injected": True, "error_ack": True, "returned_idle": True}

    memory = {}
    for link in psutil.net_connections(kind="tcp"):
        if link.status == psutil.CONN_LISTEN and link.laddr.port in {api_port, bridge_port} and link.pid:
            info = psutil.Process(link.pid).memory_info()
            memory[link.laddr.port] = {"pid": link.pid, "rss": info.rss,
                                      "windows_process_lifetime_peak_wset": getattr(info, "peak_wset", None)}
    write(receipts / "resilience.json", {"status": "PASS", "checks": checks, "observed_process_memory": memory})
    write(receipts / "api_samples.json", {"status": "PASS", "model": model, "regressions": old_samples,
                                         "live_frame": frame})


if __name__ == "__main__":
    try:
        probe()
    except requests.RequestException as exc:
        raise SystemExit(str(exc)) from exc
