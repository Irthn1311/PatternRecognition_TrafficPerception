"""Local TCP verification for profile identity, golden inference and tracking."""
import argparse
from contextlib import asynccontextmanager
from hashlib import sha256
import json
import math
from pathlib import Path
import statistics
import subprocess
import time
from uuid import uuid4

import httpx
import psutil

from project1_api.app import create_app
from project1_api.demo import ROOT


def short_session_app():
    """Test-only Uvicorn factory using the real pipeline with a ten-second TTL."""
    app = create_app()
    actual_lifespan = app.router.lifespan_context

    @asynccontextmanager
    async def lifespan(application):
        async with actual_lifespan(application):
            application.state.sessions.ttl = 10
            yield

    app.router.lifespan_context = lifespan
    return app


def compare(old, new, key=""):
    if isinstance(old, dict):
        assert old.keys() == new.keys(), key
        for name in old:
            if name not in {"latency_ms", "component_latency_ms", "captured_monotonic_s", "episode_id"}:
                compare(old[name], new[name], f"{key}.{name}")
    elif isinstance(old, list):
        assert len(old) == len(new), key
        for i, (left, right) in enumerate(zip(old, new)):
            compare(left, right, f"{key}.{i}")
    elif isinstance(old, float):
        assert math.isclose(old, new, rel_tol=1e-5, abs_tol=1e-6), (key, old, new)
    else:
        assert old == new, (key, old, new)


def inspect(port, partial_ports):
    baseline = json.loads(Path("runs/m3r/baseline_api.json").read_bytes())
    model_freeze = Path("results/m2h/freeze.json").read_bytes().replace(b"\r\n", b"\n")
    freeze_sha = sha256(model_freeze).hexdigest()
    assert freeze_sha == "b0b890f28fc20e33ab9a94231d4725fbac61f56c3cf2782ab76d42d176a897cb"
    weights = json.loads(model_freeze)["models"]
    for row in weights.values():
        assert sha256(Path(row["path"]).read_bytes()).hexdigest() == row["sha256"]
    cases = {}
    with httpx.Client(base_url=f"http://127.0.0.1:{port}", timeout=60, trust_env=False) as client:
        registry_response = client.get("/models").raise_for_status()
        registry = registry_response.json()
        instance = registry["instance_id"]
        headers = {"X-Traffic-Instance": instance}
        assert registry_response.headers["X-Traffic-Instance"] == instance
        assert registry["full_frame"]["device"] == baseline["registry"]["full_frame"]["device"] == "cuda"
        assert registry["full_frame"]["models"] == weights
        assert client.get("/demo/profile-receipt").raise_for_status().json()["models"] == {
            key: row["sha256"] for key, row in weights.items()
        }
        for repetition in range(2):
            for name, old in baseline["cases"].items():
                path = Path(old["path"])
                data = path.read_bytes()
                assert sha256(data).hexdigest() == old["sha256"]
                start = time.perf_counter()
                response = client.post("/" + old["route"], files={"file": (path.name, data)}, headers=headers)
                elapsed = (time.perf_counter() - start) * 1000
                assert response.headers["X-Traffic-Instance"] == instance
                result = response.raise_for_status().json()
                compare(old["response"], result, name)
                if repetition:
                    cases[name] = {"input_sha256": old["sha256"], "route": old["route"], "status": "PASS",
                                   "baseline_ms": old["http_ms"], "m3r_ms": elapsed}
                    if name == "sign":
                        sample = {"input": path.as_posix(), "request_sha256": old["sha256"], "response": result,
                                  "device": "cuda", "profile": registry["full_frame"]["profile"]}
        image = Path(baseline["cases"]["coco_dev_0"]["path"])
        files = {"file": (image.name, image.read_bytes())}
        assert client.post("/analyze/image", files=files, headers={"X-Traffic-Instance": "old"}).status_code == 409
        metadata = {"source": "tcp-test", "frame_id": 1, "episode_id": uuid4().hex,
                    "reset": False, "strict_session": True, "source_timestamp_s": .25, "clock_domain": "media"}
        send = lambda row: client.post("/analyze/frame", files=files, data={"metadata": json.dumps(row)}, headers=headers)
        assert send(metadata).status_code == 409
        assert send(metadata | {"strict_session": False}).status_code == 200
        strict = metadata | {"episode_id": uuid4().hex}
        first = send(strict | {"frame_id": 0, "reset": True, "source_timestamp_s": 0.0}).raise_for_status().json()
        second = send(strict).raise_for_status().json()
        assert set(row["track_id"] for row in first["detections"]) & set(row["track_id"] for row in second["detections"])
        assert send(strict).status_code == 409
        assert send(strict | {"frame_id": 0, "reset": True, "source_timestamp_s": 0.0}).status_code == 409

    partial = {}
    light = Path("runs/m3/demo/light-crop.png")
    for label, target in partial_ports.items():
        with httpx.Client(base_url=f"http://127.0.0.1:{target}", timeout=35, trust_env=False) as client:
            state = client.get("/models").raise_for_status().json()
            assert state["sign"]["status"] == label and state["sign"]["sha256"] is None
            assert state["full_frame"]["status"] == "unavailable" and state["light"]["status"] == "ready"
            files = {"file": (light.name, light.read_bytes())}
            assert client.post("/predict/sign", files=files).status_code == 503
            roi = client.post("/predict/light", files=files).raise_for_status().json()
            assert roi["sha256"] == weights["light"]["sha256"]
            partial[label] = {"sign_status": 503, "light_status": 200, "full_frame": state["full_frame"]["status"]}

    images = [row for row in cases.values() if row["route"] == "analyze/image"]
    output = Path("results/m3r")
    receipt = {"status": "PASS", "device": "cuda", "profile": "m2h", "weights": weights, "freeze_sha256": freeze_sha,
               "cases": cases, "warmup_per_case": 1, "matching_tolerance": {"relative": 1e-5, "absolute": 1e-6},
               "image_http_median_ms": {key: statistics.median(row[key] for row in images)
                                        for key in ("baseline_ms", "m3r_ms")},
               "strict_tracking": "PASS", "legacy_missing_tracker": "PASS",
               "instance_header": "PASS", "partial_sign": partial}
    for name, value in [("api_acceptance", receipt), ("api_sample", sample)]:
        (output / f"{name}.json").write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n",
                                           encoding="utf-8", newline="\n")
    print(receipt["image_http_median_ms"], partial)


def fresh_smoke(python, port):
    python = python.resolve(strict=True)
    check = subprocess.run(["uv", "pip", "check", "--python", str(python)], capture_output=True, text=True, check=True)
    runtime = json.loads(subprocess.check_output([
        str(python), "-c",
        "import sys,json,torch,torchvision; "
        'print(json.dumps({"python":sys.version.split()[0],"torch":torch.__version__,'
        '"torchvision":torchvision.__version__,"cuda_visible":torch.cuda.is_available()}))'
    ], text=True))
    sample_path = ROOT / "project1_api/samples/stop.png"
    files = {"file": ("stop.png", sample_path.read_bytes())}
    instances, outcomes = [], {}
    for attempt in range(2):
        log = ROOT / f"runs/m3r/fresh_server_{attempt}.log"
        with log.open("w", encoding="utf-8") as stream:
            process = subprocess.Popen(["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File",
                                        str(ROOT / "project1_api/start_m3.ps1"), "-Profile", "m2h", "-Device", "cpu",
                                        "-Port", str(port), "-Python", str(python)],
                                       cwd=ROOT / "runs/m3r", stdout=stream, stderr=subprocess.STDOUT)
            try:
                with httpx.Client(base_url=f"http://127.0.0.1:{port}", timeout=60, trust_env=False) as client:
                    for _ in range(180):
                        if process.poll() is not None:
                            raise RuntimeError("Clean environment startup failed; see local Uvicorn log.")
                        try:
                            registry = client.get("/models", timeout=1).raise_for_status().json()
                            break
                        except httpx.TransportError:
                            time.sleep(.2)
                    else:
                        raise TimeoutError("Clean environment did not become ready")
                    instances.append(registry["instance_id"])
                    assert registry["full_frame"]["status"] == "ready" and registry["full_frame"]["device"] == "cpu"
                    if attempt == 0:
                        assert client.post("/predict/sign?top_k=5", files=files).raise_for_status().json()["predictions"]
                        start = time.perf_counter()
                        result = client.post("/analyze/image", files=files).raise_for_status().json()
                        outcomes["cpu_scene_http_ms"] = (time.perf_counter() - start) * 1000
                        outcomes["cpu_scene_detections"] = len(result["detections"])
                    else:
                        outcome = client.post("/predict/sign", files=files, headers={"X-Traffic-Instance": instances[0]})
                        assert instances[0] != instances[1] and outcome.status_code == 409
                        assert outcome.headers["X-Traffic-Error"] == "instance_changed"
                        outcomes["restart_old_expected_instance"] = outcome.status_code
            finally:
                try:
                    children = psutil.Process(process.pid).children(recursive=True)
                except psutil.NoSuchProcess:
                    children = []
                for child in reversed(children):
                    if child.is_running():
                        child.terminate()
                process.terminate()
                process.wait(timeout=15)
                psutil.wait_procs(children, timeout=15)
    receipt = {"status": "PASS", "kind": "isolated Windows runtime environment", "packages": 28,
               "uv_pip_check_exit": check.returncode, "started_from_repo_subdirectory": True,
               **runtime, **outcomes}
    (ROOT / "results/m3r/fresh_install.json").write_text(json.dumps(receipt, indent=2) + "\n",
                                                      encoding="utf-8", newline="\n")
    print(receipt)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--missing-sign-port", type=int)
    parser.add_argument("--invalid-sign-port", type=int)
    parser.add_argument("--fresh-python", type=Path)
    args = parser.parse_args()
    if args.fresh_python:
        fresh_smoke(args.fresh_python, args.port)
    else:
        if not (args.missing_sign_port and args.invalid_sign_port):
            parser.error("Parity inspection requires both isolated readiness ports.")
        inspect(args.port, {"missing": args.missing_sign_port, "invalid": args.invalid_sign_port})
