"""Matched Windows Uvicorn measurement against the two approved profiles."""
import argparse
from contextlib import contextmanager
import io
import json
import os
from pathlib import Path
import platform
import socket
import statistics
import subprocess
import sys
import time

import httpx
from PIL import Image
import psutil

from project1_api.final_model import ROOT
from project1_api.restore_m2h import sha

RESULTS = ROOT / "results/m3i"
RUNS = ROOT / "runs/m3i"
SAMPLES = RUNS / "samples/m2f_api_smoke"


def save(name, value):
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / f"{name}.json").write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n",
                                         encoding="utf-8", newline="\n")


def serve(port):
    import torch
    import torchvision
    import uvicorn
    from project1_api.app import app

    @app.get("/__m3i/resources")
    def resources():
        memory = psutil.Process().memory_info()
        return {"torch": torch.__version__, "torchvision": torchvision.__version__, "cuda": torch.version.cuda,
                "rss_bytes": memory.rss, "peak_rss_bytes": getattr(memory, "peak_wset", memory.rss),
                "allocator_peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                "allocator_peak_reserved_bytes": torch.cuda.max_memory_reserved()}

    uvicorn.run(app, host="127.0.0.1", port=port, access_log=False)


@contextmanager
def server(profile, device="cuda", variant="benchmark", extra=None, cwd=ROOT):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    env = os.environ | {"TRAFFIC_PERCEPTION_PROFILE": profile, "TRAFFIC_M2_DEVICE": device,
                        "TRAFFIC_SIGN_CHECKPOINT": "checkpoints/m1/sign.pt", "OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2"}
    env.pop("TRAFFIC_M2H_FREEZE", None)
    env.pop("TRAFFIC_M2F_FREEZE", None)
    env.update(extra or {})
    env["PYTHONPATH"] = str(ROOT)
    RUNS.mkdir(parents=True, exist_ok=True)
    with (RUNS / f"{profile}_{device}_{variant}.log").open("w", encoding="utf-8") as log:
        started = time.perf_counter()
        proc = subprocess.Popen([sys.executable, "-m", "project1_api.m3i_benchmark", "--serve", str(port)],
                                cwd=cwd, env=env, stdout=log, stderr=subprocess.STDOUT)
        try:
            with httpx.Client(base_url=f"http://127.0.0.1:{port}", timeout=120, trust_env=False) as client:
                for _ in range(470):
                    if proc.poll() is not None:
                        raise RuntimeError(f"Server stopped: {profile} / {device} / {variant}")
                    try:
                        registry = client.get("/models", timeout=.8).raise_for_status().json()
                        break
                    except httpx.TransportError:
                        time.sleep(.15)
                else:
                    raise TimeoutError(f"Server did not start: {profile} / {device}")
                yield client, registry, (time.perf_counter() - started) * 1000
        finally:
            proc.terminate()
            proc.wait(timeout=20)


def gpu_sample():
    line = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,driver_version,memory.total,memory.used,temperature.gpu",
         "--format=csv,noheader,nounits"], text=True).strip().splitlines()[0]
    name, driver, total, used, temp = (value.strip() for value in line.split(","))
    return {"gpu": name, "driver": driver, "total_mib": int(total), "used_mib": int(used), "temp_c": int(temp)}


def image_request(client, name, body, instance):
    start = time.perf_counter()
    response = client.post("/analyze/image", files={"file": (name, body)}, headers={"X-Traffic-Instance": instance})
    elapsed = (time.perf_counter() - start) * 1000
    assert response.headers["X-Traffic-Instance"] == instance
    return elapsed, response


def percentile(values, fraction):
    ordered = sorted(values)
    index = (len(values) - 1) * fraction
    lower = int(index)
    return ordered[lower] + (ordered[min(lower + 1, len(values) - 1)] - ordered[lower]) * (index - lower)


def profile_run(profile, inputs, count):
    samples, codes, stages, failures = [], {}, {}, []
    gpu = {"before_start": gpu_sample()}
    with server(profile) as (client, registry, startup):
        model = registry["full_frame"]
        assert model["status"] == "ready" and model["profile"] == profile and model["device"] == "cuda"
        basic = client.get("/__m3i/resources").raise_for_status().json()
        instance = registry["instance_id"]
        cold, response = image_request(client, *inputs[0], instance)
        response.raise_for_status()
        for i in range(12):
            _, response = image_request(client, *inputs[i % len(inputs)], instance)
            response.raise_for_status()
        timing_start = time.perf_counter()
        for i in range(count):
            name, body = inputs[i % len(inputs)]
            elapsed, response = image_request(client, name, body, instance)
            codes[str(response.status_code)] = codes.get(str(response.status_code), 0) + 1
            if response.is_success:
                result = response.json()
                assert result["model_versions"] == model["model_versions"]
                samples.append(elapsed)
                for key, value in result.get("runtime", {}).get("component_latency_ms", {}).items():
                    stages.setdefault(key, []).append(value)
            else:
                failures.append({"input": name, "status": response.status_code, "detail": response.text[:240]})
            if (i + 1) % 25 == 0:
                print(profile, i + 1, "/", count, flush=True)
        measured_wall = time.perf_counter() - timing_start
        gpu["after_timed_requests"] = gpu_sample()
        resources = client.get("/__m3i/resources").raise_for_status().json()
        with Image.open(io.BytesIO(inputs[-1][1])) as source:
            large = source.convert("RGB").resize((2400, 1600), Image.Resampling.BICUBIC)
        image = io.BytesIO()
        large.save(image, format="JPEG", quality=86)
        assert len(image.getvalue()) < 5 * 1024**2
        large_ms, response = image_request(client, "derived-3.84MP.jpg", image.getvalue(), instance)
        try:
            large_result = response.json()
        except ValueError:
            large_result = {"detail": response.text[:240]}
        large_success = response.is_success and large_result.get("width") == 2400 and large_result.get("height") == 1600
        gpu["after_large_request"] = gpu_sample()
        large_resources = client.get("/__m3i/resources").raise_for_status().json()
    return {"profile": profile, "status": "PASS" if len(samples) == count and large_success else "FAIL",
            "device": model["device"], "precision": model["precision"], "readiness_ms": startup, "cold_http_ms": cold,
            "warmup": 12, "attempted": count, "http_codes": codes, "failures": failures,
            "http_p50_ms": percentile(samples, .50), "http_p95_ms": percentile(samples, .95),
            "http_mean_ms": statistics.mean(samples), "throughput_per_s": len(samples) / measured_wall,
            "component_median_ms": {key: statistics.median(value) for key, value in stages.items()},
            "loaded_process": basic, "after_timed_requests": resources, "gpu_snapshots": gpu,
            "large_image": {"status": response.status_code, "test": "PASS" if large_success else "FAIL",
                            "width": 2400, "height": 1600, "input_bytes": len(image.getvalue()),
                            "sha256": sha(image.getvalue()), "http_ms": large_ms,
                            "detail": None if large_success else large_result, "after_request": large_resources}}


def benchmark(count):
    inputs = [(path.name, path.read_bytes()) for path in sorted(SAMPLES.glob("*_dev_*"))]
    if len(inputs) != 6:
        raise ValueError("Expected six approved development inputs")
    results = {}
    for profile in ("m2h", "m2f"):
        results[profile] = profile_run(profile, inputs, count)
        save("runtime", {"status": "PASS" if len(results) == 2 and all(r["status"] == "PASS" for r in results.values()) else "PARTIAL",
                         "runs": results, "transport": "Uvicorn HTTP TCP loopback; one worker and one model process at a time",
                         "platform": platform.platform(), "python": platform.python_version(),
                         "logical_cpus": psutil.cpu_count(), "ram_bytes": psutil.virtual_memory().total,
                         "inputs": [{"file": name, "bytes": len(body), "sha256": sha(body)} for name, body in inputs],
                         "order": "sorted paths cycled in both profiles; 4MP test after timed requests",
                         "notes": "Device-wide memory collected as snapshots; allocator peaks and process RSS reported independently."})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--serve", type=int)
    parser.add_argument("--count", type=int, default=100)
    args = parser.parse_args()
    if args.serve is not None:
        serve(args.serve)
    else:
        benchmark(args.count)
