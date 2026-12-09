"""Windows Project 1 acceptance and matched TCP measurements with real checkpoints."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import platform
import socket
import subprocess
import sys
import time
from uuid import uuid4

import httpx
import numpy as np
import psutil

from project1_api.demo import ROOT, SAMPLES

RESULTS = ROOT / "results/m3"
RUNS = ROOT / "runs/m3"


def report(name, data):
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / f"{name}.json").write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n",
                                         encoding="utf-8", newline="\n")


def serve(port):
    import torch
    import uvicorn
    from project1_api.app import app

    @app.get("/__benchmark/resources")
    def resources():
        process = psutil.Process()
        memory = process.memory_info()
        cpu = process.cpu_times()
        return {"rss_bytes": memory.rss, "peak_rss_bytes": getattr(memory, "peak_wset", memory.rss),
                "process_cpu_seconds": cpu.user + cpu.system,
                "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                "peak_reserved_bytes": torch.cuda.max_memory_reserved()}

    uvicorn.run(app, host="127.0.0.1", port=port, access_log=False)


@contextmanager
def local_server(device, run_id, freeze=None):
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
    env = os.environ | {"OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2",
                       "TRAFFIC_PERCEPTION_PROFILE": "m2h", "TRAFFIC_M2_DEVICE": device,
                       "TRAFFIC_M2H_FREEZE": str(freeze or "results/m2h/freeze.json"),
                       "TRAFFIC_SIGN_CHECKPOINT": "checkpoints/m1/sign.pt"}
    RUNS.mkdir(parents=True, exist_ok=True)
    with (RUNS / f"uvicorn_{run_id}.log").open("w", encoding="utf-8") as log:
        start = time.perf_counter()
        process = subprocess.Popen([sys.executable, "-m", "project1_api.m3_verify", "--serve", str(port)],
                                   cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
        try:
            with httpx.Client(base_url=f"http://127.0.0.1:{port}", timeout=90, trust_env=False) as client:
                for _ in range(320):
                    if process.poll() is not None:
                        raise RuntimeError(f"Uvicorn stopped: {run_id}")
                    try:
                        model = client.get("/models").raise_for_status().json()
                        break
                    except httpx.TransportError:
                        time.sleep(.15)
                else:
                    raise RuntimeError("API startup timeout")
                yield client, model, (time.perf_counter() - start) * 1000
        finally:
            try:
                children = psutil.Process(process.pid).children(recursive=True)
            except psutil.NoSuchProcess:
                children = []
            process.terminate()
            for child in reversed(children):
                try:
                    child.terminate()
                except psutil.NoSuchProcess:
                    pass
            process.wait(timeout=15)
            psutil.wait_procs(children, timeout=10)


def files(path):
    return {"file": (path.name, path.read_bytes())}


def check_scene(payload):
    assert payload["status"] == "ok"
    for row in payload["detections"]:
        x1, y1, x2, y2 = row["bbox_xyxy_px"]
        assert 0 <= x1 < x2 <= payload["width"]
        assert 0 <= y1 < y2 <= payload["height"]
    return payload


def elapsed(client, body):
    start = time.perf_counter()
    result = check_scene(client.post("/analyze/image", files=body).raise_for_status().json())
    return (time.perf_counter() - start) * 1000, result


def api_acceptance(client, registry, paths):
    assert client.get("/health").json()["status"] == "ok"
    assert client.get("/docs").status_code == 200
    assert "/analyze/frame" in client.get("/openapi.json").json()["paths"]
    demos = {}
    for kind, sample in (("sign", "sign-crop"), ("light", "light-crop"), ("sign", "drawn-sign")):
        path = ROOT / SAMPLES[sample][0]
        response = client.post(f"/predict/{kind}", files=files(path))
        row = {"request_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
               "request_source": SAMPLES[sample][3], "response": response.raise_for_status().json()}
        assert row["response"]["sha256"] == registry[kind]["sha256"]
        demos[kind if sample != "drawn-sign" else "original_drawing"] = row
    body = files(paths[0])
    episode = uuid4().hex
    def frame(i, reset=False, extra=None):
        metadata = {"episode_id": episode, "source": "m3-smoke", "frame_id": i, "reset": reset,
                    "source_timestamp_s": i / 4, "clock_domain": "media"}
        return client.post("/analyze/frame", files=body, data={"metadata": json.dumps(metadata | (extra or {}))})
    first = check_scene(frame(0, True).raise_for_status().json())
    second = check_scene(frame(1).raise_for_status().json())
    assert first["frame"]["episode_id"] == second["frame"]["episode_id"] == episode
    assert first["timing"]["source_timestamp_s"] == 0 and second["timing"]["source_timestamp_s"] == .25
    assert {row["track_id"] for row in first["detections"]} & {row["track_id"] for row in second["detections"]}
    assert frame(1).status_code == 409 and frame(0, True).status_code == 200
    assert frame(2, extra={"gt":[]}).status_code == 422
    assert client.post("/analyze/image", files={"file": ("bad.png", b"broken")}).status_code == 422
    assert client.post("/analyze/image").status_code == 422
    assert client.post("/analyze/image", files={"file": ("empty.png", b"")}).status_code == 422
    assert client.post("/analyze/image", files={"file": ("large.png", b"0" * (5 * 1024**2 + 1))}).status_code == 413
    from io import BytesIO
    from PIL import Image
    rotated = BytesIO()
    with Image.open(paths[0]) as image:
        image = image.convert("RGB")
        exif = image.getexif()
        exif[274] = 6
        image.save(rotated, format="JPEG", exif=exif)
        expect = image.height, image.width
    rotated_response = check_scene(client.post("/analyze/image", files={"file": ("oriented.jpg", rotated.getvalue())})
                                   .raise_for_status().json())
    assert (rotated_response["width"], rotated_response["height"]) == expect
    with ThreadPoolExecutor(max_workers=8) as pool:
        codes = list(pool.map(lambda _: client.post("/analyze/image", files=body).status_code, range(8)))
    assert set(codes) == {200, 503}
    demos["image"] = {"request_sha256": hashlib.sha256(paths[0].read_bytes()).hexdigest(),
                      "request_source": SAMPLES["street"][3], "response": elapsed(client, body)[1]}
    demos["frame"] = {"request_sha256": demos["image"]["request_sha256"], "response": second}
    report("api_samples", {"profile": registry["full_frame"]["profile"], "device": registry["full_frame"]["device"],
                           "model_registry": registry["full_frame"]["models"], "samples": demos})
    return {"health_swagger_openapi": "PASS", "roi_and_full_frame": "PASS",
            "tracking_clock_and_reset": "PASS", "bad_upload": 422, "missing_file": 422, "empty_file": 422,
            "oversize": 413,
            "unexpected_metadata": 422, "duplicate_frame": 409, "exif_rotated_wh": expect,
            "queue_http_codes": codes}


def main():
    import torch
    import torchvision
    from PIL import __version__ as pillow
    paths = sorted((RUNS / "samples/m2h_api_smoke").glob("*_dev_*"))
    assert len(paths) == 6
    obj = json.loads((ROOT / "results/m2h/freeze.json").read_text(encoding="utf-8"))
    device = torch.cuda.get_device_properties(0)
    nms = torchvision.ops.nms(torch.tensor([[0., 0., 2., 2.]], device="cuda"),
                             torch.tensor([.9], device="cuda"), .5)
    assert nms.tolist() == [0]
    del nms
    gpu_env = {"gpu": device.name, "total_bytes": device.total_memory,
               "capability": list(torch.cuda.get_device_capability()), "torch": torch.__version__,
               "torchvision": torchvision.__version__, "cuda_runtime": torch.version.cuda, "pillow": pillow,
               "platform": platform.platform(), "python": platform.python_version(), "cuda_nms": "PASS",
               "processor": platform.processor(), "logical_cpus": psutil.cpu_count(),
               "ram_bytes": psutil.virtual_memory().total, "free_disk_bytes": psutil.disk_usage(str(ROOT)).free}
    bodies = [files(path) for path in paths]
    begin = time.perf_counter()
    with local_server("cuda", "cuda") as (client, registry, startup_ms):
        active = registry["full_frame"]
        assert active["status"] == "ready" and active["models"] == obj["models"] and active["scratch_primary"]
        cold_ms, _ = elapsed(client, bodies[0])
        for i in range(12):
            elapsed(client, bodies[i % len(bodies)])
        before = client.get("/__benchmark/resources").raise_for_status().json()
        timed_start = time.perf_counter()
        timings, engine, sizes = [], [], {}
        for i in range(100):
            index = i % len(bodies)
            timing, value = elapsed(client, bodies[index])
            timings.append(timing)
            engine.append(value["latency_ms"])
            sizes[paths[index].name] = [value["width"], value["height"]]
            if i % 20 == 19:
                print(f"{i+1}/100 CUDA requests", flush=True)
        limits = client.get("/__benchmark/resources").raise_for_status().json()
        cpu_seconds = limits.pop("process_cpu_seconds") - before["process_cpu_seconds"]
        snapshots = subprocess.check_output(["nvidia-smi", "--query-gpu=memory.used,memory.total,temperature.gpu,driver_version",
                                             "--format=csv,noheader,nounits"], text=True).strip().split(", ")
        report("runtime", {"status": "PASS", "profile": active["profile"], "device": active["device"],
                           "precision": active["precision"], "hardware": gpu_env,
                           "startup_to_models_ms": startup_ms, "cold_http_ms": cold_ms, "warmup": 12,
                           "requests": len(timings), "http_p50_ms": float(np.quantile(timings,.50)),
                           "http_p95_ms": float(np.quantile(timings,.95)), "http_mean_ms": float(np.mean(timings)),
                           "throughput_per_s": 1000/float(np.mean(timings)), "engine_p50_ms": float(np.median(engine)),
                           "elapsed_s": time.perf_counter()-begin, "source_sizes_wh": sizes,
                           "server_cpu_core_equivalents": cpu_seconds / (time.perf_counter() - timed_start),
                           "memory": limits, "device_snapshot_mib": int(snapshots[0]),
                           "driver": snapshots[3], "temperature_c": int(snapshots[2])})
        checks = api_acceptance(client, registry, [ROOT / SAMPLES["street"][0]])
    with local_server("cpu", "cpu") as (client, registry, _):
        assert registry["full_frame"]["status"] == "ready" and registry["full_frame"]["device"] == "cpu"
        ms, response = elapsed(client, files(ROOT / SAMPLES["street"][0]))
        checks["cpu_tcp_smoke"] = {"http_ms": ms, "detections": len(response["detections"])}
    for key in ("missing", "invalid_hash"):
        config = RUNS / f"{key}_bundle.json"
        if key == "invalid_hash":
            obj["models"]["general"]["sha256"] = "0" * 64
            config.write_text(json.dumps(obj), encoding="utf-8")
        with local_server("cpu", key, config) as (client, registry, _):
            assert registry["full_frame"]["status"] == ("missing" if key == "missing" else "unavailable")
            assert client.post("/analyze/image", files=bodies[0]).status_code == 503
            checks[key] = 503
    report("api_acceptance", {"status": "PASS", "transport": "Uvicorn 127.0.0.1 TCP", "checks": checks})
    print(checks, flush=True)


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--serve":
        serve(int(sys.argv[2]))
    else:
        main()
