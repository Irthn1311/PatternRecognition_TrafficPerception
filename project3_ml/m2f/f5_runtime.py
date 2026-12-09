"""F5 Real Uvicorn TCP Loopback HTTP Benchmark (m2f vs m2h on RTX 5060 Ti)."""
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time

import httpx
import numpy as np
import psutil

RESULTS = Path("results/m2f")
PROCESSED_H = Path("datasets/processed/m2h")


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _gpu_vram_used_mib() -> int:
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], text=True
    ).strip().splitlines()[0]
    return int(out.strip())


def bench_uvicorn_tcp(profile: str, device: str, sample_paths: list[Path], warmup: int = 12, iterations: int = 100) -> dict:
    port = _free_port()
    base_url = f"http://127.0.0.1:{port}"
    env = os.environ.copy()
    env["TRAFFIC_PERCEPTION_PROFILE"] = profile
    env["TRAFFIC_M2_DEVICE"] = device

    t_spawn = time.perf_counter()
    proc = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "project1_api.app:app", "--host", "127.0.0.1", "--port", str(port), "--log-level", "warning"],
        env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
    )
    try:
        # Wait until /health and /models are ready
        ready = False
        for _ in range(120):
            try:
                r = httpx.get(f"{base_url}/health", timeout=2.0)
                if r.status_code == 200:
                    ready = True
                    break
            except Exception:
                time.sleep(0.25)
        if not ready:
            raise RuntimeError(f"Uvicorn failed to start for profile {profile}")
        load_sec = time.perf_counter() - t_spawn

        with httpx.Client(base_url=base_url, timeout=60.0) as client:
            models_resp = client.get("/models")
            assert models_resp.status_code == 200
            m_json = models_resp.json()
            assert m_json["full_frame"]["status"] == "ready", f"Profile {profile} not ready: {m_json}"

            payloads = [(p.name, p.read_bytes()) for p in sample_paths]

            # 1. TRUE COLD REQUEST (first inference call on fresh server, BEFORE any frame/warmup!)
            t_cold0 = time.perf_counter()
            r_cold = client.post("/analyze/image", files={"file": (payloads[0][0], payloads[0][1], "image/jpeg")})
            cold_ms = (time.perf_counter() - t_cold0) * 1000.0
            assert r_cold.status_code == 200

            # 2. Malformed input check -> 422
            r_bad = client.post("/analyze/image", files={"file": ("bad.jpg", b"not-an-image", "image/jpeg")})
            assert r_bad.status_code == 422

            # 3. Warmup >= 12
            for i in range(warmup):
                name, data = payloads[i % len(payloads)]
                rw = client.post("/analyze/image", files={"file": (name, data, "image/jpeg")})
                assert rw.status_code == 200

            # 4. Sequential real HTTP loopback >= 100 iterations
            http_ms = []
            comp_ms: dict[str, list[float]] = {}
            for i in range(iterations):
                name, data = payloads[i % len(payloads)]
                t0 = time.perf_counter()
                resp = client.post("/analyze/image", files={"file": (name, data, "image/jpeg")})
                elapsed = (time.perf_counter() - t0) * 1000.0
                assert resp.status_code == 200
                http_ms.append(elapsed)
                for k, v in resp.json().get("runtime", {}).get("component_latency_ms", {}).items():
                    comp_ms.setdefault(k, []).append(float(v))

            # 5. Frame session endpoint check (/analyze/frame 200 + duplicate 409)
            meta0 = json.dumps({"episode_id": "ep-f5", "source": "cam0", "frame_id": 0, "reset": True, "clock_domain": "media", "source_fps": 10.0})
            fr0 = client.post("/analyze/frame", files={"file": (payloads[0][0], payloads[0][1], "image/jpeg")}, data={"metadata": meta0})
            assert fr0.status_code == 200
            fr_dup = client.post("/analyze/frame", files={"file": (payloads[0][0], payloads[0][1], "image/jpeg")},
                                 data={"metadata": json.dumps({"episode_id": "ep-f5", "source": "cam0", "frame_id": 0, "reset": False, "clock_domain": "media", "source_fps": 10.0})})
            assert fr_dup.status_code == 409

            server_rss_gib = psutil.Process(proc.pid).memory_info().rss / (1024 ** 3)
            vram_mib = _gpu_vram_used_mib() if device == "cuda" else 0

            return {
                "profile": profile,
                "device": device,
                "transport": "uvicorn_tcp_loopback",
                "server_load_sec": round(load_sec, 2),
                "true_cold_http_ms": round(cold_ms, 2),
                "warmup": warmup,
                "iterations": iterations,
                "http_p50_ms": round(float(np.percentile(http_ms, 50)), 2),
                "http_p95_ms": round(float(np.percentile(http_ms, 95)), 2),
                "http_mean_ms": round(float(np.mean(http_ms)), 2),
                "throughput_fps": round(1000.0 / float(np.mean(http_ms)), 2),
                "component_p50_ms": {k: round(float(np.percentile(v, 50)), 2) for k, v in comp_ms.items()},
                "component_p95_ms": {k: round(float(np.percentile(v, 95)), 2) for k, v in comp_ms.items()},
                "device_vram_used_mib": vram_mib,
                "server_rss_gib": round(server_rss_gib, 3),
                "models_ready": True,
                "malformed_422_ok": True,
                "frame_session_200_409_ok": True,
            }
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    coco_dev = json.loads((PROCESSED_H / "coco_dev_1k.json").read_text(encoding="utf-8"))[:5]
    gtsdb_dev = json.loads((PROCESSED_H / "gtsdb_dev.json").read_text(encoding="utf-8"))[:5]
    bosch_dev = json.loads((PROCESSED_H / "bosch_dev.json").read_text(encoding="utf-8"))[:5]
    samples = [Path(r["file"]) for r in (coco_dev + gtsdb_dev + bosch_dev)]

    report = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "desktop": "RTX 5060 Ti 16GB / i5-14600KF / 32GB RAM",
        "transport": "Real Uvicorn TCP loopback HTTP (httpx client -> 127.0.0.1)",
        "sample_count": len(samples),
        "benchmarks": {
            "m2f_cuda": bench_uvicorn_tcp("m2f", "cuda", samples, warmup=12, iterations=100),
            "m2h_cuda": bench_uvicorn_tcp("m2h", "cuda", samples, warmup=12, iterations=100),
        },
    }
    (RESULTS / "runtime.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
