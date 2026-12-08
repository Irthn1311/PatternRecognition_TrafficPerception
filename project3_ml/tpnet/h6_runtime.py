"""H6 Desktop API Loopback Benchmark & Regression Verification (TPNet m2h vs M2-R on same desktop)."""
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import time

from fastapi.testclient import TestClient
import numpy as np
import psutil
import torch

from project1_api.app import create_app

RESULTS = Path("results/m2h")
PROCESSED = Path("datasets/processed/m2h")


def bench_profile(profile: str, device: str, sample_paths: list[Path], warmup: int = 12, iterations: int = 100) -> dict:
    old_prof = os.environ.get("TRAFFIC_PERCEPTION_PROFILE")
    old_dev = os.environ.get("TRAFFIC_M2_DEVICE")
    os.environ["TRAFFIC_PERCEPTION_PROFILE"] = profile
    os.environ["TRAFFIC_M2_DEVICE"] = device

    try:
        if device == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        app = create_app()
        with TestClient(app) as client:
            health = client.get("/health")
            assert health.status_code == 200
            models_resp = client.get("/models")
            assert models_resp.status_code == 200
            models_json = models_resp.json()
            assert models_json["full_frame"]["status"] == "ready", f"Profile {profile} not ready: {models_json}"

            # Malformed input check -> 422
            bad = client.post("/analyze/image", files={"file": ("bad.jpg", b"not-an-image", "image/jpeg")})
            assert bad.status_code == 422

            # Frame session check (/analyze/frame)
            img0_bytes = sample_paths[0].read_bytes()
            fr0 = client.post(
                "/analyze/frame",
                files={"file": (sample_paths[0].name, img0_bytes, "image/jpeg")},
                data={"metadata": json.dumps({"episode_id": "ep1", "source": "cam0", "frame_id": 0, "reset": True,
                                              "clock_domain": "media", "source_fps": 10.0})},
            )
            assert fr0.status_code == 200

            # Cold latency (first /analyze/image call)
            t_cold0 = time.perf_counter()
            r_cold = client.post("/analyze/image", files={"file": (sample_paths[0].name, img0_bytes, "image/jpeg")})
            assert r_cold.status_code == 200
            cold_ms = (time.perf_counter() - t_cold0) * 1000.0

            payloads = [(p.name, p.read_bytes()) for p in sample_paths]
            for i in range(warmup):
                name, data = payloads[i % len(payloads)]
                resp = client.post("/analyze/image", files={"file": (name, data, "image/jpeg")})
                assert resp.status_code == 200

            http_ms = []
            comp_ms: dict[str, list[float]] = {}
            for i in range(iterations):
                name, data = payloads[i % len(payloads)]
                t0 = time.perf_counter()
                resp = client.post("/analyze/image", files={"file": (name, data, "image/jpeg")})
                elapsed = (time.perf_counter() - t0) * 1000.0
                assert resp.status_code == 200
                http_ms.append(elapsed)
                rt = resp.json().get("runtime", {}).get("component_latency_ms", {})
                for k, v in rt.items():
                    comp_ms.setdefault(k, []).append(float(v))

            rss_gib = psutil.Process().memory_info().rss / (1024 ** 3)
            alloc_mib = torch.cuda.max_memory_allocated() / (1024 ** 2) if device == "cuda" else 0.0
            res_mib = torch.cuda.max_memory_reserved() / (1024 ** 2) if device == "cuda" else 0.0

            return {
                "profile": profile,
                "device": device,
                "warmup": warmup,
                "iterations": iterations,
                "cold_http_ms": round(cold_ms, 2),
                "http_p50_ms": round(float(np.percentile(http_ms, 50)), 2),
                "http_p95_ms": round(float(np.percentile(http_ms, 95)), 2),
                "throughput_fps": round(1000.0 / float(np.mean(http_ms)), 2),
                "component_p50_ms": {k: round(float(np.percentile(v, 50)), 2) for k, v in comp_ms.items()},
                "component_p95_ms": {k: round(float(np.percentile(v, 95)), 2) for k, v in comp_ms.items()},
                "peak_allocated_mib": round(alloc_mib, 2),
                "peak_reserved_mib": round(res_mib, 2),
                "process_rss_gib": round(rss_gib, 3),
                "models_ready": True,
                "malformed_422_ok": True,
                "frame_session_ok": True,
            }
    finally:
        if old_prof is None:
            os.environ.pop("TRAFFIC_PERCEPTION_PROFILE", None)
        else:
            os.environ["TRAFFIC_PERCEPTION_PROFILE"] = old_prof
        if old_dev is None:
            os.environ.pop("TRAFFIC_M2_DEVICE", None)
        else:
            os.environ["TRAFFIC_M2_DEVICE"] = old_dev


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    # 15 representative dev images (5 COCO + 5 GTSDB + 5 Bosch)
    coco_dev = json.loads((PROCESSED / "coco_dev_1k.json").read_text(encoding="utf-8"))[:5]
    gtsdb_dev = json.loads((PROCESSED / "gtsdb_dev.json").read_text(encoding="utf-8"))[:5]
    bosch_dev = json.loads((PROCESSED / "bosch_dev.json").read_text(encoding="utf-8"))[:5]
    samples = [Path(r["file"]) for r in (coco_dev + gtsdb_dev + bosch_dev)]

    report = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "desktop": "RTX 5060 Ti 16GB / i5-14600KF / 32GB RAM",
        "sample_count": len(samples),
        "benchmarks": {
            "m2h_cuda": bench_profile("m2h", "cuda", samples, warmup=12, iterations=100),
            "m2r_cuda": bench_profile("m2r", "cuda", samples, warmup=12, iterations=100),
            "m2h_cpu": bench_profile("m2h", "cpu", samples, warmup=4, iterations=20),
        },
    }
    (RESULTS / "runtime.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
