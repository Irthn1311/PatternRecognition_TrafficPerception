"""Run live HTTP, overlay and matched CPU/CUDA latency checks on real held-out images."""
import io
import json
import os
import socket
import subprocess
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx
import numpy as np
import psutil
import torch
from PIL import Image, ImageDraw

from perception_core.detectors import COCO_CLASSES
from project3_ml.gtsrb import sha256
from project3_ml.m1.data import read_json, write_json
from project3_ml.m2.detection_data import read_frame
from project3_ml.m2.evaluate import identity, loaded_engine
from project3_ml.m2.lights_data import CACHE, RESULTS
from project3_ml.m2.review import FREEZE

RUN = Path("runs/m2")
WARMUP, SAMPLES = 12, 100


def latency(samples):
    return {"warmup": WARMUP, "samples": len(samples),
            "p50_ms": float(np.quantile(samples, .5)), "p95_ms": float(np.quantile(samples, .95)),
            "frames_s_from_mean": float(1000 / np.mean(samples))}


def choose():
    coco = [row for row in read_json(CACHE / "coco_manifest.json") if row["split"] == "holdout"]
    signs = [row for row in read_json(CACHE / "gtsdb_manifest.json") if row["split"] == "holdout"]
    bosch = read_json(CACHE / "bosch_manifest.json")["images"]

    def area(box):
        x, y, xx, yy = box["xyxy"]
        return (xx - x) * (yy - y)

    chosen = {}
    for category in COCO_CLASSES.values():
        positive = [row for row in coco if any(box["class"] == category for box in row["boxes"])]
        if positive:
            chosen[category] = max(positive, key=lambda row: max(
                area(box) for box in row["boxes"] if box["class"] == category))
    chosen["gtsdb_sign"] = max(signs, key=lambda row: max((area(box) for box in row["boxes"]), default=0))
    chosen["bosch_light"] = max(bosch, key=lambda row: max(
        (area(box) for box in row["boxes"] if box["label"] in {"green", "red", "yellow"}), default=0))
    for i, row in enumerate([row for row in coco if not row["boxes"]][:3]):
        chosen[f"coco_empty_{i}"] = row
    return chosen


def encoded(image):
    output = io.BytesIO()
    image.save(output, format="JPEG", quality=93)
    return output.getvalue()


def profile(config, images, device):
    torch.set_num_threads(2)
    if device == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    engine = loaded_engine(config, device)
    times = []
    for i in range(WARMUP + SAMPLES):
        image = images[i % len(images)]
        result = engine.analyze(image, identity(i, f"benchmark_{device}"))
        if i >= WARMUP:
            times.append(result.latency_ms)
    process = psutil.Process().memory_info()
    profile = {"backend": device, "precision": "FP32", "batch": 1, "model_pipeline": latency(times),
               "process_rss_bytes": process.rss, "process_peak_rss_bytes": getattr(process, "peak_wset", process.rss)}
    if device == "cuda":
        profile.update(peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                       peak_reserved_bytes=torch.cuda.max_memory_reserved())
        raw = subprocess.check_output(["nvidia-smi", "--query-gpu=memory.used,temperature.gpu",
                                       "--format=csv,noheader,nounits"], text=True).strip()
        profile["device_wide_snapshot_mib"], profile["temperature_snapshot_c"] = map(int, raw.split(","))
    return profile


def overlay(image, detections, path):
    image = image.copy()
    draw = ImageDraw.Draw(image)
    for detection in detections:
        x1, y1, x2, y2 = detection["bbox_xyxy_px"]
        draw.rectangle((x1, y1, x2 - 1, y2 - 1), outline="#00ffad", width=2)
        txt = f"{detection['coarse_class']} {detection['detector_score']:.2f}"
        if detection["classifier_label"]:
            txt += f" | {detection['classifier_label']}"
        draw.text((x1, max(0, y1 - 13)), txt, fill="white", stroke_width=2, stroke_fill="black")
    image.save(path)


def live(config, sample_rows, device):
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
    environment = os.environ | {
        "OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2", "TRAFFIC_M2_DEVICE": device,
        "TRAFFIC_SIGN_CHECKPOINT": config["models"]["sign"]["path"], "TRAFFIC_M2_FREEZE": FREEZE.as_posix(),
    }
    server = subprocess.Popen([sys.executable, "-m", "uvicorn", "project1_api.app:app",
                               "--host", "127.0.0.1", "--port", str(port)], env=environment,
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        with httpx.Client(base_url=f"http://127.0.0.1:{port}", timeout=30, trust_env=False) as client:
            for _ in range(200):
                if server.poll() is not None:
                    raise RuntimeError("Uvicorn exited before readiness")
                try:
                    if client.get("/health").status_code == 200:
                        break
                except httpx.TransportError:
                    time.sleep(.2)
            else:
                raise RuntimeError("Timed out waiting for Uvicorn")
            registry = client.get("/models").json()
            assert registry["full_frame"]["status"] == "ready", registry
            assert registry["light"]["sha256"] == config["models"]["light"]["sha256"]
            assert registry["sign"]["sha256"] == config["models"]["sign"]["sha256"]
            bytes_by_key = {key: encoded(read_frame(row)) for key, row in sample_rows.items()}

            def parts(payload):
                return {"file": ("frame.jpg", payload, "image/jpeg")}

            receipt = {}
            for key, row in sample_rows.items():
                response = client.post("/analyze/image", files=parts(bytes_by_key[key])).raise_for_status().json()
                detections = response["detections"]
                assert response["status"] == "ok" and response["width"] == row["width"]
                assert all(d["track_id"] is None for d in detections)
                artifact = RUN / f"overlay_{device}_{key}.png"
                overlay(read_frame(row), detections, artifact)
                receipt[key] = {"source_id": row.get("id", row.get("index")), "source_sha256": row["sha256"],
                                "detections": len(detections),
                                "classes": sorted({d["coarse_class"] for d in detections}),
                                "known_fine_labels": [d["classifier_label"] for d in detections if d["classifier_label"]],
                                "overlay": artifact.as_posix(), "overlay_sha256": sha256(artifact)}

            assert client.post("/analyze/image", files=parts(b"invalid")).status_code == 422
            assert client.post("/analyze/image", files=parts(b"0" * (5 * 1024 ** 2 + 1))).status_code == 413
            assert client.post("/analyze/image", files=parts(next(iter(bytes_by_key.values()))),
                               data={"gt": "{}"}).status_code == 422
            light_frame = read_frame(sample_rows["bosch_light"])
            light_box = max(sample_rows["bosch_light"]["boxes"], key=lambda b: b["xyxy"][2] - b["xyxy"][0])
            light = client.post("/predict/light", files=parts(encoded(light_frame.crop(light_box["xyxy"]))))
            assert light.status_code == 200
            sign_frame = read_frame(sample_rows["gtsdb_sign"])
            sign_box = sample_rows["gtsdb_sign"]["boxes"][0]["xyxy"]
            sign = client.post("/predict/sign", files=parts(encoded(sign_frame.crop(sign_box))))
            assert sign.status_code == 200 and sign.json()["sha256"] == config["models"]["sign"]["sha256"]

            def frame(ep, idx, reset=False):
                return client.post("/analyze/frame", files=parts(bytes_by_key["gtsdb_sign"]),
                                   data={"metadata": json.dumps({"episode_id": ep, "source": "root",
                                                                 "frame_id": idx, "reset": reset})})

            with ThreadPoolExecutor(max_workers=2) as workers:
                first = list(workers.map(lambda ep: frame(ep, 0), ("A", "B")))
            assert [res.status_code for res in first] == [200, 200]
            assert {res.json()["frame"]["episode_id"] for res in first} == {"A", "B"}
            assert frame("A", 0).status_code == 409 and frame("A", 1).status_code == 200
            assert frame("B", 0, reset=True).status_code == 200
            durations = []
            payloads = list(bytes_by_key.values())
            for i in range(WARMUP + SAMPLES):
                start = time.perf_counter()
                response = client.post("/analyze/image", files=parts(payloads[i % len(payloads)]))
                response.raise_for_status().json()
                if i >= WARMUP:
                    durations.append((time.perf_counter() - start) * 1000)
            return {"status": "PASS", "http_loopback": latency(durations), "candidate_families": list(receipt),
                    "examples": receipt, "connections": "127.0.0.1, persistent HTTP",
                    "checks": {"full_frame": 200, "light_roi": 200, "sign_m1": 200, "malformed": 422,
                               "over_limit": 413, "unexpected_gt": 422, "duplicate_frame": 409,
                               "concurrent_episode_isolation": "PASS", "explicit_reset": "PASS"}}
    finally:
        server.terminate()
        server.wait(timeout=10)


def integration():
    if not (RESULTS / "heldout.json").exists():
        raise ValueError("Complete frozen held-out evaluation first")
    config = read_json(FREEZE)
    RUN.mkdir(parents=True, exist_ok=True)
    rows = choose()
    images = [read_frame(row) for row in rows.values()]
    results = {}
    for device in ("cpu", "cuda"):
        direct = profile(config, images, device)
        if device == "cuda":
            torch.cuda.empty_cache()
        results[device] = {"direct": direct, "api": live(config, rows, device)}
        print(device, results[device]["direct"]["model_pipeline"], results[device]["api"]["http_loopback"], flush=True)
    write_json(RESULTS / "integration.json", results)


if __name__ == "__main__":
    integration()
