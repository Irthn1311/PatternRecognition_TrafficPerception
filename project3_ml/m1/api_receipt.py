"""Exercise the frozen deployment checkpoint over real local HTTP."""
import io
import os
import socket
import subprocess
import sys
import time
from zipfile import ZipFile

import httpx
import numpy as np
import torch
from PIL import Image

from perception_core.sign import predict_sign
from perception_core.sign_m1 import ARCHITECTURES, load_m1, prepare_roi
from project1_api.app import MAX_BYTES
from project3_ml.gtsrb import TRAIN, sha256
from project3_ml.m1.data import DOWNLOADS, RESULTS, read_json, read_manifest, roi, write_json
from project3_ml.m1.review import DEPLOYMENT, FREEZE


def stats(samples):
    return {"samples": len(samples), "p50_ms": float(np.quantile(samples, .5) * 1000),
            "p95_ms": float(np.quantile(samples, .95) * 1000)}


def timing(operation, count=120, warmup=20):
    for _ in range(warmup):
        operation()
    samples = []
    for _ in range(count):
        start = time.perf_counter()
        operation()
        samples.append(time.perf_counter() - start)
    return {"warmup": warmup, **stats(samples)}


@torch.inference_mode()
def inputs_and_models(receipt, image):
    models = {}
    for experiment in ARCHITECTURES:
        row = next(item for item in receipt["runs"] if item["experiment"] == experiment)
        from pathlib import Path
        path = Path(row["best_checkpoint"])
        if sha256(path) != row["best_checkpoint_sha256"]:
            raise ValueError("Benchmark artifact differs from freeze")
        model, artifact = load_m1(path)
        inputs = prepare_roi(image, artifact["preprocess"]["stats"])
        macs = []
        handles = []
        for layer in model.modules():
            if isinstance(layer, torch.nn.Conv2d):
                handles.append(layer.register_forward_hook(
                    lambda module, _, output: macs.append(output.numel() *
                                                          (module.in_channels // module.groups) *
                                                          np.prod(module.kernel_size))))
            if isinstance(layer, torch.nn.Linear):
                handles.append(layer.register_forward_hook(
                    lambda module, _, output: macs.append(output.numel() * module.in_features)))
        model(inputs)
        for handle in handles:
            handle.remove()
        models[experiment] = {"conv_linear_macs": int(sum(macs)), "seed": row["seed"],
                              "parameters": sum(param.numel() for param in model.parameters()),
                              "cpu_logits": timing(lambda: model(inputs))}
    return models


def api_receipt():
    receipt = read_json(FREEZE)
    torch.set_num_threads(2)
    if sha256(DEPLOYMENT) != receipt["deployment_sha256"]:
        raise ValueError("API model differs from the published selection")
    model, artifact = load_m1(DEPLOYMENT)
    normalization = artifact["preprocess"]["stats"]
    row = next(item for item in read_manifest() if item["split"] == "train")
    with ZipFile(DOWNLOADS / TRAIN) as archive:
        with Image.open(io.BytesIO(archive.read(row["image_path"]))) as source:
            image = source.crop(roi(row)).convert("RGB")
    raw_png = io.BytesIO()
    image.save(raw_png, format="PNG")
    raw_bytes = raw_png.getvalue()
    direct = predict_sign(model, normalization, image, 5)
    comparisons = inputs_and_models(receipt, image)
    prep_stats = timing(lambda: prepare_roi(image, normalization))
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
    environment = os.environ | {"OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2",
                                "TRAFFIC_SIGN_CHECKPOINT": DEPLOYMENT.as_posix()}
    server = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "project1_api.app:app", "--host", "127.0.0.1", "--port", str(port)],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=environment
    )
    try:
        with httpx.Client(base_url=f"http://127.0.0.1:{port}", timeout=10, trust_env=False) as client:
            for _ in range(150):
                if server.poll() is not None:
                    raise RuntimeError("Uvicorn exited before readiness")
                try:
                    if client.get("/health").json() == {"status": "ok"}:
                        break
                except httpx.TransportError:
                    time.sleep(.2)
            else:
                raise RuntimeError("Timed out waiting for local API")
            status = client.get("/models").json()["sign"]
            assert status["status"] == "ready" and status["sha256"] == receipt["deployment_sha256"]
            assert status["experiment"] == artifact["experiment"] and status["seed"] == artifact["seed"]
            parts = {"file": ("roi.png", raw_bytes, "image/png")}

            def predict():
                return client.post("/predict/sign", files=parts).raise_for_status().json()

            result = predict()
            assert [p["class_id"] for p in result["predictions"]] == [p["class_id"] for p in direct]
            delta = max(abs(left["score"] - right["score"])
                        for left, right in zip(direct, result["predictions"]))
            assert delta <= 1e-6
            assert client.post("/predict/sign", files={"file": ("bad.png", b"invalid")}).status_code == 422
            assert client.post("/predict/sign", files={"file": ("big.png", b"0" * (MAX_BYTES + 1))}).status_code == 413
            assert client.post("/predict/sign?top_k=0", files=parts).status_code == 422
            http = timing(predict)
    finally:
        server.terminate()
        server.wait(timeout=10)
    value = {"status": "PASS", "transport": "Uvicorn loopback", "device": "CPU",
             "threads": 2, "batch": 1, "precision": "FP32", "image_split": "train",
             "image_sha256": row["sha256"], "checkpoint_sha256": receipt["deployment_sha256"],
             "api_model": status, "direct_top5_class_ids": [p["class_id"] for p in direct],
             "max_score_delta": delta, "http_statuses": {"valid": 200, "bad_image": 422, "oversize": 413,
                                                        "invalid_top_k": 422},
             "preprocess_only": prep_stats, "http_request": http, "models": comparisons}
    write_json(RESULTS / "api.json", value)
    print(f"M1 API PASS. Loopback p50={http['p50_ms']:.2f}ms, p95={http['p95_ms']:.2f}ms")


if __name__ == "__main__":
    api_receipt()
