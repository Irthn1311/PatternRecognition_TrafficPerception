"""Validate HTTP behavior with the checkpoint trained by the GTSRB smoke."""
import csv
import io
import json
from pathlib import Path
from statistics import median, quantiles
from time import perf_counter
from zipfile import ZipFile

import torch
from fastapi.testclient import TestClient
from PIL import Image

from perception_core.sign import load_sign, predict_sign
from project1_api.app import MAX_BYTES, create_app
from project3_ml.gtsrb import TRAIN, sha256


def main():
    checkpoint = Path("checkpoints/m0/signcnn.pt")
    artifact = torch.load(checkpoint, weights_only=True, map_location="cpu")
    manifest = Path("datasets/manifests/gtsrb_m0.csv")
    assert artifact["manifest_sha256"] == sha256(manifest)
    with manifest.open(newline="", encoding="utf-8") as stream:
        row = next(row for row in csv.DictReader(stream) if row["split"] == "train")
    with ZipFile(Path("datasets/downloads") / TRAIN) as archive:
        with Image.open(io.BytesIO(archive.read(row["image_path"]))) as image:
            roi = image.crop(tuple(int(row[key]) for key in ("x1", "y1", "x2", "y2"))).convert("RGB")
    data = io.BytesIO()
    roi.save(data, format="PNG")
    torch.set_num_threads(2)
    model = load_sign(checkpoint)
    for _ in range(10):
        direct = predict_sign(*model, roi, 5)
    samples = []
    for _ in range(30):
        start = perf_counter()
        predict_sign(*model, roi, 5)
        samples.append((perf_counter() - start) * 1000)
    with TestClient(create_app(checkpoint, allow_m0=True)) as client:
        assert client.get("/health").status_code == 200
        status = client.get("/models").json()["sign"]
        assert status["status"] == "ready" and status["sha256"] == sha256(checkpoint)
        start = perf_counter()
        response = client.post("/predict/sign", files={"file": ("roi.png", data.getvalue(), "image/png")})
        request_ms = (perf_counter() - start) * 1000
        assert response.status_code == 200 and response.json()["predictions"] == direct
        assert client.post("/predict/sign", files={"file": ("bad.png", b"invalid")}).status_code == 422
        assert client.post("/predict/sign", files={"file": ("big.png", b"x" * (MAX_BYTES + 1))}).status_code == 413
        assert client.post("/predict/sign?top_k=0", files={"file": ("roi.png", data.getvalue())}).status_code == 422
    summary = {"status": "PASS", "checks": 6, "device": "cpu", "request_wall_ms": request_ms,
               "inference_roi_batch1": {"warmup": 10, "samples": len(samples),
                                        "p50_ms": median(samples),
                                        "p95_ms": quantiles(samples, n=100, method="inclusive")[94]},
               "checkpoint_sha256": status["sha256"], "source_split": row["split"],
               "source_sample_sha256": row["sha256"], "direct_http_top5_equal": True}
    Path("results/m0/api_smoke.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(summary)


if __name__ == "__main__":
    main()
