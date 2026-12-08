"""Validate M1's frozen deployment and optimizer state without opening its official test."""
import io
import subprocess
from pathlib import Path

import numpy as np
import psutil
import torch
import torchvision
from fastapi.testclient import TestClient
from PIL import Image

from perception_core.sign_m1 import load_m1
from project1_api.app import create_app
from project3_ml.gtsrb import sha256
from project3_ml.m1.data import development_arrays, read_json, write_json
from project3_ml.m1.metrics import matrix, report
from project3_ml.m1.train import norm_tensors, prepare_batch
from project3_ml.m2.lights_data import RESULTS

SIGN_PATH = Path("checkpoints/m1/sign.pt")


def preflight():
    freeze = read_json(Path("results/m1/freeze.json"))
    digest = sha256(SIGN_PATH)
    assert digest == freeze["deployment_sha256"]
    steps = {}
    for row in freeze["runs"]:
        last = Path(row["best_checkpoint"]).with_name("last.pt")
        if not last.exists():
            steps[row["run_id"]] = {"status": "BLOCKED", "reason": "Local resume artifact unavailable"}
            continue
        assert sha256(last) == row["resume_checkpoint_sha256"]
        model_state = torch.load(last, map_location="cpu", weights_only=True)
        counts = {int(value["step"].item()) for value in model_state["optimizer"]["state"].values()}
        assert counts == {1968}
        steps[row["run_id"]] = {"status": "PASS", "steps": counts.pop(),
                                "parameters_with_optimizer_state": len(model_state["optimizer"]["state"])}
    torch.set_num_threads(2)
    tensor = torch.arange(8, device="cuda").float()
    assert tensor.square().sum().item() == 140
    boxes = torch.tensor([[0, 0, 8, 8], [1, 1, 8, 8], [20, 20, 24, 24]], device="cuda", dtype=torch.float32)
    kept = torchvision.ops.nms(boxes, torch.tensor([.9, .8, .7], device="cuda"), .5).tolist()
    assert kept == [0, 2]
    model, artifact = load_m1(SIGN_PATH)
    cuda, _ = load_m1(SIGN_PATH)
    cuda.to("cuda")
    images, labels = development_arrays("val")
    chosen = np.concatenate([np.flatnonzero(labels == label)[:8] for label in range(43)])
    raw = (torch.tensor(images[chosen]), torch.tensor(labels[chosen]))
    x, y = prepare_batch(raw, "cpu", norm_tensors(artifact["preprocess"], "cpu"))
    with torch.inference_mode():
        cpu = model(x).softmax(1)
        with torch.autocast("cuda", dtype=torch.float16):
            gpu = cuda(x.to("cuda")).float().softmax(1).cpu()
    assert torch.isfinite(gpu).all()
    estimates = {}
    for name, values in (("cpu_fp32", cpu), ("cuda_amp", gpu)):
        scores = report(matrix(y.numpy(), values.argmax(1).numpy()))
        estimates[name] = {key: scores[key] for key in ("accuracy", "macro_f1")}
    buffer = io.BytesIO()
    Image.fromarray(images[chosen[0]]).save(buffer, format="PNG")
    with TestClient(create_app(SIGN_PATH)) as client:
        assert client.get("/models").json()["sign"]["sha256"] == digest
        assert client.post("/predict/sign", files={"file": ("val.png", buffer.getvalue(), "image/png")}).status_code == 200
    smi = subprocess.check_output(["nvidia-smi", "--query-gpu=memory.total,memory.used,driver_version",
                                   "--format=csv,noheader,nounits"], text=True).strip().split(", ")
    result = {"status": "PASS", "torch": str(torch.__version__), "vision": torchvision.__version__,
              "cuda_build": torch.version.cuda, "device": torch.cuda.get_device_name(), "cuda_nms_indices": kept,
              "driver": smi[2], "gpu_total_mib": int(smi[0]), "gpu_snapshot_mib": int(smi[1]),
              "ram_bytes": psutil.virtual_memory().total, "free_disk_bytes": psutil.disk_usage(".").free,
              "m1_sha256": digest, "optimizer_steps": steps, "m1_sign_endpoint": 200,
              "m1_validation_precision": {"cohort": "first eight manifest rows per class in validation",
                                          "n": len(chosen), "disagreements": int((cpu.argmax(1) != gpu.argmax(1)).sum()),
                                          "max_probability_delta": float((cpu - gpu).abs().max()), **estimates},
              "official_test_opened": False}
    write_json(RESULTS / "preflight.json", result)
    print(result)


if __name__ == "__main__":
    preflight()
