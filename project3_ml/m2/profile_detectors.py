"""Profile each frozen detector independently on the integration image cohort."""
import time

import torch

from project3_ml.gtsrb import sha256
from project3_ml.m1.data import read_json, write_json
from project3_ml.m2.detection_data import read_frame
from project3_ml.m2.evaluate import loaded_engine
from project3_ml.m2.integration import SAMPLES, WARMUP, choose, latency
from project3_ml.m2.lights_data import RESULTS
from project3_ml.m2.review import FREEZE


def profile():
    receipt = read_json(RESULTS / "heldout.json")
    if receipt["freeze_sha256"] != sha256(FREEZE):
        raise ValueError("Incompatible held-out receipt")
    config = read_json(FREEZE)
    images = [read_frame(row) for row in choose().values()]
    results = {}
    torch.set_num_threads(2)
    for device in ("cpu", "cuda"):
        engine = loaded_engine(config, device)
        measured = {}
        for name, detector in (("D0_320x320", engine.d0), ("D1_640x384", engine.d1)):
            times = []
            for i in range(WARMUP + SAMPLES):
                start = time.perf_counter()
                detector.detect(images[i % len(images)])
                if device == "cuda":
                    torch.cuda.synchronize()
                if i >= WARMUP:
                    times.append((time.perf_counter() - start) * 1000)
            measured[name] = latency(times)
        results[device] = measured
        print(device, measured, flush=True)
        del engine
    write_json(RESULTS / "detector_profile.json", {
        "freeze_sha256": receipt["freeze_sha256"], "precision": "FP32", "batch": 1,
        "timing_scope": "Preprocess, model, postprocess and synchronized results. Decode and HTTP excluded.",
        "results": results,
    })


if __name__ == "__main__":
    profile()
