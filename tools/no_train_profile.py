"""Synchronized per-stage profile, separate from paired TCP timings."""

from collections import defaultdict
import json
from pathlib import Path
import statistics
import subprocess
from time import perf_counter

import torch

from perception_core.contracts import FrameIdentity
from perception_core.m2f_execution import DETECTORS, configure
from perception_core.m2f_runtime import build_m2f_engine
from project1_api.app import decode_image
from project1_api.final_model import FREEZE_SHA256, read_approved_freeze


def timed(engine, samples):
    torch.set_num_threads(2)
    values, stage_start = defaultdict(list), {}
    handles = []
    for name in DETECTORS:
        def before(_module, _input, key=name):
            torch.cuda.synchronize()
            stage_start[key] = perf_counter()

        def after(_module, _input, _output, key=name):
            torch.cuda.synchronize()
            values[key + ".forward"].append((perf_counter() - stage_start[key]) * 1000)

        detector = getattr(engine, name)
        handles += [detector.model.register_forward_pre_hook(before), detector.model.register_forward_hook(after)]
        for func in ("_prep", "_prep_pil"):
            if hasattr(detector, func):
                prep = getattr(detector, func)

                def wrap(*args, original=prep, key=name):
                    start = perf_counter()
                    result = original(*args)
                    values[key + ".preprocess"].append((perf_counter() - start) * 1000)
                    return result

                setattr(detector, func, wrap)
    identity = FrameIdentity(frame_id=0, episode_id="profile", source="benchmark", captured_monotonic_s=0.)
    for content in samples:
        start = perf_counter()
        image = decode_image(content)
        values["image_decode"].append((perf_counter() - start) * 1000)
        result, stats = engine.analyze_with_stats(image, identity)
        start = perf_counter()
        result.model_dump_json()
        values["json"].append((perf_counter() - start) * 1000)
        for name, elapsed in stats["component_latency_ms"].items():
            values[name + ".adapter_total"].append(elapsed)
        values["engine_total"].append(result.latency_ms)
    for handle in handles:
        handle.remove()
    return {key: {"median_ms": statistics.median(series), "samples": series} for key, series in values.items()}


if __name__ == "__main__":
    from sys import argv

    path = Path(argv[1])
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    freeze = read_approved_freeze()
    media = [Path("demo_gallery") / name for name in ("scene-s03-026.jpg", "scene-j01-017.jpg", "scene-s01-021.jpg")]
    samples = [path.read_bytes() for path in media] * 2
    policies = {}
    for policy in ("fp32", "fp32-channels-last", "fp16-forward"):
        engine = build_m2f_engine(freeze, "cuda")
        description = configure(engine, policy)
        engine.analyze(decode_image(samples[0]), FrameIdentity(frame_id=0, episode_id="warm",
                                                               source="benchmark", captured_monotonic_s=0.))
        policies[policy] = {"execution": description, "stages": timed(engine, samples)}
        del engine
        torch.cuda.empty_cache()
    path.write_text(json.dumps({"source_commit": commit, "freeze_sha256": FREEZE_SHA256,
                                "scope": "Synchronized hooks; exclude from TCP speed comparison",
                                "inputs": [f.as_posix() for f in media], "policies": policies}, indent=2) + "\n",
                    encoding="utf-8")
