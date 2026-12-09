"""Paired, serial Uvicorn runtime comparisons using exact preregistered demo bytes."""

import argparse
import hashlib
import json
import math
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path
from uuid import uuid4

import requests

from project1_api.final_model import FREEZE_SHA256


def sha(blob):
    return hashlib.sha256(blob).hexdigest()


def write(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")


def gpu_used():
    raw = subprocess.check_output(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                                  timeout=5, text=True)
    return int(raw.splitlines()[0])


def manifest(destination, output):
    gallery = json.loads(Path("demo_gallery/manifest.json").read_bytes())
    rows = []
    destination.mkdir(parents=True, exist_ok=True)
    for item in gallery:
        path = Path("demo_gallery") / item["file"]
        endpoint = {"sign": "/predict/sign", "light": "/predict/light"}.get(item["kind"], "/analyze/image")
        if item["kind"] == "video":
            path = destination / (item["id"] + ".jpg")
            subprocess.run(["ffmpeg", "-v", "error", "-n", "-ss", "1.50", "-i",
                            str(Path("demo_gallery") / item["file"]), "-frames:v", "1", "-q:v", "2", str(path)],
                           check=True)
            endpoint = "/analyze/frame"
        partition = "parity" if (item["id"].startswith(("scene-s02", "video-s02", "photo-"))
                                 or item["kind"] in ("sign", "light") and item["id"][-1] in "02468") else "development"
        rows.append({"id": item["id"], "endpoint": endpoint, "path": path.as_posix(),
                     "sha256": sha(path.read_bytes()), "source_file": item["file"], "source_sha256": item["sha256"],
                     "partition": partition, "source_time_s": 1.5 if item["kind"] == "video" else None})
    write(output, {"scope": "Known demo/gallery split for runtime parity, no AP/accuracy claim", "entries": rows})


def normalize(payload):
    return {k: v for k, v in payload.items() if k not in {"frame", "latency_ms", "runtime", "timing", "temporal"}}


def compare(a, b):
    if "detections" not in a:
        return {"exact": a == b, "label_equal": a == b, "score_delta": 0.}
    ra, rb = a["detections"], b["detections"]
    candidates = []
    for i, d in enumerate(ra):
        for j, e in enumerate(rb):
            if d["coarse_class"] != e["coarse_class"]:
                continue
            p, q = d["bbox_xyxy_px"], e["bbox_xyxy_px"]
            area = max(0, min(p[2], q[2]) - max(p[0], q[0])) * max(0, min(p[3], q[3]) - max(p[1], q[1]))
            union = (p[2]-p[0])*(p[3]-p[1]) + (q[2]-q[0])*(q[3]-q[1]) - area
            if area and area / union >= .5:
                candidates.append((area / union, i, j))
    left, right = set(), set()
    pairs = []
    for iou, i, j in sorted(candidates, reverse=True):
        if i not in left and j not in right:
            left.add(i)
            right.add(j)
            pairs.append((iou, ra[i], rb[j]))
    fields = ("classifier_status", "classifier_label", "track_id")
    return {"exact": a == b, "baseline_count": len(ra), "candidate_count": len(rb), "matched": len(pairs),
            "fine_mismatch": sum(any(d[key] != e[key] for key in fields) for _, d, e in pairs),
            "min_iou": min((pair[0] for pair in pairs), default=None),
            "score_delta": max((abs(d["detector_score"]-e["detector_score"]) for _, d, e in pairs), default=0.),
            "red_to_green": sum(d["classifier_label"] == "red" and e["classifier_label"] == "green" for _, d, e in pairs)}


def run_block(policy, rows, port, log, *, warm=12, parity=()):
    env = os.environ | {"TRAFFIC_M2_DEVICE": "cuda", "TRAFFIC_PERCEPTION_PROFILE": "m2f",
                        "TRAFFIC_M2F_EXECUTION": policy, "OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2"}
    url = f"http://127.0.0.1:{port}"
    session = requests.Session()
    session.trust_env = False
    samples, memory, results = [], [], {}
    with log.open("wb") as stdout:
        ready_start = time.perf_counter()
        process = subprocess.Popen([sys.executable, "-m", "uvicorn", "tools.no_train_bench_api:app", "--host",
                                    "127.0.0.1", "--port", str(port), "--log-level", "warning"],
                                   env=env, stdout=stdout, stderr=subprocess.STDOUT,
                                   creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        try:
            while time.perf_counter() - ready_start < 55:
                if process.poll() is not None:
                    raise RuntimeError(f"Uvicorn exited for {policy}: {log}")
                try:
                    registry = session.get(url + "/models", timeout=3).json()["full_frame"]
                    break
                except requests.ConnectionError:
                    time.sleep(.25)
            else:
                raise RuntimeError(f"Uvicorn did not start for {policy}: {log}")
            start_ms = (time.perf_counter() - ready_start) * 1000
            assert registry["status"] == "ready" and registry["device"] == "cuda"
            assert registry["execution"]["policy"] == policy and registry["freeze_sha256"] == FREEZE_SHA256

            episode = uuid4().hex
            frame_id = 0

            def infer(row, *, fresh=False):
                nonlocal frame_id
                path = Path(row["path"])
                content = path.read_bytes()
                assert sha(content) == row["sha256"]
                data = None
                if row["endpoint"] == "/analyze/frame":
                    i = 0 if fresh else frame_id
                    data = {"metadata": json.dumps({"source": "video", "episode_id": uuid4().hex if fresh else episode,
                                                   "frame_id": i, "source_timestamp_s": i * .3,
                                                   "clock_domain": "media", "strict_session": True, "reset": i == 0})}
                    if not fresh:
                        frame_id += 1
                start = time.perf_counter()
                reply = session.post(url + row["endpoint"], files={"file": (path.name, content)}, data=data, timeout=35)
                elapsed = (time.perf_counter() - start) * 1000
                reply.raise_for_status()
                parse_start = time.perf_counter()
                body = reply.json()
                return {"id": row["id"], "wall_ms": elapsed, "client_json_ms": (time.perf_counter()-parse_start)*1000,
                        "engine_ms": body.get("latency_ms"), "stages": body.get("runtime", {}).get("component_latency_ms"),
                        "prediction": normalize(body)}

            cold = infer(rows[0])
            for n in range(warm):
                infer(rows[n % len(rows)])
            session.get(url + "/_benchmark/resources?reset=true", timeout=8).raise_for_status()
            for i, row in enumerate(rows):
                if i % 10 == 0:
                    memory.append(gpu_used())
                item = infer(row)
                item.pop("prediction")
                samples.append(item)
            peaks = session.get(url + "/_benchmark/resources", timeout=8).json()
            memory.append(gpu_used())
            for row in parity:
                results[row["id"]] = infer(row, fresh=True)["prediction"]
            latencies = sorted(row["wall_ms"] for row in samples)
            return {"samples": samples, "policy": policy, "registry": registry, "peaks": peaks,
                    "gpu_sampled_mib": memory, "cold_request_ms": cold["wall_ms"], "startup_ms": start_ms,
                    "warm_up": warm, "p50_ms": statistics.median(latencies),
                    "p95_ms": latencies[math.ceil(len(latencies) * .95)-1],
                    "throughput": len(latencies) * 1000. / sum(latencies)}, results
        finally:
            session.close()
            process.terminate()
            process.wait(timeout=20)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("manifest", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--lock", action="store_true")
    cli.add_argument("--policy", choices=("fp32-lookup", "fp32-channels-last", "fp16-forward"), default="fp16-forward")
    cli.add_argument("--port", type=int, default=8460)
    args = cli.parse_args()
    if args.lock:
        manifest(args.output, args.manifest)
    else:
        args.output.mkdir(parents=True, exist_ok=False)
        rows = json.loads(args.manifest.read_bytes())["entries"]
        benchmark = [row for row in rows if row["partition"] == "development" and row["endpoint"].startswith("/analyze")]
        assert benchmark
        order = [benchmark[i % len(benchmark)] for i in range(30)]
        parity = [r for r in rows if r["partition"] == "parity"]
        write(args.output / "protocol.json", {
            "source_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
            "worktree_status": subprocess.check_output(["git", "status", "--porcelain"], text=True).splitlines(),
            "freeze_sha256": FREEZE_SHA256, "manifest_sha256": sha(args.manifest.read_bytes()),
            "candidate": args.policy, "request_order": [r["id"] for r in order], "block_order": ["AB", "BA", "AB"],
        })
        baseline, comparisons = {}, []
        for block in range(3):
            arms = ("fp32", args.policy) if block != 1 else (args.policy, "fp32")
            for arm in arms:
                result, values = run_block(arm, order, args.port, args.output / f"b{block}-{arm}.log",
                                           parity=parity if block == 0 else ())
                write(args.output / f"b{block}-{arm}.json", result)
                if block == 0 and arm == "fp32":
                    baseline = values
                elif block == 0:
                    comparisons = [{"id": key, **compare(baseline[key], value)} for key, value in values.items()]
                    write(args.output / "parity.json", {"comparisons": comparisons, "baseline": baseline,
                                                       "candidate": values})
                print(block, arm, result["p50_ms"], result["p95_ms"], flush=True)
