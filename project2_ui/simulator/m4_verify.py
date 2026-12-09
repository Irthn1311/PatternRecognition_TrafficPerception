"""Real loopback soak, paired RGB checks and matched-byte concurrency diagnostics."""

import argparse
import json
import subprocess
import threading
import time
from collections import Counter
from importlib.metadata import distribution, version
from pathlib import Path
from statistics import mean
from uuid import uuid4

import psutil
import requests

from .m4_evaluate import write
from .m4_transport import Perception, sha
from .m4_world import SCENES, TrafficWorld
from .world_smoke import changed_pixels, snapshot, spawn_actor


def spread(values):
    ordered = sorted(values)
    if not ordered:
        return None
    def quantile(frac):
        index = (len(ordered) - 1) * frac
        left = int(index)
        return ordered[left] + (ordered[min(left + 1, len(ordered) - 1)] - ordered[left]) * (index - left)
    return {"n": len(ordered), "mean": mean(ordered), "p50": quantile(.5), "p95": quantile(.95),
            "max": ordered[-1]}


def gpu():
    command = ["nvidia-smi", "--query-gpu=name,driver_version,memory.used,memory.total,utilization.gpu",
               "--format=csv,noheader,nounits"]
    line = subprocess.check_output(command, text=True, timeout=4).strip()
    name, driver, used, total, utilization = map(str.strip, line.split(","))
    return {"name": name, "driver": driver, "used_mib": int(used), "total_mib": int(total),
            "utilization_pct": int(utilization)}


def paired(output, positive_control=False):
    world = TrafficWorld("S02")
    try:
        for _ in range(6):
            world.step()
        if positive_control:
            spawn_actor(world.env, "car", 0, "m4-paired-actor")
        frames = {}
        for color in ("red", "yellow", "green"):
            world.set_color(color)
            rgb, _ = world.rgb()
            from PIL import Image
            Image.fromarray(rgb).save(output / f"paired-{color}.png")
            frames[color] = (rgb, snapshot(world.env), list(world.objects[0].node.getPos()),
                             world.telemetry())
        checks = {
            color: {"changed_pixels": changed_pixels(frames["red"][0], frames[color][0]),
                    "equal_observation": {key: val == frames[color][1][key] for key, val in frames["red"][1].items()},
                    "equal_pose": frames["red"][2:] == frames[color][2:]}
            for color in ("yellow", "green")
        }
        return {"status": "PASS" if all(row["changed_pixels"] > 10 and all(row["equal_observation"].values()) and
                                        row["equal_pose"] for row in checks.values()) else "FAIL",
                "pairs": checks, "physics_step": world.tick,
                "structured_actors": len(frames["red"][1]["structured_actor_context"]),
                "graphics": world.graphics(),
                "images": {name: sha((output / f"paired-{name}.png").read_bytes()) for name in frames}}
    finally:
        world.close()


def concurrency(api_port, output, receipts):
    client = Perception(api_port)
    model = client.registry()
    health, _ = client.request("/health")
    profile, _ = client.request("/demo/profile-receipt")
    world = TrafficWorld("S03")
    try:
        graphics = world.graphics()
        samples = []
        for slot in range(5):
            for _ in range(4):
                world.step()
            image, stamp = world.jpeg()
            samples.append(image)
            (output / f"match-{slot}.jpg").write_bytes(image)
        meta = {"episode_id": "m4-clock-" + uuid4().hex, "frame_id": 0, "source": "simulation",
                "strict_session": True, "reset": True, "clock_domain": "host_monotonic",
                "source_timestamp_s": stamp}
        before = time.monotonic()
        response = client.infer(image, model, meta)
        after = time.monotonic()
    finally:
        world.close()
    timing = response["timing"]
    write(output / "first-frame.json", {"model": model, "request": meta, "response": response, "sha256": sha(image)})
    clock = {"request_started": before, "response_delivered": after, "timing": timing,
             "same_clock_bracket": stamp <= before <= timing["server_received_monotonic_s"] <=
             timing["server_processed_monotonic_s"] <= after}

    def bench():
        run = Perception(api_port)
        run_model = run.registry()
        elapsed = []
        for index, image in enumerate(samples * 3):
            start = time.monotonic()
            run.infer(image, run_model)
            if index >= 5:
                elapsed.append((time.monotonic() - start) * 1000)
        return elapsed

    alone_start = gpu()
    alone = bench()
    alone_end = gpu()
    world = TrafficWorld("S03")
    concurrent = []
    errors = []
    def infer():
        try:
            concurrent.extend(bench())
        except Exception as exc:
            errors.append(repr(exc))
    worker = threading.Thread(target=infer)
    step, render, resources = [], [], []
    try:
        worker.start()
        while worker.is_alive():
            start = time.monotonic()
            world.step()
            mid = time.monotonic()
            world.jpeg()
            step.append((mid - start) * 1000)
            render.append((time.monotonic() - mid) * 1000)
            if len(step) % 10 == 1:
                resources.append(gpu())
            time.sleep(max(0., 1 / 6 - (time.monotonic() - start)))
    finally:
        worker.join()
        world.close()
    if errors:
        raise RuntimeError(errors)
    write(receipts / "concurrency.json", {
        "status": "PASS" if clock["same_clock_bracket"] else "FAIL", "model": model,
        "graphics": graphics, "clock": clock, "health": health, "profile": profile,
        "input_sha256": list(map(sha, samples)), "warmups_per_condition": 5,
        "serial_latency_ms": spread(alone), "concurrent_latency_ms": spread(concurrent),
        "render_and_jpeg_ms": spread(render), "step_ms": spread(step),
        "gpu_alone_snapshots": [alone_start, alone_end], "gpu_concurrent_observed": resources,
        "torch_loaded_in_world": "torch" in __import__("sys").modules,
        "pid": __import__("os").getpid(),
    })


class Bridge:
    def __init__(self, port):
        self.session = requests.Session()
        self.session.trust_env = False
        self.url = f"http://127.0.0.1:{port}/sim-live/"

    def get(self, path):
        response = self.session.get(self.url + path, timeout=5)
        response.raise_for_status()
        return response

    def command(self, action, **kwargs):
        response = self.session.post(self.url + "command", json={"action": action} | kwargs, timeout=3)
        response.raise_for_status()
        identity = response.json()["command_id"]
        deadline = time.monotonic() + 90
        while time.monotonic() < deadline:
            status = self.get("status").json()
            completed = status["last_command"]
            if completed and completed["id"] == identity:
                if completed["status"] == "failed":
                    raise RuntimeError(status["error"])
                return status
            time.sleep(.15)
        raise TimeoutError(action)


def soak(port, output, receipts, seconds):
    bridge = Bridge(port)
    scene_data = []
    lifecycle = []
    sampled_resources = []
    seen = set()
    for scene in SCENES:
        status = bridge.command("start", scene=scene)
        lifecycle.append({"start": status})
        pause = bridge.command("pause")
        time.sleep(1.5)
        frozen = bridge.get("status").json()
        if pause["telemetry"] != frozen["telemetry"] or pause["camera"] != frozen["camera"]:
            raise RuntimeError("Pause continued to capture or step")
        resume = bridge.command("resume")
        status = bridge.command("reset")
        if status["episode"] == resume["episode"]:
            raise RuntimeError("Reset reused the world episode")
        lifecycle.append({"pause": pause, "resume": resume, "reset": status})
        start = time.monotonic()
        active_before = 0.
        counts_before = Counter(status["counts"])
        episodes = 1
        sample_next = 0.
        while active_before + time.monotonic() - start < seconds:
            status = bridge.get("status").json()
            if status["state"] == "ended":
                active_before += time.monotonic() - start
                status = bridge.command("reset")
                episodes += 1
                start = time.monotonic()
            if status["state"] != "running":
                raise RuntimeError(f"In soak: {status['state']} {status['error']}")
            latest = status["latest"]
            if latest and latest["scene"] == scene and latest["packet_id"] not in seen:
                key = latest["packet_id"]
                row = bridge.get("result/" + key).json()
                image = bridge.get("frame/" + key)
                if sha(image.content) != latest["sha256"] or row["frame"]["sha256"] != latest["sha256"]:
                    raise RuntimeError("Mailbox matched a result to different bytes")
                seen.add(key)
                (output / f"{scene}-live-{len(seen):03}.jpg").write_bytes(image.content)
                write(output / f"{scene}-live-{len(seen):03}.json", row)
            if time.monotonic() >= sample_next:
                sampled_resources.append({"scene": scene, "host_time": time.monotonic(),
                                          "system_ram_used_mib": psutil.virtual_memory().used / 2**20, **gpu()})
                sample_next = time.monotonic() + 2
            time.sleep(.22)
        end = bridge.command("pause")
        active = active_before + time.monotonic() - start
        counts = {key: value - counts_before[key] for key, value in end["counts"].items()}
        scene_data.append({"scene": scene, "active_s": active, "counts": counts, "episodes": episodes,
                           "result_fps": counts.get("accepted", 0) / active,
                           "camera_fps": counts.get("captured", 0) / active,
                           "step_fps": counts.get("steps", 0) / active,
                           "approx_sim_time_over_wall_time": .1 * counts.get("steps", 0) / active})
        lifecycle.append({"stop": bridge.command("stop")})
        print(scene_data[-1], flush=True)
    diagnostics = bridge.get("diagnostics").json()
    timeline = diagnostics["timeline"]
    accepted = [row for row in timeline if row["outcome"] == "accepted"]
    total = sum(row["active_s"] for row in scene_data)
    valid = sum(row["counts"].get("accepted", 0) for row in scene_data)
    write(receipts / "live_transport.json", {
        "status": "PASS" if total >= 120 and valid >= 30 and valid / total >= .5 else "PARTIAL",
        "scenes": scene_data, "active_s": total, "successes": valid, "result_fps": valid / total,
        "matched_packets_saved": len(seen), "torch_loaded_in_world": diagnostics["torch_loaded"],
        "stale_in_timeline": sum(row["stale"] for row in accepted), "accepted_in_timeline": len(accepted),
        "track_ids_in_timeline": sum(row["track_count"] for row in accepted),
        "latency_ms": {key: spread([row[key] for row in accepted]) for key in
                       ("capture_dispatch_ms", "tcp_ms", "capture_response_ms")},
        "resources_sampled_after_2s_delay": sampled_resources,
        "observed_vram_max_mib": max(row["used_mib"] for row in sampled_resources),
        "browser_presentation_age": "NOT_RUN",
    })
    write(receipts / "lifecycle.json", {"status": "PASS", "events": [
        {action: {key: state[key] for key in ("state", "scene", "episode", "telemetry", "last_command")}
         for action, state in event.items()} for event in lifecycle]})
    write(receipts / "live_timeline.json", timeline)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=("concurrency", "soak", "vision-paired-actor"))
    parser.add_argument("--port", type=int, default=8091)
    parser.add_argument("--api-port", type=int, default=8043)
    parser.add_argument("--scene-seconds", type=int, default=43)
    args = parser.parse_args()
    out = Path("runs/m4") / args.operation
    out.mkdir(parents=True, exist_ok=False)
    receipts = Path("results/m4")
    receipts.mkdir(parents=True, exist_ok=True)
    if args.operation == "concurrency":
        write(receipts / "vision_only.json", paired(out))
        meta = distribution("metadrive-simulator").read_text("direct_url.json")
        write(receipts / "world.json", {"metadata": json.loads(meta), "panda3d": version("panda3d"),
                                       "scenes": SCENES, "asset_version": version("metadrive-simulator")})
        concurrency(args.api_port, out, receipts)
    elif args.operation == "soak":
        soak(args.port, out, receipts, args.scene_seconds)
    else:
        write(receipts / "vision_only_paired_actor.json", paired(out, positive_control=True))
