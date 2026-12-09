"""Run locked control diagnostics through the real pinned M2-F TCP client."""

import argparse
from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path
import subprocess
from time import monotonic
from uuid import uuid4

from project2_ui.simulator.ground_range import HAZARD_CLASSES, estimate
from project2_ui.simulator.hazard_supervisor import HazardSupervisor
from project2_ui.simulator.journey_control import Supervisor
from project2_ui.simulator.m4_transport import Perception
from project2_ui.simulator.m4_world import action_for
from project2_ui.simulator.world_smoke import projected_box
from tools.no_train_control_course import ControlCourse
from tools.audit_j01_contact import TracedJourney


def evaluator(world):
    ego = world.env.agent
    x, y = map(float, ego.position)
    actors = []
    for key, actor in world.actors.items():
        ax, ay = map(float, actor.position)
        a = float(actor.heading_theta)
        half_x = .5 * (actor.LENGTH * abs(math.cos(a)) + actor.WIDTH * abs(math.sin(a)))
        half_y = .5 * (actor.WIDTH * abs(math.cos(a)) + actor.LENGTH * abs(math.sin(a)))
        delta_x = ax - x - ego.LENGTH * .5 - half_x
        lateral = abs(ay - y) - ego.WIDTH * .5 - half_y
        longitudinal_separation = abs(ax - x) - ego.LENGTH * .5 - half_x
        clearance = math.hypot(max(longitudinal_separation, 0.), max(lateral, 0.))
        actors.append({"actor": key, "xy": [ax, ay], "forward_gap_m": delta_x, "lateral_gap_m": lateral,
                       "ahead": ax >= x, "box_clearance_m": clearance})
    return {"ego_xy": [x, y], "actors": actors}


def one_run(spec, baseline, client, out, a_min, commit, freeze):
    out.mkdir(parents=True, exist_ok=False)
    model = client.registry()
    episode = uuid4().hex
    world = ControlCourse(spec)
    base = Supervisor(stop_released=True)
    policy = HazardSupervisor(minimum_deceleration=a_min, corridor_half_width=1.12)
    records = []
    start = monotonic()
    error = None
    saved = set()
    try:
        while world.outcome is None and world.tick < spec["budget_ticks"] and monotonic() - start < 110.:
            tick = world.tick
            stamp = tick * .1
            jpeg, _ = world.jpeg()
            image_hash = hashlib.sha256(jpeg).hexdigest()
            frame = len(records)
            meta = {"episode_id": episode, "frame_id": frame, "reset": frame == 0, "strict_session": True,
                    "source": "simulation", "clock_domain": "media", "source_timestamp_s": stamp}
            sent = monotonic()
            reply = client.infer(jpeg, model, meta)
            wall_ms = (monotonic() - sent) * 1000
            if world.tick != tick:
                raise RuntimeError("Physics must wait for the pinned response")
            ego = world.env.agent
            camera = world.calibration()
            pace = action_for(ego.lane, ego.position, ego.heading_theta, ego.speed)[1]
            raw_rows = reply["detections"]
            signal_action, base_reason, _, light = base.decide(world.control_pose(), raw_rows, pace)
            # In the locked negative case, disconnect only calibration locally.
            # The accepted inference and raw detections remain in the evidence.
            fault = tick in spec.get("missing_calibration_ticks", [])
            if baseline:
                proposed, reason = signal_action, "base"
                measurements = [estimate(camera, row) for row in raw_rows if row["coarse_class"] in HAZARD_CLASSES]
            else:
                proposed, reason, measurements = policy.decide(calibration=None if fault else camera,
                    rows=raw_rows, speed=ego.speed, stamp=stamp, packet_hash=image_hash,
                    response_hash=hashlib.sha256(jpeg).hexdigest(),
                    episode=model["instance_id"] + episode, base_action=signal_action)
            # Arbitration also preserves the base STOP/light brake command.
            applied = min(signal_action, proposed)
            record = {"tick": tick, "sim_time_s": stamp, "image_sha256": image_hash, "detections": raw_rows,
                      "ranges": [asdict(item) for item in measurements], "speed_mps": float(ego.speed),
                      "base_reason": base_reason, "hazard_reason": reason, "signal_label": light,
                      "proposed": proposed, "calibration_missing": fault, "capture_to_response_ms": wall_ms,
                      "evaluator": evaluator(world), "physics": []}
            for _ in range(3):
                alive = world.step(applied)
                record["physics"].append({"tick": world.tick, "action": world.action, "outcome": world.outcome,
                                          "evaluator": evaluator(world)})
                if not alive:
                    break
            records.append(record)
            if reason not in saved or not alive:
                key = f"{tick:03d}-{reason}.jpg"
                (out / key).write_bytes(jpeg)
                record["image"] = key
                saved.add(reason)
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
    finally:
        report = {"id": spec["id"], "seed": spec["seed"], "baseline": baseline, "source_commit": commit,
                  "freeze_sha256": freeze, "model": model, "outcome": world.outcome or ("error" if error else "budget"),
                  "world": world.setup, "calibration": asdict(world.calibration()), "brake_bound_mps2": a_min,
                  "wall_s": monotonic() - start, "error": error, "frames": records,
                  "terminal_contacts": TracedJourney.terminal_contacts(world)}
        (out / "receipt.json").write_text(json.dumps(report, separators=(",", ":"), ensure_ascii=False) + "\n",
                                          encoding="utf-8")
        world.close()
        print(spec["id"], "baseline" if baseline else "policy", report["outcome"], len(records), error, flush=True)


def calibration_cases(specs, client, target, commit, freeze):
    model = client.registry()
    rows = []
    world = ControlCourse(specs[0])
    try:
        for index, spec in enumerate(specs):
            if index:
                world.env.engine.clear_objects([actor.name for actor in world.actors.values()], force_destroy=True)
                world.actors.clear()
                world.spec = spec
                world._build_journey()
            jpeg, _ = world.jpeg()
            episode = uuid4().hex
            response = client.infer(jpeg, model, {"episode_id": episode, "frame_id": 0, "reset": True,
                                    "strict_session": True, "source": "simulation",
                                    "clock_domain": "media", "source_timestamp_s": 0.})
            calibration = world.calibration()
            image_hash = hashlib.sha256(jpeg).hexdigest()
            filename = spec["id"] + ".jpg"
            (target / filename).write_bytes(jpeg)
            actors = []
            for key, actor in world.actors.items():
                actors.append({"id": key, "class": spec["actors"][0]["class"],
                               "truth_bbox": projected_box(actor.origin, world.camera, world.env.engine.render),
                               **evaluator(world)["actors"][0]})
            rows.append({"id": spec["id"], "image": filename, "sha256": image_hash, "actors": actors,
                         "calibration": asdict(calibration), "detections": response["detections"],
                         "ranges": [asdict(estimate(calibration, det)) if det["coarse_class"] in HAZARD_CLASSES
                                    else None for det in response["detections"]]})
    finally:
        world.close()
    (target / "calibration.json").write_text(json.dumps({"source_commit": commit, "freeze_sha256": freeze,
                    "model": model, "rows": rows}, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--set", choices=("calibration", "confirmation"), required=True)
    parser.add_argument("--brake", type=Path, required=True)
    parser.add_argument("--api-port", type=int, default=8043)
    args = parser.parse_args()
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    freeze = hashlib.sha256(Path("results/m2f/freeze.json").read_bytes()).hexdigest()
    conf = json.loads(args.manifest.read_bytes())
    brake = json.loads(args.brake.read_bytes())
    a_min = min(row["effective_mps2"] for row in brake) * .8
    args.output.mkdir(parents=True, exist_ok=False)
    client = Perception(args.api_port)
    try:
        if args.set == "calibration":
            calibration_cases(conf["calibration"], client, args.output, commit, freeze)
        else:
            for spec in conf[args.set]:
                if spec.get("baseline"):
                    one_run(spec, True, client, args.output / (spec["id"] + "-baseline"), a_min, commit, freeze)
                one_run(spec, False, client, args.output / spec["id"], a_min, commit, freeze)
    finally:
        client.http.close()
