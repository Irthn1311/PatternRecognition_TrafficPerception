"""Trace actual MetaDrive contacts while running the production J01 bridge owner."""

import argparse
import hashlib
import json
import subprocess
from collections import Counter
from pathlib import Path
from threading import Thread
from time import monotonic
from unittest.mock import patch

from metadrive.utils.utils import get_object_from_node

from project2_ui.simulator import journey_world
from project2_ui.simulator.journey_control import JOURNEY
from project2_ui.simulator.m4_live import Owner
from project2_ui.simulator.m4_transport import Exchange, Perception, dispatch_loop


def vector(value):
    return list(map(float, value))


def actor_row(actor):
    return {"name": actor.name, "kind": type(actor).__name__, "xy": vector(actor.position),
            "heading_rad": float(actor.heading_theta), "velocity_mps": vector(actor.velocity),
            "length_m": float(actor.LENGTH), "width_m": float(actor.WIDTH)}


class TracedJourney(journey_world.JourneyWorld):
    def __init__(self, *args, **kwargs):
        self.capture_ms = []
        super().__init__(*args, **kwargs)
        self.trajectory = [self.pose()]

    def pose(self):
        return {"tick": self.tick, "ego": actor_row(self.env.agent), "lead": actor_row(self.actors["lead"]),
                "action": self.action, "signal": self.color}

    def step(self, longitudinal=None):
        alive = super().step(longitudinal)
        if self.tick % 10 == 0 or self.env.agent.position[0] >= self.finish - 8 or not alive:
            self.trajectory.append(self.pose())
        return alive

    def jpeg(self):
        started = monotonic()
        result = super().jpeg()
        self.capture_ms.append((monotonic() - started) * 1000)
        return result

    def terminal_contacts(self):
        ego = self.env.agent
        world = self.env.engine.physics_world.dynamic_world
        points = []
        for contact in world.contactTest(ego.body).getContacts():
            node0, node1 = contact.getNode0(), contact.getNode1()
            other = node1 if node0 == ego.body else node0
            actor = get_object_from_node(other)
            point = contact.getManifoldPoint()
            points.append({"node": other.getName(), "actor": actor.name if actor else None,
                           "distance_m": float(point.getDistance()),
                           "point_on_a_xyz": vector(point.getPositionWorldOnA()),
                           "point_on_b_xyz": vector(point.getPositionWorldOnB())})
        return points


def run(args):
    args.output.mkdir(parents=True, exist_ok=False)
    source_commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    world_source_sha256 = hashlib.sha256(Path(journey_world.__file__).read_bytes()).hexdigest()
    client = Perception(args.api_port, execution_policy=args.execution_policy)
    registry = client.registry()
    exchange = Exchange()
    owner = Owner(exchange, step_hz=9, capture_hz=5, enabled=True)
    worker = Thread(target=dispatch_loop, args=(exchange, client), name="j01-inference")
    worker.start()
    start = monotonic()
    try:
        # Only the audit process substitutes the read-only trace subclass.
        with patch.object(journey_world, "JourneyWorld", TracedJourney):
            owner.transition("start", (JOURNEY, args.mode, args.variant))
        while exchange.state == "running" and monotonic() - start < args.timeout:
            owner.iterate()
        elapsed = monotonic() - start
        if owner.world is None:
            raise RuntimeError(exchange.error)
        world = owner.world
        actors = {"ego": world.env.agent, **world.actors}
        last = world.lanes[-1]
        lanes = world.env.current_map.road_network.graph[last.index[0]][last.index[1]]
        final = world.telemetry()
        contacts = world.terminal_contacts()
        with exchange.condition:
            actions = list(exchange.actions)
            timeline = list(exchange.timeline)
            exchange_metrics = dict(exchange.metrics)
        summary = {
            "source_commit": source_commit, "world_source_sha256": world_source_sha256,
            "primary_render_and_encode_ms": world.capture_ms,
            "mode": args.mode, "variant": args.variant, "wall_budget_s": args.timeout,
            "wall_s": elapsed, "final": final, "contacts": contacts,
            "crash_flags": {name: bool(getattr(world.env.agent, name)) for name in
                            ("crash_vehicle", "crash_object", "crash_human", "crash_building")},
            "actors": {key: actor_row(actor) for key, actor in actors.items()},
            "scene": world.setup,
            "last_edge_lanes": [{"index": list(lane.index), "start_xy": vector(lane.position(0, 0)),
                                 "end_xy": vector(lane.position(lane.length, 0))} for lane in lanes],
            "model": registry, "decisions": dict(Counter(row["reason"] for row in actions)),
            "packets": dict(Counter(row["outcome"] for row in timeline)), "state": exchange.state, "exchange_metrics": exchange_metrics,
            "error": exchange.error, "trajectory": world.trajectory, "decision_log": actions,
        }
        image = world.spectator_jpeg()
        (args.output / "terminal-chase.jpg").write_bytes(image)
        summary["terminal_image_sha256"] = hashlib.sha256(image).hexdigest()
        (args.output / "receipt.json").write_text(json.dumps(summary, indent=2) + "\n",
                                                  encoding="utf-8", newline="\n")
        print(json.dumps({"mode": args.mode, "variant": args.variant, "outcome": final["outcome"],
                          "tick": final["tick"], "wall_s": elapsed, "contacts": contacts,
                          "ego": summary["actors"]["ego"], "lead": summary["actors"]["lead"]}), flush=True)
    finally:
        with exchange.condition:
            exchange.closed = True
            exchange.invalidate(clear_camera=True)
            exchange.condition.notify_all()
        owner.close_world()
        worker.join()
        client.http.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("observe", "synchronous"))
    parser.add_argument("output", type=Path)
    parser.add_argument("--variant", type=int, choices=(0, 1, 2), default=0)
    parser.add_argument("--api-port", type=int, default=8043)
    parser.add_argument("--timeout", type=int, default=180)
    parser.add_argument("--execution-policy", choices=("fp32", "fp32-lookup"), default="fp32")
    run(parser.parse_args())
