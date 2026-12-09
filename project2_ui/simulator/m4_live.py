"""Run the loopback MetaDrive bridge. The main thread owns all engine operations."""

import argparse
import json
import re
import signal
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from socketserver import ThreadingMixIn
from uuid import uuid4

from .journey_control import JOURNEY, VIEWS, Supervisor
from .m4_transport import Exchange, Frame, Perception, dispatch_loop, sha
from .m4_world import DEV_SEED, SCENES, TrafficWorld

PACKET = re.compile(r"/sim-live/(frame|result)/([a-f0-9]{32}-[0-9]{1,9})")
ACTIONS = {"idle": {"start"}, "ended": {"start", "reset", "stop"}, "error": {"start", "stop"},
           "running": {"pause", "reset", "stop"}, "paused": {"resume", "reset", "stop"}}


class LoopbackServer(ThreadingMixIn, HTTPServer):
    daemon_threads = True

    def __init__(self, port, exchange):
        self.exchange = exchange
        self.slots = threading.BoundedSemaphore(8)
        super().__init__(("127.0.0.1", port), Handler)

    def process_request(self, request, address):
        request.settimeout(2)
        if self.slots.acquire(blocking=False):
            super().process_request(request, address)
        else:
            self.shutdown_request(request)

    def process_request_thread(self, request, address):
        try:
            super().process_request_thread(request, address)
        finally:
            self.slots.release()


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *_args):
        pass

    def send(self, status, payload, content_type="application/json", digest=None, packet=None):
        data = payload if isinstance(payload, bytes) else json.dumps(payload, ensure_ascii=False).encode()
        try:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            if digest:
                self.send_header("ETag", f'"{digest}"')
            if packet:
                self.send_header("X-M4-Packet", packet)
            self.end_headers()
            self.wfile.write(data)
        except (ConnectionError, TimeoutError):
            pass

    def do_GET(self):
        exchange = self.server.exchange
        if self.path == "/sim-live/clock":
            self.send(200, {"host_monotonic_s": time.monotonic()})
            return
        if self.path == "/sim-live/spectator":
            with exchange.condition:
                item = exchange.spectator
            if item is None:
                self.send(404, {"detail": "No spectator image"})
            else:
                key, jpeg, digest, _ = item
                self.send(200, jpeg, "image/jpeg", digest, key)
            return
        if self.path == "/sim-live/camera":
            with exchange.condition:
                frame = exchange.camera
            if frame is None:
                self.send(404, {"detail": "Camera is not capturing"})
            elif self.headers.get("If-None-Match") == f'"{frame.digest}"':
                self.send(304, b"", packet=frame.packet, digest=frame.digest)
            else:
                self.send(200, frame.jpeg, "image/jpeg", frame.digest, frame.packet)
            return
        if self.path in {"/sim-live/status", "/sim-live/latest", "/sim-live/export"}:
            with exchange.condition:
                payload = ([row for _, row, _ in exchange.cache.values()] if self.path.endswith("/export") else
                           exchange.snapshot())
            self.send(200, payload)
            return
        if self.path == "/sim-live/diagnostics":
            with exchange.condition:
                payload = {"timeline": list(exchange.timeline), "actions": list(exchange.actions),
                           "torch_loaded": "torch" in sys.modules}
            self.send(200, payload)
            return
        match = PACKET.fullmatch(self.path)
        if not match:
            self.send(404, {"detail": "Unknown bridge endpoint"})
            return
        kind, key = match.groups()
        with exchange.condition:
            cached = exchange.cache.get(key)
            camera = exchange.camera if exchange.camera and exchange.camera.packet == key else None
            frame = cached[0] if cached else camera
        if kind == "result" and cached:
            self.send(200, cached[1])
        elif kind == "frame" and frame:
            self.send(200, frame.jpeg, "image/jpeg", frame.digest)
        else:
            self.send(410, {"detail": "Frame no longer available"})

    def do_POST(self):
        exchange = self.server.exchange
        if self.path != "/sim-live/command":
            self.send(404, {"detail": "Unknown bridge endpoint"})
            return
        # Vite rewrites Host to the target but keeps the original browser Origin.
        origin = self.headers.get("Origin")
        if origin and not re.fullmatch(r"http://(?:127\.0\.0\.1|localhost):[0-9]{1,5}", origin):
            self.send(403, {"detail": "Only local clients may control the bridge"})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if self.headers.get_content_type() != "application/json" or not 0 < length <= 512:
                raise ValueError
            body = json.loads(self.rfile.read(length))
            action = body["action"]
            scene, mode, view = body.get("scene"), body.get("mode", "observe"), body.get("view")
            variant = body.get("variant", 0)
            if (set(body) - {"action", "scene", "mode", "view", "variant"} or not isinstance(action, str)
                    or (scene is not None and (not isinstance(scene, str) or scene not in (*SCENES, JOURNEY)))
                    or mode not in ("observe", "synchronous") or (mode == "synchronous" and scene != JOURNEY)
                    or type(variant) is not int or variant not in (0, 1, 2)
                    or ("variant" in body and (action != "start" or scene != JOURNEY))
                    or (action != "start" and ("mode" in body or scene is not None))
                    or (action == "view" and view not in VIEWS) or (action != "view" and "view" in body)):
                raise ValueError
        except (ValueError, TypeError, KeyError, AttributeError, TimeoutError):
            self.send(422, {"detail": "Invalid command or scene"})
            return
        with exchange.condition:
            can_view = action == "view" and exchange.scene == JOURNEY and exchange.state in {"running", "paused", "ended"}
            if (not can_view and action not in ACTIONS.get(exchange.state, set())) or exchange.commands or exchange.applying:
                status, payload = 409, {"detail": "Command unavailable in current state"}
            else:
                exchange.command_id += 1
                settings = view if action == "view" else (scene, mode, variant) if scene == JOURNEY else scene
                exchange.commands.append((exchange.command_id, action, settings))
                payload = {"queued": True, "command_id": exchange.command_id}
                status = 202
                exchange.metrics["command_depth_max"] = 1
                exchange.condition.notify_all()
        self.send(status, payload)


class Owner:
    def __init__(self, exchange, step_hz, capture_hz, enabled):
        self.exchange = exchange
        self.world = None
        self.step_period, self.capture_period = 1 / step_hz, 1 / capture_hz
        self.next_step = self.next_capture = 0.
        self.sequence = 0
        self.enabled = enabled
        self.graphics = None
        self.waiting = None
        self.supervisor = Supervisor()
        self.next_view = 0.
        self.variant = 0

    def close_world(self):
        if self.world:
            world, self.world = self.world, None
            world.close()

    def transition(self, action, scene=None):
        exchange = self.exchange
        if action == "view":
            self.world.set_view(scene)
            with exchange.condition:
                exchange.view, exchange.spectator = scene, None
            self.next_view = 0.
            return
        with exchange.condition:
            exchange.invalidate(clear_camera=action in {"start", "reset", "stop"})
            exchange.state = {"start": "starting", "reset": "starting", "stop": "stopping",
                              "pause": "paused", "resume": "running"}[action]
            exchange.error = None
        self.waiting = None
        if action in {"start", "reset", "stop"}:
            self.close_world()
        if action in {"start", "reset"}:
            mode = exchange.drive_mode if action == "reset" else "observe"
            if isinstance(scene, tuple):
                scene, mode, self.variant = scene
            scene = scene or exchange.scene or "S01"
            self.supervisor = Supervisor()
            if scene == JOURNEY:
                from .journey_world import JourneyWorld

                self.world = JourneyWorld(DEV_SEED, timing=(0, 27, 59)[self.variant])
            else:
                self.world = TrafficWorld(scene, DEV_SEED)
            self.graphics = self.world.graphics()
            self.sequence = 0
            self.next_view = 0.
            with exchange.condition:
                exchange.state = "running"
                exchange.scene, exchange.episode = self.world.setup["scene"], uuid4().hex
                exchange.drive_mode, exchange.view = mode, "chase"
                exchange.metrics["world_episodes"] += 1
                exchange.telemetry = self.world.telemetry() | {"graphics": self.graphics}
        elif action == "stop":
            with exchange.condition:
                exchange.state, exchange.telemetry, exchange.episode = "idle", None, None
        self.next_capture = self.next_step = time.monotonic()

    def fail(self, exc):
        try:
            self.close_world()
        finally:
            with self.exchange.condition:
                self.exchange.invalidate(clear_camera=True)
                self.exchange.state = "error"
                self.exchange.error = f"{type(exc).__name__}: {exc}"
                self.exchange.metrics["world_errors"] += 1

    def take_frame(self, now, domain="host_monotonic"):
        exchange = self.exchange
        image, at = self.world.jpeg()
        finished = time.monotonic()
        frame = Frame(f"{exchange.episode}-{self.sequence}", exchange.episode, exchange.scene,
                      self.sequence, at, self.world.telemetry()["sim_time_s"], image, sha(image), domain)
        self.sequence += 1
        with exchange.condition:
            exchange.metrics["render_readback_ms_total"] += round((at - now) * 1000, 3)
            exchange.metrics["encode_ms_total"] += round((finished - at) * 1000, 3)
        exchange.offer(frame, self.enabled)
        return frame

    def view_sample(self, now):
        exchange = self.exchange
        if exchange.scene == JOURNEY and now >= self.next_view and self.world is not None:
            jpeg = self.world.spectator_jpeg()
            if len(jpeg) > 256 * 1024:
                raise RuntimeError("Spectator image exceeds limit")
            key = f"{exchange.episode}-{self.world.tick}-{int(now * 1000)}"
            with exchange.condition:
                exchange.spectator = (key, jpeg, sha(jpeg), exchange.view)
                exchange.metrics["spectator_captures"] += 1
            self.next_view = now + (.6 if exchange.drive_mode == "synchronous" else .32)

    def synchronize(self, now):
        exchange, world = self.exchange, self.world
        with exchange.condition:
            active = exchange.api
            item = exchange.cache.get(self.waiting.packet) if self.waiting else None
            busy = exchange.pending is not None or exchange.inflight is not None
        if not self.enabled or active["status"] != "ready":
            if not busy:
                self.waiting = None
            world.decision = {"reason": "api_wait", "applied": False}
        elif item:
            frame, record, _ = item
            pose = world.control_pose()
            if (frame.episode != exchange.episode or frame.sim_time != world.telemetry()["sim_time_s"]
                    or frame.digest != record["frame"]["sha256"]
                    or record["model"]["instance_id"] != active["instance_id"]):
                self.waiting = None
                world.decision = {"reason": "api_wait", "applied": False}
                return
            from .m4_world import action_for

            ego = world.env.agent
            _, pace = action_for(ego.lane, ego.position, ego.heading_theta, ego.speed)
            action, reason, stop, light = self.supervisor.decide(pose, record["response"]["detections"], pace)
            world.decision = {"packet_id": frame.packet, "sha256": frame.digest, "sim_time_s": frame.sim_time,
                              "reason": reason, "stop_label": stop, "light_label": light, "applied": True,
                              "instance_id": active["instance_id"], "capture_response_ms": record["capture_response_ms"],
                              "state_before": pose}
            self.waiting = None
            alive = True
            steps = 0
            for _ in range(3):
                alive = world.step(action)
                steps += 1
                if not alive:
                    break
            with exchange.condition:
                exchange.metrics["steps"] += steps
                event = world.decision | {"actual_action": world.action, "steps": steps,
                                          "state_after": world.control_pose(), "outcome": world.outcome}
                exchange.actions.append(event)
                if not alive:
                    exchange.invalidate()
                    exchange.state = "ended"
        elif not busy:
            self.waiting = self.take_frame(now, "media")
        with exchange.condition:
            exchange.telemetry = world.telemetry() | {"graphics": self.graphics}

    def iterate(self):
        exchange = self.exchange
        with exchange.condition:
            command = exchange.commands.popleft() if exchange.commands else None
            exchange.applying = command is not None
        if command:
            command_id, action, scene = command
            try:
                self.transition(action, scene)
            except Exception as exc:
                self.fail(exc)
            with exchange.condition:
                exchange.last_command = {"id": command_id, "action": action,
                                         "status": "failed" if exchange.state == "error" else "applied"}
                exchange.applying = False
        if exchange.state != "running":
            if exchange.state == "paused" or (exchange.state == "ended" and command and command[1] == "view"):
                try:
                    self.view_sample(time.monotonic())
                except Exception as exc:
                    self.fail(exc)
            with exchange.condition:
                exchange.condition.wait_for(lambda: exchange.closed or exchange.commands, timeout=.025)
            return
        now = time.monotonic()
        try:
            self.view_sample(now)
            if exchange.drive_mode == "synchronous":
                self.synchronize(now)
                time.sleep(.015)
                return
            if now >= self.next_step:
                self.next_step = now + self.step_period
                alive = self.world.step()
                elapsed = time.monotonic() - now
                with exchange.condition:
                    exchange.telemetry = self.world.telemetry() | {"graphics": self.graphics}
                    exchange.metrics["steps"] += 1
                    exchange.metrics["step_ms_total"] += round(elapsed * 1000, 3)
                    if not alive:
                        exchange.invalidate()
                        exchange.state = "ended"
                if not alive:
                    return
            if now >= self.next_capture:
                self.next_capture = now + self.capture_period
                self.take_frame(time.monotonic())
        except Exception as exc:
            self.fail(exc)
        time.sleep(.002)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8091)
    parser.add_argument("--api-port", type=int, default=8043)
    parser.add_argument("--execution-policy", choices=("fp32", "fp32-lookup"), default="fp32")
    parser.add_argument("--step-hz", type=int, choices=range(3, 11), default=6)
    parser.add_argument("--capture-hz", type=int, choices=range(2, 11), default=5)
    parser.add_argument("--camera-only", action="store_true", help="Measure renderer contention without dispatch")
    parser.add_argument("--receipt", type=Path, help="New local JSON receipt written on orderly exit")
    args = parser.parse_args()
    if "torch" in sys.modules:
        parser.error("Simulator must run without torch")
    if args.receipt and args.receipt.exists():
        parser.error("Refusing to overwrite receipt")
    exchange = Exchange()
    server = LoopbackServer(args.port, exchange)
    http = threading.Thread(target=server.serve_forever, name="m4-loopback", daemon=True)
    client = Perception(args.api_port, execution_policy=args.execution_policy)
    worker = threading.Thread(target=dispatch_loop, args=(exchange, client), name="m4-inference")
    owner = Owner(exchange, args.step_hz, args.capture_hz, not args.camera_only)
    http.start()
    worker.start()
    print(f"MetaDrive bridge http://127.0.0.1:{args.port}/sim-live/status", flush=True)
    if hasattr(signal, "SIGBREAK"):
        signal.signal(signal.SIGBREAK, interrupt)
    try:
        while True:
            owner.iterate()
    except KeyboardInterrupt:
        pass
    finally:
        with exchange.condition:
            exchange.closed = True
            exchange.invalidate(clear_camera=True)
            exchange.condition.notify_all()
        owner.close_world()
        server.shutdown()
        server.server_close()
        worker.join()
        client.http.close()
        if args.receipt:
            args.receipt.parent.mkdir(parents=True, exist_ok=True)
            with args.receipt.open("x", encoding="utf-8") as receipt:
                json.dump({"status": exchange.snapshot(), "timeline": list(exchange.timeline),
                           "torch_loaded": "torch" in sys.modules}, receipt, indent=2)


def interrupt(_signal, _frame):
    raise KeyboardInterrupt


if __name__ == "__main__":
    main()
