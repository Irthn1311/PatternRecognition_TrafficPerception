"""Bounded data exchange and pinned M2-F HTTP client, with no simulator or torch imports."""

import hashlib
import json
import math
import threading
import time
from collections import Counter, OrderedDict, deque
from dataclasses import dataclass
from pathlib import Path

import requests

FREEZE_SHA = "e2f23331376efea7015654340fb6ea79345d0024b5ca59c9078f8a777d553781"
FREEZE = Path(__file__).resolve().parents[2] / "results/m2f/freeze.json"
MAX_JPEG = 256 * 1024
MAX_RESPONSE = 256 * 1024


def sha(data):
    return hashlib.sha256(data).hexdigest()


class ApiFailure(RuntimeError):
    pass


class Perception:
    def __init__(self, port, *, execution_policy="fp32"):
        if execution_policy not in {"fp32", "fp32-lookup"}:
            raise ValueError("Unsupported live M2-F execution policy")
        self.execution_policy = execution_policy
        self.origin = f"http://127.0.0.1:{port}"
        self.http = requests.Session()
        self.http.trust_env = False
        data = FREEZE.read_bytes()
        if sha(data) != FREEZE_SHA:
            raise ApiFailure("Frozen configuration digest differs")
        self.freeze = json.loads(data)

    def request(self, path, **kwargs):
        method = "POST" if "files" in kwargs else "GET"
        with self.http.request(method, self.origin + path, stream=True, timeout=(1, 12),
                               allow_redirects=False, **kwargs) as response:
            if response.status_code != 200:
                error = response.headers.get("X-Traffic-Error", "request_failed")
                raise ApiFailure(f"API HTTP {response.status_code}: {error}")
            data = bytearray()
            for chunk in response.iter_content(16384):
                data.extend(chunk)
                if len(data) > MAX_RESPONSE:
                    raise ApiFailure("API response exceeded limit")
            body = json.loads(data)
            if not isinstance(body, dict):
                raise ApiFailure("API returned an invalid object")
            return body, response.headers.get("X-Traffic-Instance")

    def registry(self):
        registry, instance = self.request("/models")
        profile = registry["full_frame"]
        wanted = self.freeze
        execution = profile.get("execution", {"policy": "fp32"})
        if (not instance or instance != registry["instance_id"] or
                (profile["profile"], profile["status"], profile["device"], profile["precision"]) !=
                ("m2f", "ready", "cuda", "FP32") or
                not isinstance(execution, dict) or execution.get("policy") != self.execution_policy or
                profile["freeze_sha256"] != FREEZE_SHA or profile.get("thresholds") != wanted["thresholds"] or
                profile["model_versions"] != wanted["model_versions"] or profile["models"] != wanted["models"] or
                any(registry[key]["status"] != "ready" or registry[key]["device"] != "cuda" or
                    registry[key]["sha256"] != wanted["models"][key]["sha256"] for key in ("light", "sign"))):
            raise ApiFailure(f"Live requires the pinned M2-F CUDA policy {self.execution_policy}")
        return {"instance_id": instance, "profile": "m2f", "device": "cuda",
                "execution_policy": self.execution_policy,
                "model_versions": wanted["model_versions"], "freeze_sha256": FREEZE_SHA,
                "hashes": {name: row["sha256"] for name, row in wanted["models"].items()}}

    def infer(self, image, model, meta=None):
        fields = {} if meta is None else {"data": {"metadata": json.dumps(meta, separators=(",", ":"))}}
        path = "/analyze/image" if meta is None else "/analyze/frame"
        body, instance = self.request(path, files={"file": ("camera.jpg", image, "image/jpeg")},
                                      headers={"X-Traffic-Instance": model["instance_id"]}, **fields)
        if (instance != model["instance_id"] or body["status"] != "ok" or
                body["model_versions"] != model["model_versions"] or (body["width"], body["height"]) != (640, 360)):
            raise ApiFailure("Result dimensions, version or instance differ")
        if meta is not None:
            keys = ("episode_id", "frame_id", "source")
            timing = body["timing"]
            if (any(body["frame"][k] != meta[k] for k in keys) or
                    timing["clock_domain"] != meta["clock_domain"] or
                    timing["source_timestamp_s"] != meta["source_timestamp_s"] or
                    type(timing["stale_for_fusion"]) is not bool or
                    (timing["stale_for_fusion"] and any(row.get("track_id") is not None
                                                       for row in body["detections"]))):
                raise ApiFailure("Result frame identity or fusion contract differs")
        for row in body["detections"]:
            x1, y1, x2, y2 = row["bbox_xyxy_px"]
            if not (0 <= x1 < x2 <= 640 and 0 <= y1 < y2 <= 360 and math.isfinite(row["detector_score"])):
                raise ApiFailure("Result contains invalid box or score")
        return body


@dataclass(frozen=True)
class Frame:
    packet: str
    episode: str
    scene: str
    sequence: int
    at: float
    sim_time: float
    jpeg: bytes
    digest: str
    domain: str = "host_monotonic"

    def metadata(self):
        return {"packet_id": self.packet, "world_episode": self.episode, "scene": self.scene,
                "capture_seq": self.sequence, "source_monotonic_s": self.at,
                "sim_time_s": self.sim_time, "sha256": self.digest, "clock_domain": self.domain}


class Exchange:
    def __init__(self, cache_items=60, cache_bytes=8 * 1024 * 1024):
        self.condition = threading.Condition()
        self.commands = deque(maxlen=4)
        self.timeline = deque(maxlen=2400)
        self.metrics = Counter()
        self.camera = self.pending = self.inflight = None
        self.spectator = None
        self.view = "chase"
        self.drive_mode = "observe"
        self.actions = deque(maxlen=1600)
        self.epoch = 0
        self.closed = False
        self.cache = OrderedDict()
        self.cache_size = 0
        self.cache_items, self.cache_bytes = cache_items, cache_bytes
        self.state = "idle"
        self.scene = self.episode = self.telemetry = self.error = None
        self.api = {"status": "checking"}
        self.command_id = 0
        self.last_command = None
        self.applying = False

    def invalidate(self, *, clear_camera=False):
        self.epoch += 1
        if self.pending:
            self.metrics["pending_discarded"] += 1
        self.pending = None
        if clear_camera:
            self.camera = None
            self.spectator = None

    def offer(self, frame, dispatch):
        assert len(frame.jpeg) <= MAX_JPEG
        with self.condition:
            self.camera = frame
            self.metrics["captured"] += 1
            if dispatch:
                if self.pending:
                    self.metrics["pending_overwritten"] += 1
                self.pending = frame
                self.metrics["pending_depth_max"] = 1
            self.condition.notify_all()

    def archive(self, frame, row, size):
        self.cache[frame.packet] = (frame, row, size)
        self.cache_size += size
        while len(self.cache) > self.cache_items or self.cache_size > self.cache_bytes:
            _, (_, _, evicted) = self.cache.popitem(last=False)
            self.cache_size -= evicted
            self.metrics["cache_evicted"] += 1

    def snapshot(self):
        camera = self.camera.metadata() if self.camera else None
        review = [row["frame"] | {"profile": row["model"]["profile"], "instance_id": row["model"]["instance_id"],
                                  "stale": row["response"]["timing"]["stale_for_fusion"]}
                  for _, row, _ in self.cache.values()]
        return {"state": self.state, "scene": self.scene, "episode": self.episode,
                "telemetry": self.telemetry, "error": self.error, "api": self.api,
                "camera": camera, "latest": review[-1] if review else None, "review": review,
                "counts": dict(self.metrics), "pending": int(self.pending is not None),
                "inflight": int(self.inflight is not None), "cache_payload_bytes": self.cache_size,
                "last_command": self.last_command, "view": self.view, "drive_mode": self.drive_mode,
                "spectator": ({"packet_id": self.spectator[0], "view": self.spectator[3]}
                              if self.spectator else None)}


def dispatch_loop(exchange, client):
    model = episode = None
    frame_id = 0
    known_epoch = -1
    next_probe = 0.
    while True:
        with exchange.condition:
            exchange.condition.wait_for(lambda: exchange.closed or
                                        (model and exchange.state == "running" and exchange.pending), timeout=.3)
            if exchange.closed:
                return
            epoch = exchange.epoch
            if known_epoch != epoch:
                episode = None
                known_epoch = epoch
        if time.monotonic() >= next_probe:
            try:
                ready = client.registry()
            except (requests.RequestException, ApiFailure, ValueError, KeyError, TypeError) as exc:
                ready = None
                with exchange.condition:
                    exchange.api = {"status": "unavailable", "detail": str(exc)}
            else:
                with exchange.condition:
                    exchange.api = {"status": "ready", **ready}
            if ready != model:
                model, episode = ready, None
            next_probe = time.monotonic() + (3 if model else 1)
        with exchange.condition:
            if not model or exchange.state != "running" or exchange.epoch != epoch or exchange.pending is None:
                continue
            frame = exchange.inflight = exchange.pending
            exchange.pending = None
            if episode is None:
                from uuid import uuid4
                episode, frame_id = "m4-" + uuid4().hex, 0
                exchange.metrics["tracking_episodes"] += 1
            metadata = {"episode_id": episode, "frame_id": frame_id, "reset": frame_id == 0,
                        "strict_session": True, "source": "simulation", "clock_domain": frame.domain,
                        "source_timestamp_s": frame.sim_time if frame.domain == "media" else frame.at}
            frame_id += 1
            exchange.metrics["submitted"] += 1
            exchange.metrics["inflight_max"] = 1
        start = time.monotonic()
        result = failure = None
        try:
            result = client.infer(frame.jpeg, model, metadata)
        except (requests.RequestException, ApiFailure, ValueError, KeyError, TypeError) as exc:
            failure = str(exc)
        finished = time.monotonic()
        with exchange.condition:
            exchange.inflight = None
            timings = {"capture_dispatch_ms": (start - frame.at) * 1000, "tcp_ms": (finished - start) * 1000,
                       "capture_response_ms": (finished - frame.at) * 1000}
            abandoned = exchange.epoch != epoch or exchange.state != "running"
            if failure:
                exchange.metrics["failed"] += 1
                exchange.api = {"status": "recovering", "detail": failure}
            if abandoned:
                exchange.metrics["abandoned"] += 1
            outcome = "failed" if failure else "abandoned" if abandoned else "accepted"
            event = {"frame": frame.metadata(), "metadata": metadata, "outcome": outcome, **timings}
            if failure:
                event["detail"] = failure
                if exchange.pending:
                    exchange.metrics["pending_discarded"] += 1
                exchange.pending = None
            if result is not None:
                exchange.metrics["completed"] += 1
                event["stale"] = result["timing"]["stale_for_fusion"]
                event["track_count"] = sum(row["track_id"] is not None for row in result["detections"])
            if outcome == "accepted":
                exchange.metrics["accepted"] += 1
                exchange.metrics["stale"] += int(event["stale"])
                row = {"frame": frame.metadata(), "request": metadata, "response": result, "model": model, **timings}
                exchange.archive(frame, row, len(frame.jpeg) + len(json.dumps(row, ensure_ascii=False).encode()))
            exchange.timeline.append(event)
        if failure or abandoned:
            model = episode = None
            next_probe = time.monotonic() + .5
