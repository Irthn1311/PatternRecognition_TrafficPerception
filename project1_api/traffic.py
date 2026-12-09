"""Stateless images and bounded episode/source-scoped frame inference."""
import json
import math
import os
import pickle
import time
from collections import OrderedDict
from pathlib import Path
from threading import BoundedSemaphore, Lock
from typing import Annotated, Literal
from uuid import uuid4

from fastapi import File, Form, HTTPException, Request, UploadFile
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator
from starlette.concurrency import run_in_threadpool

from perception_core.contracts import FrameIdentity
from project1_api.final_model import FREEZE, FREEZE_SHA256, read_approved_freeze
from project3_ml.gtsrb import sha256

SUPPORTED_PROFILES = ("m2", "m2r", "m2h", "m2f")


class FrameMeta(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    episode_id: Annotated[str, Field(min_length=1, max_length=128)]
    source: Annotated[str, Field(min_length=1, max_length=128)]
    frame_id: Annotated[int, Field(ge=0)]
    reset: bool = False
    strict_session: bool = False
    source_timestamp_s: Annotated[float, Field(ge=0, allow_inf_nan=False)] | None = None
    source_fps: Annotated[float, Field(gt=0, le=1000, allow_inf_nan=False)] | None = None
    clock_domain: Literal["media", "host_monotonic"] | None = None

    @model_validator(mode="after")
    def timing(self):
        if self.strict_session and (self.reset != (self.frame_id == 0)):
            raise ValueError("A strict episode starts at frame 0 with reset=true")
        if self.source_fps is not None:
            if self.clock_domain != "media" or self.source_timestamp_s is not None:
                raise ValueError("Frame rate is an alternative to an explicit media timestamp")
        if self.source_timestamp_s is not None and self.clock_domain is None:
            raise ValueError("Timestamp requires its clock domain")
        if self.clock_domain is not None and self.source_timestamp_s is None and self.source_fps is None:
            raise ValueError("Clock domain requires a timestamp or media frame rate")
        return self


class Sessions:
    def __init__(self, capacity=24, ttl=120., refined=False, clock=time.monotonic):
        self.capacity, self.ttl = capacity, ttl
        self.values = OrderedDict()
        self.lock = Lock()
        self.refined = refined
        self.clock = clock

    def _current(self, identity, reset, domain, strict, now):
        for key in [k for k, (_, updated, _, _) in self.values.items() if now - updated > self.ttl]:
            del self.values[key]
        current = self.values.get((identity.episode_id, identity.source))
        if strict:
            if reset and current is not None:
                raise ValueError("Strict episode already exists. Start a new episode.")
            if not reset and (current is None or not current[3]):
                raise ValueError("Tracking session expired or unavailable. Start a new episode.")
        if current and not reset and current[2] != domain:
            raise ValueError("Session clock domain changed. Start a new episode or reset.")
        return current

    def check(self, identity, reset, domain):
        with self.lock:
            current = self._current(identity, reset, domain, True, self.clock())
            return current[0] if current else None

    def apply(self, identity, detections, reset=False, domain="server_receive", *, strict=False, expected=None):
        from perception_core.tracking import Tracker

        key = (identity.episode_id, identity.source)
        with self.lock:
            now = self.clock()
            current = self._current(identity, reset, domain, strict, now)
            if strict and not reset and current[0] is not expected:
                raise ValueError("Tracking session changed during inference. Start a new episode.")
            tracker = Tracker(allow_id_gaps=self.refined) if current is None or reset else current[0]
            result = tracker.update(identity, detections)
            self.values[key] = (tracker, now, domain, strict or bool(current and not reset and current[3]))
            self.values.move_to_end(key)
            while len(self.values) > self.capacity:
                self.values.popitem(last=False)
            return result


def load_traffic(app):
    app.state.light = None
    app.state.full_frame = None
    profile = os.environ.get("TRAFFIC_PERCEPTION_PROFILE", "m2")
    app.state.sessions = Sessions(refined=profile in {"m2r", "m2h", "m2f"})
    app.state.admission = BoundedSemaphore(4)
    status = {"light": {"status": "missing"},
              "full_frame": {"status": "missing", "profile": profile, "available_categories": []}}
    app.state.traffic_status = status
    if profile == "m2r":
        load_refined(app, status)
        return
    if profile == "m2h":
        load_tpnet(app, status)
        return
    if profile == "m2f":
        load_m2f(app, status)
        return
    if profile != "m2":
        status["full_frame"].update(status="unavailable", profile=profile)
        return
    config_path = Path(os.environ.get("TRAFFIC_M2_FREEZE", "results/m2/freeze.json"))
    if not config_path.exists():
        return
    try:
        import torch
        from perception_core.light import LightModel, MODEL_ID, LIGHT_LABELS

        config = json.loads(config_path.read_text(encoding="utf-8"))
        device = os.environ.get("TRAFFIC_M2_DEVICE", "cpu")
        if device not in {"cpu", "cuda"} or (device == "cuda" and not torch.cuda.is_available()):
            raise ValueError("Requested M2 device is unavailable")

        def verified(key):
            artifact = config["models"][key]
            path = Path(artifact["path"])
            if sha256(path) != artifact["sha256"]:
                raise ValueError(f"{key} artifact hash mismatch")
            return path

        light_path = verified("light")
        app.state.light = LightModel(light_path, device)
        status["light"] = {"status": "ready", "model_id": MODEL_ID, "architecture": "conv-bn-relu-16-32-64",
                           "sha256": sha256(light_path), "labels": LIGHT_LABELS, "threshold": app.state.light.threshold,
                           "preprocess": {"rgb": True, "size_hw": [64, 32], "resize": "PIL bilinear",
                                          "normalization": app.state.light.stats}, "device": device}
        from perception_core.detectors import D0_ID, D1_ID
        from perception_core.full_frame import FullFrame
        if app.state.bundle is None or app.state.model_status["sha256"] != config["models"]["sign"]["sha256"]:
            raise ValueError("Full-frame inference requires the frozen M1 sign checkpoint")
        sign, stats = app.state.bundle
        d0_path, d1_path = verified("d0"), verified("d1")
        sign.to(device)
        app.state.full_frame = FullFrame(d0_path, d1_path, app.state.light, sign, stats, config["thresholds"], device)
        status["full_frame"] = {
            "status": "ready", "device": device, "available_categories": config["full_frame_categories"],
            "profile": "m2",
            "detectors": {"d0": {"model_id": D0_ID, "sha256": sha256(d0_path), "input_wh": [320, 320]},
                          "d1": {"model_id": D1_ID, "sha256": sha256(d1_path), "input_wh": [640, 384]}},
            "thresholds": config["thresholds"],
        }
    except (ImportError, OSError, ValueError, TypeError, RuntimeError, KeyError, AttributeError,
            EOFError, pickle.UnpicklingError):
        if app.state.light is None:
            status["light"]["status"] = "unavailable"
        status["full_frame"]["status"] = "unavailable"


def load_refined(app, status):
    status["full_frame"]["profile"] = "m2r"
    path = Path(os.environ.get("TRAFFIC_M2R_FREEZE", "results/m2r/freeze.json"))
    if not path.exists():
        return
    try:
        import torch
        from perception_core.refinement import build_refined
        from perception_core.light import LIGHT_LABELS

        config = json.loads(path.read_text(encoding="utf-8"))
        device = os.environ.get("TRAFFIC_M2_DEVICE", "cpu")
        if device not in {"cpu", "cuda"} or (device == "cuda" and not torch.cuda.is_available()):
            raise ValueError("Requested device unavailable")
        if not app.state.bundle or config["models"]["sign"]["sha256"] != app.state.model_status["sha256"]:
            raise ValueError("Refined profile requires the frozen sign model")
        sign, stats = app.state.bundle
        engine = build_refined(config, device, sign, stats)
        app.state.full_frame, app.state.light = engine, engine.light
        status["light"] = {"status": "ready", "model_id": config["model_versions"][-1],
                           "sha256": config["models"]["light"]["sha256"], "device": device, "labels": LIGHT_LABELS,
                           "preprocess": {"size_hw": [64, 32], "resize": "PIL bilinear",
                                          "normalization": engine.light.stats},
                           "threshold": engine.light.threshold}
        status["full_frame"].update(status="ready", device=device, precision=config["precision"],
                                    available_categories=config["full_frame_categories"], models=config["models"],
                                    model_versions=config["model_versions"], thresholds=config["thresholds"],
                                    transforms=config.get("transforms", {}), roi_caps=config.get("roi_caps", {}))
    except (ImportError, OSError, ValueError, TypeError, RuntimeError, KeyError, AttributeError,
            EOFError, pickle.UnpicklingError):
        status["light"]["status"] = status["full_frame"]["status"] = "unavailable"


def load_tpnet(app, status):
    status["full_frame"]["profile"] = "m2h"
    path = Path(os.environ.get("TRAFFIC_M2H_FREEZE", "results/m2h/freeze.json"))
    if not path.exists():
        return
    config, device = None, None

    def use_light(light):
        status["light"] = {
            "status": "ready", "model_id": config["model_versions"][-1],
            "sha256": config["models"]["light"]["sha256"], "device": device, "labels": LIGHT_LABELS,
            "preprocess": {"size_hw": [64, 32], "resize": "PIL bilinear", "normalization": light.stats},
            "threshold": light.threshold,
        }
        app.state.light = light

    try:
        import torch
        from perception_core.light import LIGHT_LABELS
        from perception_core.tpnet_runtime import build_tpnet_engine

        config = json.loads(path.read_text(encoding="utf-8"))
        device = os.environ.get("TRAFFIC_M2_DEVICE", "cuda" if torch.cuda.is_available() else "cpu")
        if device not in {"cpu", "cuda"} or (device == "cuda" and not torch.cuda.is_available()):
            raise ValueError("Requested device unavailable")
        if not app.state.bundle or config["models"]["sign"]["sha256"] != app.state.model_status["sha256"]:
            raise ValueError("TPNet profile requires the frozen M1 sign model")
        sign, stats = app.state.bundle
        engine = build_tpnet_engine(config, device, sign, stats)
        use_light(engine.light)
        app.state.full_frame = engine
        status["full_frame"].update(
            status="ready", device=device, precision=config["precision"],
            available_categories=config["full_frame_categories"], models=config["models"],
            model_versions=config["model_versions"], thresholds=config["thresholds"],
            roi_caps=config.get("roi_caps", {}), scratch_primary=True,
        )
    except (ImportError, OSError, ValueError, TypeError, RuntimeError, KeyError, AttributeError,
            EOFError, pickle.UnpicklingError):
        status["light"]["status"] = status["full_frame"]["status"] = "unavailable"
        if isinstance(config, dict) and config.get("profile") == "m2h" and device in {"cpu", "cuda"}:
            try:
                from perception_core.light import LightModel

                artifact = config["models"]["light"]
                checkpoint = Path(artifact["path"])
                if sha256(checkpoint) == artifact["sha256"]:
                    use_light(LightModel(checkpoint, device))
            except (ImportError, OSError, ValueError, TypeError, RuntimeError, KeyError, AttributeError,
                    EOFError, pickle.UnpicklingError):
                pass


def load_m2f(app, status):
    frame = status["full_frame"]
    path = Path(os.environ.get("TRAFFIC_M2F_FREEZE", FREEZE))
    try:
        config = read_approved_freeze(path)
    except (OSError, ValueError):
        missing = not path.is_file()
        frame.update(status="missing" if missing else "unavailable",
                     reason="freeze_missing" if missing else "freeze_invalid")
        app.state.model_status.update(status="unavailable", sha256=None)
        app.state.bundle = None
        return
    frame["freeze_sha256"] = FREEZE_SHA256
    if app.state.bundle and app.state.model_status["sha256"] != config["models"]["sign"]["sha256"]:
        app.state.model_status.update(status="invalid", sha256=None)
        app.state.bundle = None
    device = os.environ.get("TRAFFIC_M2_DEVICE", "cuda")
    try:
        import torch
        from perception_core.light import LIGHT_LABELS
        from perception_core.m2f_runtime import LightModelF, build_m2f_engine

        if device not in {"cpu", "cuda"} or (device == "cuda" and not torch.cuda.is_available()):
            frame.update(status="unavailable", reason="device_unavailable")
            status["light"].update(status="unavailable")
            if app.state.bundle:
                app.state.model_status.update(status="unavailable", sha256=None)
                app.state.bundle = None
            return
    except (ImportError, OSError, RuntimeError):
        frame.update(status="unavailable", reason="runtime_unavailable")
        status["light"].update(status="unavailable")
        if app.state.bundle:
            app.state.model_status.update(status="unavailable", sha256=None)
            app.state.bundle = None
        return

    def publish_light(light):
        status["light"] = {
            "status": "ready", "model_id": config["model_versions"][-1],
            "sha256": config["models"]["light"]["sha256"], "device": device, "labels": LIGHT_LABELS,
            "preprocess": {"size_hw": [64, 32], "resize": "PIL bilinear", "normalization": light.stats,
                           "pad_ratio": light.pad_ratio},
            "threshold": light.threshold,
            "per_state_thresholds": light.per_state,
            "per_state_thresholds_by_label": {label: light.per_state[index] for index, label in enumerate(LIGHT_LABELS[:3])},
        }
        app.state.light = light

    load_errors = (OSError, ValueError, TypeError, RuntimeError, KeyError, AttributeError, EOFError, pickle.UnpicklingError)
    if app.state.bundle:
        try:
            app.state.bundle[0].to(device).eval()
            app.state.model_status["device"] = device
        except RuntimeError:
            app.state.model_status.update(status="unavailable", sha256=None)
            app.state.bundle = None
    try:
        if app.state.bundle is None:
            raise ValueError("M2-F requires the verified sign weights")
        sign, stats = app.state.bundle
        engine = build_m2f_engine(config, device, sign, stats)
        from perception_core.m2f_execution import configure

        execution = configure(engine, os.environ.get("TRAFFIC_M2F_EXECUTION", "fp32"))
        publish_light(engine.light)
        app.state.full_frame = engine
        frame.update(
            status="ready", device=device, precision=execution["precision"], execution=execution,
            available_categories=config["full_frame_categories"], models=config["models"],
            model_versions=config["model_versions"], thresholds=config["thresholds"],
            roi_caps=config.get("roi_caps", {}), scratch_primary=True,
        )
    except load_errors:
        frame.update(status="unavailable", reason="checkpoint_or_runtime_unavailable")
        status["light"].update(status="unavailable")
        try:
            artifact = config["models"]["light"]
            checkpoint = Path(artifact["path"])
            if sha256(checkpoint) == artifact["sha256"]:
                publish_light(LightModelF(checkpoint, device))
        except load_errors:
            pass


def register_traffic(app, decode, max_bytes):
    @app.middleware("http")
    async def receive_time(request, call_next):
        request.state.received = time.monotonic()
        instance = app.state.instance_id
        expected = request.headers.get("X-Traffic-Instance")
        if request.method == "POST" and expected is not None and expected != instance:
            from fastapi.responses import JSONResponse

            response = JSONResponse({"detail": "API instance changed."}, status_code=409)
            response.headers["X-Traffic-Error"] = "instance_changed"
        else:
            response = await call_next(request)
        response.headers["X-Traffic-Instance"] = instance
        return response

    async def analyze(engine, request, file, allowed, identity):
        if not app.state.admission.acquire(blocking=False):
            raise HTTPException(503, "Perception inference queue is full", headers={"X-Traffic-Error": "queue_full"})
        try:
            image = await decode_request(request, file, allowed)
            if hasattr(engine, "analyze_with_stats"):
                return await run_in_threadpool(engine.analyze_with_stats, image, identity)
            return await run_in_threadpool(engine.analyze, image, identity), {}
        finally:
            app.state.admission.release()

    async def decode_request(request, file, allowed):
        if set(await request.form()) - allowed:
            raise HTTPException(422, "Unexpected multipart fields")
        payload = await file.read(max_bytes + 1)
        if len(payload) > max_bytes:
            raise HTTPException(413, "Upload exceeds 5 MiB")
        return await run_in_threadpool(decode, payload)

    @app.post("/predict/light")
    async def predict_light(request: Request, file: UploadFile = File(...)):
        light = app.state.light
        if light is None:
            raise HTTPException(503, "Light classifier unavailable")
        image = await decode_request(request, file, {"file"})
        result, = await run_in_threadpool(light.classify, [image])
        return {"prediction": result, "model": app.state.traffic_status["light"]["model_id"],
                "sha256": app.state.traffic_status["light"]["sha256"]}

    @app.post("/analyze/image")
    async def analyze_image(request: Request, file: UploadFile = File(...)):
        engine = app.state.full_frame
        if engine is None:
            raise HTTPException(503, "Full-frame models unavailable")
        identity = FrameIdentity(episode_id=f"one-shot-{uuid4().hex}", frame_id=0,
                                 captured_monotonic_s=request.state.received, source="image")
        result, details = await analyze(engine, request, file, {"file"}, identity)
        return result.model_dump(mode="json") | ({"runtime": details} if details else {})

    @app.post("/analyze/frame")
    async def analyze_frame(request: Request, file: UploadFile = File(...), metadata: str = Form(
        ..., max_length=1024, description="Frame metadata JSON. strict_session=true requires a fresh frame 0/reset and continuous tracking."
    )):
        engine = app.state.full_frame
        if engine is None:
            raise HTTPException(503, "Full-frame models unavailable")
        try:
            meta = FrameMeta.model_validate_json(metadata)
        except ValidationError as exc:
            raise HTTPException(422, "Invalid frame metadata") from exc
        received = request.state.received
        domain = meta.clock_domain or "server_receive"
        source_time = meta.source_timestamp_s
        if meta.source_fps is not None:
            try:
                source_time = meta.frame_id / meta.source_fps
            except OverflowError as exc:
                raise HTTPException(422, "Media timestamp exceeds the supported numeric range") from exc
            if not math.isfinite(source_time):
                raise HTTPException(422, "Media timestamp exceeds the supported numeric range")
        if domain == "host_monotonic" and source_time > received:
            raise HTTPException(422, "Capture time is ahead of the receiver's host clock")
        stamp = received if source_time is None else source_time
        identity = FrameIdentity(episode_id=meta.episode_id, source=meta.source, frame_id=meta.frame_id,
                                 captured_monotonic_s=stamp if domain == "host_monotonic" else received)
        source_identity = identity.model_copy(update={"captured_monotonic_s": stamp})
        try:
            expected = app.state.sessions.check(source_identity, meta.reset, domain) if meta.strict_session else None
        except ValueError as exc:
            raise HTTPException(409, str(exc), headers={"X-Traffic-Error": "tracking_conflict"}) from exc
        result, details = await analyze(engine, request, file, {"file", "metadata"}, identity)
        finished = time.monotonic()
        age = finished - source_time if domain == "host_monotonic" else None
        stale = age is not None and age > .35
        try:
            detections, temporal = app.state.sessions.apply(source_identity, () if stale else result.detections,
                                                             meta.reset, domain, strict=meta.strict_session,
                                                             expected=expected)
        except ValueError as exc:
            raise HTTPException(409, str(exc), headers={"X-Traffic-Error": "tracking_conflict"}) from exc
        payload = result.model_copy(update={"detections": result.detections if stale else detections}).model_dump(mode="json")
        payload.update(temporal=temporal, timing={"clock_domain": domain, "source_timestamp_s": source_time,
                                                "server_received_monotonic_s": received,
                                                "server_processed_monotonic_s": finished,
                                                "capture_age_s": age, "stale_for_fusion": stale})
        if details:
            payload["runtime"] = details
        return payload
