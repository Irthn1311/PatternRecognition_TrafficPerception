"""Image ROI inference with explicit model readiness."""
import io
import os
import pickle
from contextlib import asynccontextmanager
from pathlib import Path
from uuid import uuid4

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from PIL import Image, ImageOps, UnidentifiedImageError

from perception_core.sign import MODEL_ID, SIZE, load_sign, predict_sign
from perception_core.sign_m1 import MODEL_VERSION, load_m1
from project1_api.traffic import SUPPORTED_PROFILES, load_traffic, register_traffic
from project1_api.demo import register_demo
from project3_ml.gtsrb import LABELS, sha256

MAX_BYTES = 5 * 1024 * 1024
MAX_PIXELS = 4_000_000
FORMATS = {"JPEG", "PNG", "WEBP"}


def decode_image(data):
    try:
        with Image.open(io.BytesIO(data)) as image:
            if image.format not in FORMATS or image.width * image.height > MAX_PIXELS:
                raise HTTPException(422, "Use JPEG, PNG or WebP up to 4 megapixels")
            if getattr(image, "is_animated", False):
                raise HTTPException(422, "Upload one still image")
            return ImageOps.exif_transpose(image).convert("RGB")
    except (OSError, UnidentifiedImageError, Image.DecompressionBombError) as exc:
        raise HTTPException(422, "Image cannot be decoded") from exc


def create_app(checkpoint: Path | None = None, *, allow_m0: bool = False,
               execution_policy: str | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app):
        app.state.instance_id = uuid4().hex
        selected_policy = execution_policy
        if selected_policy is None:
            selected_policy = os.environ.get("TRAFFIC_M2F_EXECUTION", "fp32")
            if selected_policy not in {"fp32", "fp32-lookup"}:
                raise ValueError("Use fp32 or fp32-lookup in TRAFFIC_M2F_EXECUTION")
            if selected_policy == "fp32-lookup" and (
                    os.environ.get("TRAFFIC_PERCEPTION_PROFILE") != "m2f"
                    or os.environ.get("TRAFFIC_M2_DEVICE", "cpu") != "cuda"):
                raise ValueError("fp32-lookup requires the M2-F CUDA profile")
        app.state.execution_policy = selected_policy
        artifact = checkpoint or Path(os.environ.get("TRAFFIC_SIGN_CHECKPOINT", "checkpoints/m1/sign.pt"))
        app.state.bundle = None
        app.state.model_status = {"model_id": MODEL_VERSION, "status": "missing", "sha256": None,
                                  "labels": LABELS, "preprocess": {"color": "RGB", "size": [SIZE, SIZE],
                                                                   "resize": "bilinear", "roi": "provided"}}
        try:
            if allow_m0 and checkpoint is not None:
                model, stats = load_sign(artifact)
                app.state.model_status.update(model_id=MODEL_ID, architecture_id="signcnn-v1")
            else:
                model, metadata = load_m1(artifact)
                stats = metadata["preprocess"]["stats"]
                app.state.model_status.update(architecture_id=metadata["architecture_id"],
                                              experiment=metadata["experiment"], seed=metadata["seed"])
            app.state.model_status.update(status="ready", sha256=sha256(artifact))
            app.state.model_status["preprocess"]["normalization"] = stats
            app.state.bundle = (model, stats)
        except FileNotFoundError:
            pass
        except (OSError, KeyError, TypeError, ValueError, AttributeError, RuntimeError,
                EOFError, pickle.UnpicklingError):
            app.state.model_status.update(status="invalid")
        load_traffic(app)
        yield

    app = FastAPI(title="TrafficPerception", lifespan=lifespan)

    @app.get("/health")
    def health():
        return {"status": "ok"}

    @app.get("/ready")
    def readiness():
        models = {
            "sign": app.state.model_status.get("status"),
            "light": app.state.traffic_status["light"].get("status"),
            "full_frame": app.state.traffic_status["full_frame"].get("status"),
        }
        if not all(status == "ready" for status in models.values()):
            raise HTTPException(503, {"status": "not_ready", "models": models})
        return {"status": "ready", "models": models}

    @app.get("/models")
    def models():
        return {"instance_id": app.state.instance_id, "supported_profiles": SUPPORTED_PROFILES,
                "sign": app.state.model_status, **app.state.traffic_status}

    @app.post("/predict/sign")
    def predict(file: UploadFile = File(...), top_k: int = Query(5, ge=1, le=len(LABELS))):
        bundle = app.state.bundle
        if bundle is None:
            raise HTTPException(503, "Sign model is unavailable")
        data = file.file.read(MAX_BYTES + 1)
        if len(data) > MAX_BYTES:
            raise HTTPException(413, "Upload exceeds 5 MiB")
        image = decode_image(data)
        return {"model_id": app.state.model_status["model_id"], "sha256": app.state.model_status["sha256"],
                "predictions": predict_sign(*bundle, image, top_k)}

    register_traffic(app, decode_image, MAX_BYTES)
    register_demo(app)
    return app


app = create_app()
