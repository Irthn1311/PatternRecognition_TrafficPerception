"""Frozen refined profile, distinct from the exact M2 reference engine."""
import time
from pathlib import Path
from threading import Lock

import torch

from perception_core.contracts import Detection, DetectionResult
from perception_core.detectors import CocoDetector, SignDetector, pixel_box
from perception_core.full_frame import FullFrame, merged_boxes
from perception_core.light import LightModel
from perception_core.refinement_models import CenterDetector, FasterDetector, faster_mode, profile_ssd
from perception_core.sign_m1 import load_m1
from project3_ml.gtsrb import sha256

ROI_LIMITS = {"traffic_sign": 16, "traffic_light": 16}
MAX_FRAME_DETECTIONS = 100


class OptimizedSSD(CocoDetector):
    def detect(self, image):
        return profile_ssd(self, image, optimized=True)[0]


def budget(candidates):
    # Reserve class-specific ROIs before filling the total box budget.
    selected = set()
    counts = {}
    for family, limit in ROI_LIMITS.items():
        indices = [i for i, row in enumerate(candidates) if row["class"] == family]
        selected.update(indices[:limit])
        counts[family] = {"roi_candidates": len(indices), "classified": len(indices[:limit]),
                          "roi_cap": limit, "roi_cap_skipped": len(indices[limit:])}
    kept = selected | set([i for i in range(len(candidates)) if i not in selected]
                         [:MAX_FRAME_DETECTIONS-len(selected)])
    return kept, selected, counts


class RefinedFrame(FullFrame):
    def __init__(self, config, sign, sign_stats, light, device):
        def artifact(key):
            item = config["models"][key]
            path = Path(item["path"])
            if sha256(path) != item["sha256"]:
                raise ValueError(f"M2-R checkpoint mismatch: {key}")
            return path

        general = config["general"]
        if general.startswith("faster"):
            self.d0 = FasterDetector(artifact("general"), device)
            faster_mode(self.d0, general == "faster_runtime")
        elif general == "ssd_optimized":
            self.d0 = OptimizedSSD(artifact("general"), device)
        elif general == "ssd_exact":
            self.d0 = CocoDetector(artifact("general"), device)
        else:
            raise ValueError("Unknown general detector")
        self.d1 = (SignDetector(artifact("sign_detector"), device) if config["sign_detector"] == "m2_d1"
                   else CenterDetector(artifact("sign_detector"), device, "traffic_sign"))
        self.lights = (CenterDetector(artifact("light_detector"), device, "traffic_light")
                       if "light_detector" in config["models"] else None)
        self.sign, self.sign_stats, self.light = sign, sign_stats, light
        self.thresholds, self.device = config["thresholds"], device
        self.model_versions = tuple(config["model_versions"])
        self.lock = Lock()

    @torch.inference_mode()
    def analyze_with_stats(self, image, identity):
        with self.lock:
            started = time.perf_counter()
            elapsed = {}

            def stage(name, fn):
                begin = time.perf_counter()
                result = fn()
                elapsed[name] = (time.perf_counter() - begin) * 1000
                return result

            general = stage("general", lambda: self.d0.detect(image))
            signs = stage("sign_detector", lambda: self.d1.detect(image))
            if self.lights is not None:
                general = [x for x in general if x["class"] != "traffic_light"]
                general += stage("light_detector", lambda: self.lights.detect(image))
            candidates = merged_boxes(general, signs, self.thresholds, cap=10_000)
            pairs = [(candidate, box) for candidate in candidates
                     if (box := pixel_box(candidate["xyxy"], *image.size)) is not None]
            kept, classify, counts = budget([p[0] for p in pairs])
            resolved = {}
            for family, classifier in (("traffic_sign", self.sign_classifications),
                                       ("traffic_light", self.light.classify)):
                indices = sorted(i for i in classify if pairs[i][0]["class"] == family)
                if indices:
                    labels = stage(f"{family}_classification",
                                   lambda: classifier([image.crop(pairs[i][1]) for i in indices]))
                    resolved.update(zip(indices, labels))
            rows, skips = [], []
            for i in sorted(kept):
                item, box = pairs[i]
                fine = resolved.get(i, {})
                rows.append(Detection(bbox_xyxy_px=box, coarse_class=item["class"],
                                      detector_score=item["score"], model_id=item["model"],
                                      classifier_status=fine.get("status", "not_run"),
                                      classifier_label=fine.get("label"), classifier_score=fine.get("score")))
                if item["class"] in ROI_LIMITS and i not in classify:
                    skips.append({"detection_index": len(rows)-1, "reason": "family_roi_cap"})
            if self.device == "cuda":
                torch.cuda.synchronize()
            return DetectionResult(frame=identity, width=image.width, height=image.height,
                                   model_versions=self.model_versions, latency_ms=(time.perf_counter()-started)*1000,
                                   detections=tuple(rows), status="ok"), {
                "roi": counts, "classification_skips": skips, "candidate_boxes": len(pairs),
                "box_cap_dropped": len(pairs)-len(kept), "component_latency_ms": elapsed,
            }

    def analyze(self, image, identity):
        return self.analyze_with_stats(image, identity)[0]


def build_refined(config, device, sign=None, sign_stats=None):
    if config.get("profile") != "m2r" or config.get("precision") != "FP32":
        raise ValueError("Invalid M2-R registry")
    paths = {}
    for key, row in config["models"].items():
        path = Path(row["path"])
        if sha256(path) != row["sha256"]:
            raise ValueError(f"M2-R model hash mismatch: {key}")
        paths[key] = path
    if sign is None:
        sign, artifact = load_m1(paths["sign"])
        sign_stats = artifact["preprocess"]["stats"]
    sign.to(device).eval()
    light = LightModel(paths["light"], device)
    return RefinedFrame(config, sign, sign_stats, light, device)
