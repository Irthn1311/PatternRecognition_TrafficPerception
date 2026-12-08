"""Full-frame perception with separate detector and classifier scores."""
import time
from threading import Lock

import torch

from perception_core.contracts import Detection, DetectionResult, FrameIdentity
from perception_core.detectors import D0_ID, D1_ID, CocoDetector, SignDetector, iou, pixel_box
from perception_core.light import MODEL_ID as LIGHT_ID
from perception_core.sign import normalize, pixels
from perception_core.sign_m1 import MODEL_VERSION
from project3_ml.gtsrb import LABELS

MAX_DETECTIONS = 100
MAX_ROIS = 32


def merged_boxes(coco, signs, thresholds, cap=MAX_DETECTIONS):
    rows = [row for row in signs if row["score"] >= thresholds["traffic_sign"]]
    for row in coco:
        category = row["class"]
        if row["score"] < thresholds[category]:
            continue
        if category == "stop_sign":
            if any(iou(row["xyxy"], sign["xyxy"]) >= .5 for sign in rows if sign["class"] == "traffic_sign"):
                continue
            rows.append({**row, "class": "traffic_sign"})
        else:
            rows.append(row)
    return sorted(rows, key=lambda item: -item["score"])[:cap]


class FullFrame:
    def __init__(self, d0_path, d1_path, light, sign, sign_stats, thresholds, device):
        self.d0 = CocoDetector(d0_path, device)
        self.d1 = SignDetector(d1_path, device)
        self.light, self.sign, self.sign_stats = light, sign, sign_stats
        self.thresholds = thresholds
        self.device = device
        self.lock = Lock()

    @torch.inference_mode()
    def sign_classifications(self, images):
        device = next(self.sign.parameters()).device
        batch = torch.stack([normalize(pixels(image), self.sign_stats) for image in images]).to(device)
        probs, ids = self.sign(batch).softmax(1).max(1)
        result = []
        for score, i in zip(probs.tolist(), ids.tolist()):
            accepted = score >= self.thresholds["fine_sign"]
            result.append({"status": "known" if accepted else "rejected",
                           "label": LABELS[i] if accepted else None, "score": score})
        return result

    @torch.inference_mode()
    def analyze(self, image, identity: FrameIdentity):
        with self.lock:
            started = time.perf_counter()
            raw = merged_boxes(self.d0.detect(image), self.d1.detect(image), self.thresholds)
            rows = [(row, box) for row in raw if (box := pixel_box(row["xyxy"], *image.size)) is not None]
            classified = {}
            for category, classifier in (("traffic_sign", self.sign_classifications), ("traffic_light", self.light.classify)):
                indices = [i for i, (row, _) in enumerate(rows[:MAX_ROIS]) if row["class"] == category]
                if indices:
                    outputs = classifier([image.crop(rows[i][1]) for i in indices])
                    classified.update(zip(indices, outputs))
            detections = []
            for i, (row, box) in enumerate(rows):
                final = classified.get(i, {})
                detections.append(Detection(bbox_xyxy_px=box, coarse_class=row["class"],
                                            detector_score=row["score"], model_id=row["model"],
                                            classifier_label=final.get("label"), classifier_score=final.get("score"),
                                            classifier_status=final.get("status", "not_run")))
            if self.device == "cuda":
                torch.cuda.synchronize()
            return DetectionResult(frame=identity, width=image.width, height=image.height,
                                   model_versions=(D0_ID, D1_ID, MODEL_VERSION, LIGHT_ID),
                                   latency_ms=(time.perf_counter() - started) * 1000,
                                   detections=tuple(detections), status="ok")
