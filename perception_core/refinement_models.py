"""Independent model adapters for the M2-R perception profile."""
import math
import time
from pathlib import Path

import numpy as np
import torch
import torchvision
from PIL import Image
from torchvision.ops import batched_nms

from perception_core.detectors import (COCO_CLASSES, CenterSign, Resize, bounded_box,
                                       decode_sign, sign_inputs)

FRCNN_PATH = Path("datasets/downloads/m2r/fasterrcnn_mobilenet_v3_large_fpn-fb6a3cc7.pth")
FRCNN_ID = "torchvision-fasterrcnn-mobilenetv3-large-fpn-coco-v1"


def tile_geometry(image_size):
    width, height = image_size
    tile = min(width, max(round(width * .56), 1))
    return [(0, 0, tile, height), (width - tile, 0, width, height)] if tile < width else [(0, 0, width, height)]


def resize_image(image, size):
    width, height = image.size
    out_w, out_h = size
    scale = min(out_w / width, out_h / height)
    w, h = max(1, round(width * scale)), max(1, round(height * scale))
    mapping = Resize(w / width, h / height, (out_w - w) // 2, (out_h - h) // 2)
    canvas = Image.new("RGB", size, (114, 114, 114))
    canvas.paste(image.convert("RGB").resize((w, h), Image.Resampling.BILINEAR), (mapping.left, mapping.top))
    return canvas, mapping


def center_proposals(model, image, size, category, model_id, device, tiles=False, nms=.45):
    windows = tile_geometry(image.size) if tiles else [(0, 0, *image.size)]
    prepared = [(window, *resize_image(image.crop(window), size)) for window in windows]
    centers, boxes = model(sign_inputs([entry[1] for entry in prepared], device))
    proposals = []
    for i, (window, _, mapping) in enumerate(prepared):
        left, top, right, bottom = window
        for pred in decode_sign(centers[i], boxes[i], mapping, (right - left, bottom - top), floor=.003):
            x, y, xx, yy = pred["xyxy"]
            # An overlap covers the interior seam. Avoid censored predictions
            # within two pixels of an artificial edge.
            if tiles and ((left and x <= 2) or (right < image.width and xx >= right-left-2)):
                continue
            proposals.append({"xyxy": [x + left, y + top, xx + left, yy + top],
                              "class": category, "score": pred["score"], "model": model_id})
    if not proposals:
        return []
    xyxy = torch.tensor([item["xyxy"] for item in proposals], dtype=torch.float32)
    scores = torch.tensor([item["score"] for item in proposals], dtype=torch.float32)
    keep = torchvision.ops.nms(xyxy, scores, nms)[:100].tolist()
    return [proposals[i] for i in keep]


class CenterDetector:
    def __init__(self, path, device, category):
        artifact = torch.load(path, map_location="cpu", weights_only=True)
        if artifact["category"] != category or artifact["model_id"] not in {"center-sign-r2a", "center-sign-r2b",
                                                                            "center-light-r3a"}:
            raise ValueError("Unexpected M2-R center checkpoint")
        self.model = CenterSign()
        if not all(value.isfinite().all().item() for value in artifact["state_dict"].values()):
            raise ValueError("Invalid center weights")
        self.model.load_state_dict(artifact["state_dict"])
        self.model.to(device, memory_format=torch.channels_last).eval()
        self.model_id, self.size, self.category = artifact["model_id"], tuple(artifact["wh"]), category
        self.tiles, self.device = artifact["tiles"], device

    @torch.inference_mode()
    def detect(self, image):
        return center_proposals(self.model, image, self.size, self.category, self.model_id, self.device, self.tiles)


class FasterDetector:
    def __init__(self, path, device):
        self.device = device
        self.model = torchvision.models.detection.fasterrcnn_mobilenet_v3_large_fpn(
            weights=None, weights_backbone=None, box_score_thresh=.005, box_detections_per_img=200)
        self.model.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"), strict=True)
        self.model.to(device).eval()

    @torch.inference_mode()
    def detect(self, image):
        x = torch.from_numpy(np.array(image.convert("RGB"))).to(self.device).permute(2, 0, 1).float().div_(255)
        pred, = self.model([x])
        return traffic_predictions(pred, image.size, FRCNN_ID)


def traffic_predictions(result, size, model_id, class_ids=COCO_CLASSES):
    rows = []
    for box, label, score in zip(*(result[key].tolist() for key in ("boxes", "labels", "scores"))):
        if label in class_ids and (box := bounded_box(box, *size)) is not None:
            rows.append({"xyxy": box, "class": class_ids[label], "score": score, "model": model_id})
    return rows


def faster_mode(detector, runtime=False):
    head = detector.model.roi_heads
    head.score_thresh = .12 if runtime else .005
    head.detections_per_img = 100 if runtime else 200


@torch.inference_mode()
def profile_ssd(detector, image, optimized=False):
    """Time exact SSD stages or an explicit traffic-only operating variant."""
    model, device = detector.model, detector.device
    parts = {}

    def stage(name, fn):
        if device == "cuda":
            torch.cuda.synchronize()
        start = time.perf_counter()
        result = fn()
        if device == "cuda":
            torch.cuda.synchronize()
        parts[name] = (time.perf_counter() - start) * 1000
        return result

    rgb = stage("preprocess_cpu", lambda: torch.from_numpy(np.array(image.convert("RGB"))).permute(2, 0, 1))
    tensor = stage("h2d_and_scale", lambda: rgb.to(device).float().div_(255))
    batch, _ = stage("resize_normalize", lambda: model.transform([tensor], None))

    def forward():
        raw = model.backbone(batch.tensors)
        features = list(raw.values())
        return model.head(features), model.anchor_generator(batch, features)

    head, anchors = stage("backbone_head_anchors", forward)
    # Keep normalization across all 91 COCO logits; suppress the excluded
    # categories only for postprocess. Retain M2 score floor in reference mode.
    if optimized:
        class Adjustable:
            score_thresh = .08
            topk_candidates = 120
            nms_thresh = model.nms_thresh
            detections_per_img = 100
            box_coder = model.box_coder

        from torchvision.ops import boxes as box_ops

        def traffic_postprocess():
            boxes = model.box_coder.decode_single(head["bbox_regression"][0], anchors[0])
            boxes = box_ops.clip_boxes_to_image(boxes, batch.image_sizes[0])
            scores = head["cls_logits"][0].softmax(-1)
            found_boxes, found_scores, found_labels = [], [], []
            for label in COCO_CLASSES:
                score = scores[:, label]
                chosen = torch.where(score > Adjustable.score_thresh)[0]
                top = score[chosen].topk(min(Adjustable.topk_candidates, len(chosen)))
                found_boxes.append(boxes[chosen[top.indices]])
                found_scores.append(top.values)
                found_labels.append(torch.full_like(top.indices, label))
            boxes, scores, labels = map(torch.cat, (found_boxes, found_scores, found_labels))
            keep = batched_nms(boxes, scores, labels, Adjustable.nms_thresh)[:Adjustable.detections_per_img]
            return [{"boxes": boxes[keep], "scores": scores[keep], "labels": labels[keep]}]

        post = traffic_postprocess
    else:
        post = lambda: model.postprocess_detections(head, anchors, batch.image_sizes)
    output = stage("decode_nms", post)
    output = stage("rescale", lambda: model.transform.postprocess(output, batch.image_sizes, [(image.height, image.width)]))
    rows = stage("host_results_and_filter", lambda: traffic_predictions(output[0], image.size,
                                                                        "ssdlite-operating" if optimized else
                                                                        "torchvision-ssdlite320-coco-v1"))
    return rows, parts
