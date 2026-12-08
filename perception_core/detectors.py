"""Fixed COCO SSDLite and a lightweight stride-four generic sign detector."""
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torchvision
from PIL import Image
from torch import nn
from torch.nn import functional as F

D0_PATH = Path("datasets/downloads/m2/ssdlite320_mobilenet_v3_large_coco-a79551df.pth")
D1_PATH = Path("checkpoints/m2/d1.pt")
MOBILE_INIT = Path("datasets/downloads/m2/mobilenet_v3_small-047dcff4.pth")
COCO_CLASSES = {1: "person", 2: "bicycle", 3: "car", 4: "motorcycle", 6: "bus",
                8: "truck", 10: "traffic_light", 13: "stop_sign"}
D0_ID = "torchvision-ssdlite320-coco-v1"
D1_ID = "mobilenet-v3-small-center-sign-m2-v1"
WIDTH, HEIGHT, STRIDE = 640, 384, 4


@dataclass(frozen=True)
class Resize:
    sx: float
    sy: float
    left: int
    top: int

    def forward(self, box):
        x1, y1, x2, y2 = box
        return (x1 * self.sx + self.left, y1 * self.sy + self.top,
                x2 * self.sx + self.left, y2 * self.sy + self.top)

    def inverse(self, box):
        x1, y1, x2, y2 = box
        return ((x1 - self.left) / self.sx, (y1 - self.top) / self.sy,
                (x2 - self.left) / self.sx, (y2 - self.top) / self.sy)


def letterbox(image):
    w, h = image.size
    scale = min(WIDTH / w, HEIGHT / h)
    nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
    transform = Resize(nw / w, nh / h, (WIDTH - nw) // 2, (HEIGHT - nh) // 2)
    canvas = Image.new("RGB", (WIDTH, HEIGHT), (114, 114, 114))
    canvas.paste(image.convert("RGB").resize((nw, nh), Image.Resampling.BILINEAR),
                 (transform.left, transform.top))
    return canvas, transform


def bounded_box(box, width, height):
    if not all(math.isfinite(value) for value in box):
        return None
    x1, y1, x2, y2 = box
    clipped = [max(0., x1), max(0., y1), min(width, x2), min(height, y2)]
    return clipped if clipped[0] < clipped[2] and clipped[1] < clipped[3] else None


def pixel_box(box, width, height):
    if (clipped := bounded_box(box, width, height)) is None:
        return None
    x1, y1, x2, y2 = clipped
    return math.floor(x1), math.floor(y1), math.ceil(x2), math.ceil(y2)


def iou(a, b):
    x, y, xx, yy = a
    u, v, uu, vv = b
    overlap = max(0., min(xx, uu) - max(x, u)) * max(0., min(yy, vv) - max(y, v))
    union = (xx - x) * (yy - y) + (uu - u) * (vv - v) - overlap
    return overlap / union if union > 0 else 0.


class CocoDetector:
    def __init__(self, path, device):
        self.device = device
        self.model = torchvision.models.detection.ssdlite320_mobilenet_v3_large(
            weights=None, weights_backbone=None, score_thresh=.001, nms_thresh=.55, detections_per_img=200)
        artifact = torch.load(path, map_location="cpu", weights_only=True)
        self.model.load_state_dict(artifact, strict=True)
        self.model.to(device).eval()

    @torch.inference_mode()
    def detect(self, image):
        x = torch.from_numpy(np.array(image.convert("RGB"))).to(self.device).permute(2, 0, 1).float().div_(255)
        result, = self.model([x])
        rows = []
        for box, label, score in zip(*(result[key].tolist() for key in ("boxes", "labels", "scores"))):
            if label in COCO_CLASSES and (clipped := bounded_box(box, *image.size)) is not None:
                rows.append({"xyxy": clipped, "class": COCO_CLASSES[label], "score": score, "model": D0_ID})
        return rows


class CenterSign(nn.Module):
    def __init__(self, pretrained=None):
        super().__init__()
        network = torchvision.models.mobilenet_v3_small(weights=None)
        if pretrained is not None:
            network.load_state_dict(torch.load(pretrained, weights_only=True, map_location="cpu"), strict=True)
        layers = list(network.features.children())
        self.stage4 = nn.Sequential(*layers[:2])
        self.stage8 = nn.Sequential(*layers[2:4])
        self.stage16 = nn.Sequential(*layers[4:9])
        self.projections = nn.ModuleList(nn.Conv2d(in_ch, 32, 1) for in_ch in (16, 24, 48))
        self.head = nn.Sequential(nn.Conv2d(32, 32, 3, padding=1, bias=False), nn.BatchNorm2d(32), nn.ReLU())
        self.center = nn.Conv2d(32, 1, 1)
        self.box = nn.Conv2d(32, 4, 1)
        nn.init.constant_(self.center.bias, -2.19)
        with torch.no_grad():
            self.box.bias[:2].fill_(math.log(6))

    def forward(self, x):
        a = self.stage4(x)
        b = self.stage8(a)
        c = self.stage16(b)
        p, q, r = (layer(item) for layer, item in zip(self.projections, (a, b, c)))
        size = p.shape[-2:]
        combined = self.head(p + F.interpolate(q, size, mode="nearest") + F.interpolate(r, size, mode="nearest"))
        return self.center(combined)[:, 0], self.box(combined)


def sign_inputs(batch, device):
    x = torch.as_tensor(np.array(batch), device=device).permute(0, 3, 1, 2).float().div_(255)
    mean = x.new_tensor([.485, .456, .406])[None, :, None, None]
    std = x.new_tensor([.229, .224, .225])[None, :, None, None]
    return ((x - mean) / std).contiguous(memory_format=torch.channels_last)


def decode_sign(logits, regression, transform, dimensions, floor=.01):
    probs = logits.float().sigmoid()
    keep = probs == F.max_pool2d(probs[None, None], 3, 1, 1)[0, 0]
    scores, indices = (probs * keep).flatten().topk(120)
    h, w = probs.shape
    rows = []
    for score, index, values in zip(scores.tolist(), indices.tolist(),
                                   regression.reshape(4, h * w)[:, indices].T.float().tolist()):
        if score < floor:
            continue
        y, x = divmod(index, w)
        bw, bh = (math.exp(min(5., max(-2., size))) * STRIDE for size in values[:2])
        ox, oy = (1 / (1 + math.exp(-min(20., max(-20., value)))) for value in values[2:])
        cx, cy = (x + ox) * STRIDE, (y + oy) * STRIDE
        bound = bounded_box(transform.inverse((cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2)), *dimensions)
        if bound is not None:
            rows.append({"xyxy": bound, "class": "traffic_sign", "score": score, "model": D1_ID})
    picked = []
    for row in rows:
        if all(iou(row["xyxy"], other["xyxy"]) < .45 for other in picked):
            picked.append(row)
        if len(picked) == 60:
            break
    return picked


class SignDetector:
    def __init__(self, path, device):
        self.device = device
        artifact = torch.load(path, weights_only=True, map_location="cpu")
        if artifact["model_id"] != D1_ID or artifact["input_wh"] != [WIDTH, HEIGHT]:
            raise ValueError("Incompatible D1 detector")
        self.model = CenterSign()
        if not all(value.isfinite().all().item() for value in artifact["state_dict"].values()):
            raise ValueError("Non-finite D1 weights")
        self.model.load_state_dict(artifact["state_dict"], strict=True)
        self.model.to(device, memory_format=torch.channels_last).eval()

    @torch.inference_mode()
    def detect(self, image):
        resized, transform = letterbox(image)
        center, regression = self.model(sign_inputs([resized], self.device))
        return decode_sign(center[0], regression[0], transform, image.size)
