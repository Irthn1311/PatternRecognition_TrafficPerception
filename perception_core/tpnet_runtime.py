"""Own TPNet full-frame runtime adapter and registry for profile `m2h` (TASK-03H).

Loads strictly verified own-trained TPNet checkpoints (weights_only=True, SHA-256 checked,
scratch provenance verified) together with frozen SignCNN E3 seed44 and own LightCNN.
No external pretrained detector fallback.
"""
from pathlib import Path
from threading import Lock
import time

import numpy as np
from PIL import Image
import torch
from torchvision.ops import batched_nms

from perception_core.contracts import Detection, DetectionResult
from perception_core.detectors import pixel_box
from perception_core.full_frame import FullFrame, merged_boxes
from perception_core.light import LightModel
from perception_core.refinement import MAX_FRAME_DETECTIONS, ROI_LIMITS, budget
from perception_core.sign_m1 import load_m1
from project3_ml.gtsrb import sha256
from project3_ml.tpnet.config import COARSE_CLASSES, DEFAULT_NORM, TPNetConfig
from project3_ml.tpnet.geometry import generate_tiles, letterbox_image
from project3_ml.tpnet.model import TPNet, decode_predictions


def _cfg_from_dict(d: dict) -> TPNetConfig:
    return TPNetConfig(
        variant=d["variant"],
        stem_channels=int(d["stem_channels"]),
        stage_channels=tuple(int(x) for x in d["stage_channels"]),
        stage_blocks=tuple(int(x) for x in d["stage_blocks"]),
        fpn_channels=int(d["fpn_channels"]),
        head_depth=int(d["head_depth"]),
        num_classes=int(d["num_classes"]),
        max_gn_groups=int(d["max_gn_groups"]),
        active_levels=tuple(int(x) for x in d["active_levels"]),
        prior_prob=float(d["prior_prob"]),
    )


class TPNetDetectorAdapter:
    """Single TPNet detector checkpoint adapter (full-frame or tiled+full-frame)."""
    def __init__(
        self,
        path: Path,
        device: str,
        *,
        allowed_classes: list[str] | None = None,
        score_floor: float = 0.05,
        nms_thresh: float = 0.45,
        max_det: int = 100,
        tiled: bool = False,
        tile_size: int = 640,
        tile_overlap: float = 0.20,
        include_full_frame: bool = True,
    ):
        artifact = torch.load(path, map_location="cpu", weights_only=True)
        prov = artifact.get("init_provenance", {})
        if prov.get("external_pretrained", True):
            raise ValueError(f"Refusing non-scratch TPNet checkpoint: {path}")
        state = artifact["state_dict"]
        if not all(torch.isfinite(v).all().item() for v in state.values()):
            raise ValueError(f"Non-finite weights in TPNet checkpoint: {path}")

        self.cfg = _cfg_from_dict(artifact["config"])
        self.model = TPNet(self.cfg)
        self.model.load_state_dict(state, strict=True)
        self.device = torch.device(device)
        self.model.to(self.device).eval()

        self.model_id = str(artifact.get("model_id", f"{self.cfg.variant}-tpnet"))
        self.out_wh = tuple(int(x) for x in artifact["out_wh"])
        self.norm = artifact.get("norm_stats", DEFAULT_NORM)
        self.mean = np.asarray(self.norm["mean"], dtype=np.float32).reshape(3, 1, 1)
        self.std = np.asarray(self.norm["std"], dtype=np.float32).reshape(3, 1, 1)

        classes = allowed_classes or list(artifact.get("eval_classes", COARSE_CLASSES))
        self.allowed_classes = classes
        self.allowed_ids = [COARSE_CLASSES.index(c) for c in classes]
        self.score_floor = float(score_floor)
        self.nms_thresh = float(nms_thresh)
        self.max_det = int(max_det)
        self.tiled = bool(tiled)
        self.tile_size = int(tile_size)
        self.tile_overlap = float(tile_overlap)
        self.include_full_frame = bool(include_full_frame)
        self.provenance = prov

    def _prep_pil(self, img: Image.Image):
        canvas, info = letterbox_image(img, self.out_wh)
        arr = (np.asarray(canvas, dtype=np.float32).transpose(2, 0, 1) / 255.0 - self.mean) / self.std
        return torch.from_numpy(arr), info

    @torch.inference_mode()
    def detect(self, image: Image.Image) -> list[dict]:
        rgb = image.convert("RGB")
        orig_w, orig_h = rgb.size
        if not self.tiled:
            tensor, info = self._prep_pil(rgb)
            outs = self.model(tensor.unsqueeze(0).to(self.device))
            pred = decode_predictions(
                outs, [info], score_thresh=self.score_floor, nms_thresh=self.nms_thresh,
                max_det=self.max_det, allowed_classes=self.allowed_ids,
            )[0]
            return [
                {"xyxy": b, "class": COARSE_CLASSES[int(l)], "score": float(s), "model": self.model_id}
                for b, s, l in zip(pred["boxes"].cpu().tolist(), pred["scores"].cpu().tolist(), pred["labels"].cpu().tolist())
            ]

        windows = generate_tiles(orig_w, orig_h, tile_size=self.tile_size, overlap=self.tile_overlap)
        if self.include_full_frame:
            windows = [(0, 0, orig_w, orig_h)] + windows
        tensors, infos = [], []
        for wx1, wy1, wx2, wy2 in windows:
            t, inf = self._prep_pil(rgb.crop((wx1, wy1, wx2, wy2)))
            tensors.append(t)
            infos.append(inf)

        outs = self.model(torch.stack(tensors, dim=0).to(self.device))
        decoded = decode_predictions(
            outs, infos, score_thresh=self.score_floor, nms_thresh=self.nms_thresh,
            max_det=self.max_det, allowed_classes=self.allowed_ids,
        )
        all_b, all_s, all_l = [], [], []
        for (wx1, wy1, wx2, wy2), pred in zip(windows, decoded):
            if pred["boxes"].numel() == 0:
                continue
            boxes = pred["boxes"].clone()
            scores = pred["scores"].clone()
            labels = pred["labels"].clone()
            is_tile = not (wx1 == 0 and wy1 == 0 and wx2 == orig_w and wy2 == orig_h)
            if is_tile:
                keep = torch.ones(len(boxes), dtype=torch.bool, device=boxes.device)
                if wx1 > 0:
                    keep &= boxes[:, 0] > 2.0
                if wx2 < orig_w:
                    keep &= boxes[:, 2] < (wx2 - wx1 - 2.0)
                if wy1 > 0:
                    keep &= boxes[:, 1] > 2.0
                if wy2 < orig_h:
                    keep &= boxes[:, 3] < (wy2 - wy1 - 2.0)
                boxes, scores, labels = boxes[keep], scores[keep], labels[keep]
            if boxes.numel() == 0:
                continue
            boxes[:, [0, 2]] += float(wx1)
            boxes[:, [1, 3]] += float(wy1)
            boxes[:, [0, 2]] = boxes[:, [0, 2]].clamp(0.0, float(orig_w))
            boxes[:, [1, 3]] = boxes[:, [1, 3]].clamp(0.0, float(orig_h))
            all_b.append(boxes)
            all_s.append(scores)
            all_l.append(labels)

        if not all_b:
            return []
        b_cat = torch.cat(all_b, dim=0)
        s_cat = torch.cat(all_s, dim=0)
        l_cat = torch.cat(all_l, dim=0)
        keep = batched_nms(b_cat, s_cat, l_cat, self.nms_thresh)[:self.max_det]
        return [
            {"xyxy": b, "class": COARSE_CLASSES[int(l)], "score": float(s), "model": self.model_id}
            for b, s, l in zip(b_cat[keep].cpu().tolist(), s_cat[keep].cpu().tolist(), l_cat[keep].cpu().tolist())
        ]


class TPNetFullFrame(FullFrame):
    """Composed own-trained perception engine: TPNet General + TPNet Sign + TPNet Light + SignCNN E3 + LightCNN."""
    def __init__(self, config: dict, paths: dict[str, Path], sign, sign_stats, light: LightModel, device: str):
        self.general = TPNetDetectorAdapter(
            paths["general"], device,
            allowed_classes=config["general_classes"],
            score_floor=config.get("score_floors", {}).get("general", 0.05),
            nms_thresh=0.50, max_det=100, tiled=False,
        )
        sign_cfg = config.get("sign_runtime", {})
        self.sign_det = TPNetDetectorAdapter(
            paths["sign_detector"], device,
            allowed_classes=["traffic_sign"],
            score_floor=config.get("score_floors", {}).get("traffic_sign", 0.05),
            nms_thresh=0.45, max_det=100,
            tiled=bool(sign_cfg.get("tiled", False)),
            tile_size=int(sign_cfg.get("tile_size", 704)),
            tile_overlap=float(sign_cfg.get("tile_overlap", 0.20)),
            include_full_frame=True,
        )
        light_cfg = config.get("light_runtime", {})
        self.light_det = TPNetDetectorAdapter(
            paths["light_detector"], device,
            allowed_classes=["traffic_light"],
            score_floor=config.get("score_floors", {}).get("traffic_light", 0.05),
            nms_thresh=0.45, max_det=100,
            tiled=bool(light_cfg.get("tiled", True)),
            tile_size=int(light_cfg.get("tile_size", 640)),
            tile_overlap=float(light_cfg.get("tile_overlap", 0.20)),
            include_full_frame=True,
        )
        self.sign = sign
        self.sign_stats = sign_stats
        self.light = light
        self.thresholds = {"fine_sign": 0.9, **config["thresholds"]}
        self.device = device
        self.model_versions = tuple(config["model_versions"])
        self.lock = Lock()

    @torch.inference_mode()
    def analyze_with_stats(self, image: Image.Image, identity):
        with self.lock:
            started = time.perf_counter()
            elapsed = {}

            def stage(name, fn):
                begin = time.perf_counter()
                res = fn()
                if self.device == "cuda":
                    torch.cuda.synchronize()
                elapsed[name] = round((time.perf_counter() - begin) * 1000.0, 3)
                return res

            gen_rows = stage("general", lambda: self.general.detect(image))
            sign_rows = stage("sign_detector", lambda: self.sign_det.detect(image))
            light_rows = stage("light_detector", lambda: self.light_det.detect(image))
            combined_general = [x for x in gen_rows if x["class"] not in {"traffic_sign", "traffic_light"}] + light_rows
            candidates = merged_boxes(combined_general, sign_rows, self.thresholds, cap=10_000)

            pairs = [(cand, box) for cand in candidates if (box := pixel_box(cand["xyxy"], *image.size)) is not None]
            kept, classify, counts = budget([p[0] for p in pairs])
            resolved = {}
            for family, classifier in (("traffic_sign", self.sign_classifications), ("traffic_light", self.light.classify)):
                indices = sorted(i for i in classify if pairs[i][0]["class"] == family)
                if indices:
                    labels = stage(f"{family}_classification",
                                   lambda: classifier([image.crop(pairs[i][1]) for i in indices]))
                    resolved.update(zip(indices, labels))

            rows, skips = [], []
            for i in sorted(kept):
                item, box = pairs[i]
                fine = resolved.get(i, {})
                rows.append(Detection(
                    bbox_xyxy_px=box,
                    coarse_class=item["class"],
                    detector_score=item["score"],
                    model_id=item["model"],
                    classifier_status=fine.get("status", "not_run"),
                    classifier_label=fine.get("label"),
                    classifier_score=fine.get("score"),
                ))
                if item["class"] in ROI_LIMITS and i not in classify:
                    skips.append({"detection_index": len(rows) - 1, "reason": "family_roi_cap"})

            if self.device == "cuda":
                torch.cuda.synchronize()
            return DetectionResult(
                frame=identity,
                width=image.width,
                height=image.height,
                model_versions=self.model_versions,
                latency_ms=(time.perf_counter() - started) * 1000.0,
                detections=tuple(rows),
                status="ok",
            ), {
                "roi": counts,
                "classification_skips": skips,
                "candidate_boxes": len(pairs),
                "box_cap_dropped": len(pairs) - len(kept),
                "component_latency_ms": elapsed,
            }

    def analyze(self, image, identity):
        return self.analyze_with_stats(image, identity)[0]


def build_tpnet_engine(config: dict, device: str, sign=None, sign_stats=None) -> TPNetFullFrame:
    if config.get("profile") != "m2h" or config.get("roi_caps") != ROI_LIMITS:
        raise ValueError("Invalid M2-H TPNet registry config")
    paths = {}
    for key, row in config["models"].items():
        path = Path(row["path"])
        if sha256(path) != row["sha256"]:
            raise ValueError(f"M2-H model hash mismatch for {key}: {path}")
        paths[key] = path
    if sign is None:
        sign, artifact = load_m1(paths["sign"])
        sign_stats = artifact["preprocess"]["stats"]
    sign.to(device).eval()
    light = LightModel(paths["light"], device)
    return TPNetFullFrame(config, paths, sign, sign_stats, light, device)
