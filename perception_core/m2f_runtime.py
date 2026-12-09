"""M2-F Production Runtime Engine (`profile=m2f`): TPNetQuality + chunked tiling + per-state LightCNN + frozen E3.

100% own-trained scratch checkpoints with strict SHA-256 verification and zero external pretrained fallback.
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
from perception_core.light import LIGHT_LABELS, MODEL_ID as LIGHT_MODEL_ID, make_light, prepare_lights, roi_pixels
from perception_core.refinement import ROI_LIMITS, budget
from perception_core.sign_m1 import load_m1
from perception_core.tpnet_runtime import TPNetDetectorAdapter, _cfg_from_dict
from project3_ml.gtsrb import sha256
from project3_ml.m2f.model_f import TPNetQuality, decode_predictions_f
from project3_ml.tpnet.config import COARSE_CLASSES, DEFAULT_NORM
from project3_ml.tpnet.geometry import generate_tiles, letterbox_image


class LightModelF:
    """Own LightCNN supporting per-state acceptance thresholds and context padding."""
    def __init__(self, path: Path, device: str):
        artifact = torch.load(path, weights_only=True, map_location="cpu")
        if artifact["model_id"] != LIGHT_MODEL_ID or tuple(artifact["labels"]) != LIGHT_LABELS:
            raise ValueError("Incompatible LightCNN F checkpoint")
        state = artifact["state_dict"]
        if not all(torch.isfinite(v).all().item() for v in state.values()):
            raise ValueError("Non-finite LightCNN weights")
        self.device = device
        self.stats = artifact["normalization"]
        self.model = make_light()
        self.model.load_state_dict(state, strict=True)
        self.model.to(device).eval()
        self.threshold = float(artifact["threshold"])
        pst = artifact.get("per_state_thresholds")
        self.per_state = (
            {0: float(pst["red"]), 1: float(pst["yellow"]), 2: float(pst["green"])}
            if pst else {0: self.threshold, 1: self.threshold, 2: self.threshold}
        )
        self.pad_ratio = float(artifact.get("pad_ratio", 0.0))

    @torch.inference_mode()
    def classify(self, images: list[Image.Image]) -> list[dict]:
        batch = prepare_lights([roi_pixels(im) for im in images], self.stats, self.device)
        scores, indices = self.model(batch).softmax(1).max(1)
        outputs = []
        for idx, sc in zip(indices.tolist(), scores.tolist()):
            lbl = LIGHT_LABELS[idx]
            if idx < 3 and sc >= self.per_state[idx]:
                status = "known"
            elif idx == 4 or (idx < 3 and sc < self.per_state[idx]):
                status = "rejected"
            else:
                status = "unknown"
            outputs.append({"status": status, "label": lbl if status == "known" else None, "raw_label": lbl, "score": sc})
        return outputs


class TPNetQualityAdapter:
    """Adapter supporting both TPNetQuality (with qual_beta) and plain TPNet, with chunked memory-bounded tiling."""
    def __init__(
        self,
        path: Path,
        device: str,
        *,
        allowed_classes: list[str] | None = None,
        score_floor: float = 0.05,
        nms_thresh: float = 0.50,
        max_det: int = 100,
        qual_beta: float = 0.5,
        tiled: bool = False,
        tile_size: int = 640,
        tile_overlap: float = 0.25,
        include_full_frame: bool = True,
        chunk_size: int = 8,
    ):
        artifact = torch.load(path, map_location="cpu", weights_only=True)
        prov = artifact.get("init_provenance", {})
        if prov.get("external_pretrained", True):
            raise ValueError(f"Refusing non-scratch TPNet checkpoint: {path}")
        state = artifact["state_dict"]
        if not all(torch.isfinite(v).all().item() for v in state.values()):
            raise ValueError(f"Non-finite weights in TPNet checkpoint: {path}")

        self.cfg = _cfg_from_dict(artifact["config"])
        self.has_quality = bool(artifact.get("has_quality_head", "qual_pred.weight" in state))
        if self.has_quality:
            self.model = TPNetQuality(self.cfg)
            self.model.load_state_dict(state, strict=True)
        else:
            from project3_ml.tpnet.model import TPNet
            self.model = TPNet(self.cfg)
            self.model.load_state_dict(state, strict=True)

        self.device = torch.device(device)
        self.model.to(self.device).eval()
        self.model_id = str(artifact.get("model_id", f"{self.cfg.variant}-m2f"))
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
        self.qual_beta = float(qual_beta) if self.has_quality else 0.0
        self.tiled = bool(tiled)
        self.tile_size = int(tile_size)
        self.tile_overlap = float(tile_overlap)
        self.include_full_frame = bool(include_full_frame)
        self.chunk_size = int(chunk_size)

    def _prep(self, img: Image.Image):
        canvas, info = letterbox_image(img, self.out_wh)
        arr = (np.asarray(canvas, dtype=np.float32).transpose(2, 0, 1) / 255.0 - self.mean) / self.std
        return torch.from_numpy(arr), info

    @torch.inference_mode()
    def detect(self, image: Image.Image) -> list[dict]:
        rgb = image.convert("RGB")
        orig_w, orig_h = rgb.size
        if not self.tiled:
            t, info = self._prep(rgb)
            outs = self.model(t.unsqueeze(0).to(self.device))
            pred = decode_predictions_f(
                outs, [info], score_thresh=self.score_floor, nms_thresh=self.nms_thresh,
                max_det=self.max_det, allowed_classes=self.allowed_ids, qual_beta=self.qual_beta,
            )[0]
            return [
                {"xyxy": b, "class": COARSE_CLASSES[int(l)], "score": float(s), "model": self.model_id}
                for b, s, l in zip(pred["boxes"].cpu().tolist(), pred["scores"].cpu().tolist(), pred["labels"].cpu().tolist())
            ]

        windows = generate_tiles(orig_w, orig_h, tile_size=self.tile_size, overlap=self.tile_overlap)
        if self.include_full_frame:
            windows = [(0, 0, orig_w, orig_h)] + windows
        all_b, all_s, all_l = [], [], []
        for s_i in range(0, len(windows), self.chunk_size):
            w_chunk = windows[s_i:s_i + self.chunk_size]
            tensors, infos = [], []
            for wx1, wy1, wx2, wy2 in w_chunk:
                t, inf = self._prep(rgb.crop((wx1, wy1, wx2, wy2)))
                tensors.append(t); infos.append(inf)
            outs = self.model(torch.stack(tensors, dim=0).to(self.device))
            decoded = decode_predictions_f(
                outs, infos, score_thresh=self.score_floor, nms_thresh=self.nms_thresh,
                max_det=self.max_det, allowed_classes=self.allowed_ids, qual_beta=self.qual_beta,
            )
            for (wx1, wy1, wx2, wy2), pred in zip(w_chunk, decoded):
                if pred["boxes"].numel() == 0:
                    continue
                boxes, scores, labels = pred["boxes"].clone(), pred["scores"].clone(), pred["labels"].clone()
                is_tile = not (wx1 == 0 and wy1 == 0 and wx2 == orig_w and wy2 == orig_h)
                if is_tile:
                    keep = torch.ones(len(boxes), dtype=torch.bool, device=boxes.device)
                    if wx1 > 0: keep &= boxes[:, 0] > 2.0
                    if wx2 < orig_w: keep &= boxes[:, 2] < (wx2 - wx1 - 2.0)
                    if wy1 > 0: keep &= boxes[:, 1] > 2.0
                    if wy2 < orig_h: keep &= boxes[:, 3] < (wy2 - wy1 - 2.0)
                    boxes, scores, labels = boxes[keep], scores[keep], labels[keep]
                if boxes.numel() == 0:
                    continue
                boxes[:, [0, 2]] = (boxes[:, [0, 2]] + float(wx1)).clamp(0.0, float(orig_w))
                boxes[:, [1, 3]] = (boxes[:, [1, 3]] + float(wy1)).clamp(0.0, float(orig_h))
                all_b.append(boxes); all_s.append(scores); all_l.append(labels)

        if not all_b:
            return []
        b_cat, s_cat, l_cat = torch.cat(all_b, dim=0), torch.cat(all_s, dim=0), torch.cat(all_l, dim=0)
        keep = batched_nms(b_cat, s_cat, l_cat, self.nms_thresh)[:self.max_det]
        return [
            {"xyxy": b, "class": COARSE_CLASSES[int(l)], "score": float(s), "model": self.model_id}
            for b, s, l in zip(b_cat[keep].cpu().tolist(), s_cat[keep].cpu().tolist(), l_cat[keep].cpu().tolist())
        ]


class TPNetFinalFrame(FullFrame):
    """Composed M2-F Final Engine: TPNet-M Quality General + Unchanged TPNet-Sign + TPNet-Light + E3 + LightCNN F."""
    def __init__(self, config: dict, paths: dict[str, Path], sign, sign_stats, light: LightModelF, device: str):
        gen_rt = config.get("general_runtime", {})
        self.general = TPNetQualityAdapter(
            paths["general"], device,
            allowed_classes=config["general_classes"],
            score_floor=config.get("score_floors", {}).get("general", 0.01),
            nms_thresh=float(gen_rt.get("nms_thresh", 0.50)),
            max_det=int(gen_rt.get("max_det", 100)),
            qual_beta=float(gen_rt.get("qual_beta", 0.5)),
            tiled=False,
        )
        # Unchanged M2-H sign detector (exact H adapter & behavior!)
        sign_rt = config.get("sign_runtime", {})
        self.sign_det = TPNetDetectorAdapter(
            paths["sign_detector"], device,
            allowed_classes=["traffic_sign"],
            score_floor=config.get("score_floors", {}).get("traffic_sign", 0.01),
            nms_thresh=0.45, max_det=100,
            tiled=bool(sign_rt.get("tiled", False)),
            tile_size=int(sign_rt.get("tile_size", 704)),
            tile_overlap=float(sign_rt.get("tile_overlap", 0.20)),
            include_full_frame=True,
        )
        light_rt = config.get("light_runtime", {})
        self.light_det = TPNetQualityAdapter(
            paths["light_detector"], device,
            allowed_classes=["traffic_light"],
            score_floor=config.get("score_floors", {}).get("traffic_light", 0.01),
            nms_thresh=float(light_rt.get("nms_thresh", 0.45)),
            max_det=int(light_rt.get("max_det", 100)),
            qual_beta=float(light_rt.get("qual_beta", 0.5)),
            tiled=bool(light_rt.get("tiled", True)),
            tile_size=int(light_rt.get("tile_size", 640)),
            tile_overlap=float(light_rt.get("tile_overlap", 0.25)),
            include_full_frame=True,
            chunk_size=8,
        )
        self.sign = sign
        self.sign_stats = sign_stats
        self.light = light
        self.thresholds = {"fine_sign": 0.9, **config["thresholds"]}
        self.device = device
        self.model_versions = tuple(config["model_versions"])
        self.lock = Lock()

    def _crop_light_roi(self, image: Image.Image, box: tuple[int, int, int, int]) -> Image.Image:
        pad = self.light.pad_ratio
        if pad <= 0.0:
            return image.crop(box)
        x1, y1, x2, y2 = box
        bw, bh = x2 - x1, y2 - y1
        px1 = max(0, int(round(x1 - pad * bw)))
        py1 = max(0, int(round(y1 - pad * bh)))
        px2 = min(image.width, int(round(x2 + pad * bw)))
        py2 = min(image.height, int(round(y2 + pad * bh)))
        return image.crop((px1, py1, px2, py2)) if (px2 > px1 and py2 > py1) else image.crop(box)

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

            sign_idx = sorted(i for i in classify if pairs[i][0]["class"] == "traffic_sign")
            if sign_idx:
                labels = stage("traffic_sign_classification",
                               lambda: self.sign_classifications([image.crop(pairs[i][1]) for i in sign_idx]))
                resolved.update(zip(sign_idx, labels))

            light_idx = sorted(i for i in classify if pairs[i][0]["class"] == "traffic_light")
            if light_idx:
                labels = stage("traffic_light_classification",
                               lambda: self.light.classify([self._crop_light_roi(image, pairs[i][1]) for i in light_idx]))
                resolved.update(zip(light_idx, labels))

            rows, skips = [], []
            for i in sorted(kept):
                item, box = pairs[i]
                fine = resolved.get(i, {})
                rows.append(Detection(
                    bbox_xyxy_px=box, coarse_class=item["class"], detector_score=item["score"], model_id=item["model"],
                    classifier_status=fine.get("status", "not_run"), classifier_label=fine.get("label"),
                    classifier_score=fine.get("score"),
                ))
                if item["class"] in ROI_LIMITS and i not in classify:
                    skips.append({"detection_index": len(rows) - 1, "reason": "family_roi_cap"})

            if self.device == "cuda":
                torch.cuda.synchronize()
            return DetectionResult(
                frame=identity, width=image.width, height=image.height, model_versions=self.model_versions,
                latency_ms=(time.perf_counter() - started) * 1000.0, detections=tuple(rows), status="ok",
            ), {
                "roi": counts, "classification_skips": skips, "candidate_boxes": len(pairs),
                "box_cap_dropped": len(pairs) - len(kept), "component_latency_ms": elapsed,
            }

    def analyze(self, image, identity):
        return self.analyze_with_stats(image, identity)[0]


def build_m2f_engine(config: dict, device: str, sign=None, sign_stats=None) -> TPNetFinalFrame:
    if config.get("profile") != "m2f" or config.get("roi_caps") != ROI_LIMITS:
        raise ValueError("Invalid M2-F registry config")
    paths = {}
    for key, row in config["models"].items():
        path = Path(row["path"])
        if sha256(path) != row["sha256"]:
            raise ValueError(f"M2-F model hash mismatch for {key}: {path}")
        paths[key] = path
    if sign is None:
        sign, artifact = load_m1(paths["sign"])
        sign_stats = artifact["preprocess"]["stats"]
    sign.to(device).eval()
    light = LightModelF(paths["light"], device)
    return TPNetFinalFrame(config, paths, sign, sign_stats, light, device)
