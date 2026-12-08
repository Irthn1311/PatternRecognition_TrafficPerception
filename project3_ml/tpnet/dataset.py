"""Unified real-image detection dataset for TPNet with partial-annotation masks and safe augmentations."""
import random
from pathlib import Path

import numpy as np
from PIL import Image, ImageEnhance
import torch
from torch.utils.data import Dataset

from project3_ml.tpnet.config import CLASS_TO_ID, COARSE_CLASSES, DEFAULT_NORM
from project3_ml.tpnet.geometry import LetterboxInfo, forward_boxes, letterbox_image


def build_class_mask(annotated_classes: list[str] | tuple[str, ...]) -> torch.Tensor:
    mask = torch.zeros(len(COARSE_CLASSES), dtype=torch.float32)
    for name in annotated_classes:
        if name in CLASS_TO_ID:
            mask[CLASS_TO_ID[name]] = 1.0
    return mask


class TPNetDataset(Dataset):
    """Detection dataset reading real images from manifest rows.

    Each row has:
      - id: int | str
      - file: relative POSIX path to image
      - boxes: list[{xyxy: [x1,y1,x2,y2], class: str, crowd?: bool, ignore?: bool}]
      - annotated_classes?: list[str] (defaults to dataset-level annotated_classes)
    """
    def __init__(
        self,
        rows: list[dict],
        out_wh: tuple[int, int] = (640, 384),
        annotated_classes: list[str] | tuple[str, ...] = COARSE_CLASSES,
        norm_stats: dict | None = None,
        augment: bool = False,
        allow_hflip: bool = True,
        allow_color_jitter: bool = True,
        crop_window_key: str | None = None,
    ):
        self.rows = rows
        self.out_wh = tuple(out_wh)
        self.default_mask = build_class_mask(annotated_classes)
        self.norm = norm_stats or DEFAULT_NORM
        self.augment = augment
        self.allow_hflip = allow_hflip
        self.allow_color_jitter = allow_color_jitter
        self.crop_window_key = crop_window_key
        self.mean = np.asarray(self.norm["mean"], dtype=np.float32).reshape(3, 1, 1)
        self.std = np.asarray(self.norm["std"], dtype=np.float32).reshape(3, 1, 1)

    def __len__(self) -> int:
        return len(self.rows)

    def _apply_augment(
        self,
        img: Image.Image,
        boxes: list[list[float]],
        ign_boxes: list[list[float]],
    ) -> tuple[Image.Image, list[list[float]], list[list[float]]]:
        w, h = img.size
        # Safe horizontal flip (ONLY when enabled; disabled for direction-sensitive signs)
        if self.allow_hflip and random.random() < 0.5:
            img = img.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            boxes = [[w - x2, y1, w - x1, y2] for x1, y1, x2, y2 in boxes]
            ign_boxes = [[w - x2, y1, w - x1, y2] for x1, y1, x2, y2 in ign_boxes]

        # Brightness / contrast jitter only — NEVER hue shift (preserves traffic light R/Y/G)
        if self.allow_color_jitter and random.random() < 0.6:
            img = ImageEnhance.Brightness(img).enhance(random.uniform(0.75, 1.25))
            img = ImageEnhance.Contrast(img).enhance(random.uniform(0.80, 1.20))

        # Mild random scale/crop jitter (0.85..1.0 crop) preserving aspect roughly
        if random.random() < 0.5:
            scale = random.uniform(0.82, 1.0)
            cw = max(32, int(round(w * scale)))
            ch = max(32, int(round(h * scale)))
            x0 = random.randint(0, max(0, w - cw))
            y0 = random.randint(0, max(0, h - ch))
            img = img.crop((x0, y0, x0 + cw, y0 + ch))

            def shift_clip(blist):
                kept = []
                for idx, (x1, y1, x2, y2) in enumerate(blist):
                    nx1 = max(0.0, x1 - x0)
                    ny1 = max(0.0, y1 - y0)
                    nx2 = min(float(cw), x2 - x0)
                    ny2 = min(float(ch), y2 - y0)
                    old_area = max((x2 - x1) * (y2 - y1), 1e-4)
                    new_area = max(0.0, nx2 - nx1) * max(0.0, ny2 - ny1)
                    if new_area / old_area >= 0.35 and (nx2 - nx1) >= 2.0 and (ny2 - ny1) >= 2.0:
                        kept.append((idx, [nx1, ny1, nx2, ny2]))
                return kept

            kept_pos = shift_clip(boxes)
            kept_ign = shift_clip(ign_boxes)
            return img, kept_pos, [b for _, b in kept_ign]

        return img, list(enumerate(boxes)), ign_boxes

    def __getitem__(self, idx: int) -> dict:
        row = self.rows[idx]
        with Image.open(row["file"]) as raw:
            img = raw.convert("RGB")

        pos_boxes = []
        pos_labels = []
        ign_boxes = []

        # Optional tile crop if row specifies a precomputed tile window
        offset_x, offset_y = 0.0, 0.0
        if self.crop_window_key and self.crop_window_key in row:
            tx1, ty1, tx2, ty2 = row[self.crop_window_key]
            img = img.crop((tx1, ty1, tx2, ty2))
            offset_x, offset_y = float(tx1), float(ty1)
            cw, ch = float(tx2 - tx1), float(ty2 - ty1)
        else:
            cw, ch = float(img.width), float(img.height)

        for box in row.get("boxes", []):
            cls_name = box.get("class")
            if cls_name not in CLASS_TO_ID:
                continue
            x1, y1, x2, y2 = [float(v) for v in box["xyxy"]]
            x1 -= offset_x
            y1 -= offset_y
            x2 -= offset_x
            y2 -= offset_y
            cx1, cy1 = max(0.0, x1), max(0.0, y1)
            cx2, cy2 = min(cw, x2), min(ch, y2)
            if cx2 <= cx1 + 1.0 or cy2 <= cy1 + 1.0:
                continue
            old_area = max((x2 - x1) * (y2 - y1), 1e-4)
            new_area = (cx2 - cx1) * (cy2 - cy1)
            if box.get("crowd", False) or box.get("ignore", False) or (new_area / old_area < 0.35):
                ign_boxes.append([cx1, cy1, cx2, cy2])
            else:
                pos_boxes.append([cx1, cy1, cx2, cy2])
                pos_labels.append(CLASS_TO_ID[cls_name])

        if self.augment:
            img, kept_pos, ign_boxes = self._apply_augment(img, pos_boxes, ign_boxes)
            pos_boxes = [b for _, b in kept_pos]
            pos_labels = [pos_labels[i] for i, _ in kept_pos]

        canvas, info = letterbox_image(img, self.out_wh)
        arr = np.asarray(canvas, dtype=np.float32).transpose(2, 0, 1) / 255.0
        arr = (arr - self.mean) / self.std
        tensor = torch.from_numpy(arr)

        boxes_lb = forward_boxes(np.asarray(pos_boxes, dtype=np.float32), info) if pos_boxes else torch.zeros((0, 4), dtype=torch.float32)
        labels_t = torch.tensor(pos_labels, dtype=torch.int64) if pos_labels else torch.zeros((0,), dtype=torch.int64)
        ign_lb = forward_boxes(np.asarray(ign_boxes, dtype=np.float32), info) if ign_boxes else None

        if "annotated_classes" in row:
            c_mask = build_class_mask(row["annotated_classes"])
        else:
            c_mask = self.default_mask.clone()

        return {
            "id": row["id"],
            "image": tensor,
            "boxes_lb": boxes_lb,
            "labels": labels_t,
            "ignore_lb": ign_lb,
            "info": info,
            "class_mask": c_mask,
        }


def tpnet_collate(batch: list[dict]) -> dict:
    return {
        "ids": [item["id"] for item in batch],
        "images": torch.stack([item["image"] for item in batch], dim=0),
        "boxes_lb": [item["boxes_lb"] for item in batch],
        "labels": [item["labels"] for item in batch],
        "ignore_lb": [item["ignore_lb"] for item in batch],
        "infos": [item["info"] for item in batch],
        "class_masks": torch.stack([item["class_mask"] for item in batch], dim=0),
    }
