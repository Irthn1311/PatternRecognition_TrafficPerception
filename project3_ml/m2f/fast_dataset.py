"""Hardware-optimized M2-F Dataset: CPU-worker target assignment + clipped-box ignore fix + compact packing."""
import random

import numpy as np
from PIL import Image, ImageEnhance
import torch
from torch.utils.data import Dataset

from project3_ml.tpnet.assign import assign_image_targets
from project3_ml.tpnet.config import CLASS_TO_ID, COARSE_CLASSES, DEFAULT_NORM, STRIDES
from project3_ml.tpnet.dataset import build_class_mask
from project3_ml.tpnet.geometry import forward_boxes, grid_centers, letterbox_image, valid_center_mask


def worker_init_fn(worker_id: int) -> None:
    """Prevent CPU thread oversubscription on hybrid i5-14600KF and seed workers deterministically."""
    torch.set_num_threads(1)
    seed = (torch.initial_seed() + worker_id) % (2 ** 32)
    random.seed(seed)
    np.random.seed(seed)


def _spatial_valid_not_ignored(h: int, w: int, stride: int, info, ign_lb: torch.Tensor | None) -> torch.Tensor:
    valid = valid_center_mask(h, w, stride, info)  # (H, W) bool
    if ign_lb is None or ign_lb.numel() == 0:
        return valid
    qx, qy = grid_centers(h, w, stride)
    ib = ign_lb.float()
    in_x = (qx.unsqueeze(0) >= ib[:, 0].view(-1, 1, 1)) & (qx.unsqueeze(0) <= ib[:, 2].view(-1, 1, 1))
    in_y = (qy.unsqueeze(0) >= ib[:, 1].view(-1, 1, 1)) & (qy.unsqueeze(0) <= ib[:, 3].view(-1, 1, 1))
    ignored = (in_x & in_y).any(dim=0)
    return valid & (~ignored)


class FastTPNetDataset(Dataset):
    """M2-F dataset moving target assignment and spatial mask construction into CPU DataLoader workers.

    Also fixes crop-jitter truncation semantics: boxes clipped below visibility threshold (0 < ratio < 0.35)
    are routed to ignore_boxes rather than silently discarded to become background false negatives.
    """
    def __init__(
        self,
        rows: list[dict],
        out_wh: tuple[int, int] = (960, 576),
        annotated_classes: list[str] | tuple[str, ...] = COARSE_CLASSES,
        norm_stats: dict | None = None,
        augment: bool = False,
        allow_hflip: bool = True,
        allow_color_jitter: bool = True,
        crop_window_key: str | None = None,
        variant: str = "T3",
        k_max: int = 3,
        active_levels: tuple[int, ...] = (0, 1, 2, 3),
        compute_targets: bool = True,
    ):
        self.rows = rows
        self.out_wh = tuple(out_wh)
        self.default_mask = build_class_mask(annotated_classes)
        self.norm = norm_stats or DEFAULT_NORM
        self.augment = augment
        self.allow_hflip = allow_hflip
        self.allow_color_jitter = allow_color_jitter
        self.crop_window_key = crop_window_key
        self.variant = variant
        self.k_max = k_max
        self.active_levels = active_levels
        self.compute_targets = compute_targets
        self.level_shapes = {lvl: (out_wh[1] // STRIDES[lvl], out_wh[0] // STRIDES[lvl]) for lvl in active_levels}
        self.mean = np.asarray(self.norm["mean"], dtype=np.float32).reshape(3, 1, 1)
        self.std = np.asarray(self.norm["std"], dtype=np.float32).reshape(3, 1, 1)

    def __len__(self) -> int:
        return len(self.rows)

    def _apply_augment(self, img: Image.Image, boxes: list[list[float]], ign_boxes: list[list[float]]):
        w, h = img.size
        if self.allow_hflip and random.random() < 0.5:
            img = img.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            boxes = [[w - x2, y1, w - x1, y2] for x1, y1, x2, y2 in boxes]
            ign_boxes = [[w - x2, y1, w - x1, y2] for x1, y1, x2, y2 in ign_boxes]

        # Brightness / contrast jitter only (never hue shift — preserves R/Y/G traffic lights)
        if self.allow_color_jitter and random.random() < 0.6:
            img = ImageEnhance.Brightness(img).enhance(random.uniform(0.75, 1.25))
            img = ImageEnhance.Contrast(img).enhance(random.uniform(0.80, 1.20))

        if random.random() < 0.5:
            scale = random.uniform(0.82, 1.0)
            cw = max(32, int(round(w * scale)))
            ch = max(32, int(round(h * scale)))
            x0 = random.randint(0, max(0, w - cw))
            y0 = random.randint(0, max(0, h - ch))
            img = img.crop((x0, y0, x0 + cw, y0 + ch))

            kept_pos = []
            new_ign = []
            for idx, (x1, y1, x2, y2) in enumerate(boxes):
                nx1, ny1 = max(0.0, x1 - x0), max(0.0, y1 - y0)
                nx2, ny2 = min(float(cw), x2 - x0), min(float(ch), y2 - y0)
                if nx2 <= nx1 + 1.0 or ny2 <= ny1 + 1.0:
                    continue
                old_area = max((x2 - x1) * (y2 - y1), 1e-4)
                ratio = ((nx2 - nx1) * (ny2 - ny1)) / old_area
                if ratio >= 0.35 and (nx2 - nx1) >= 2.0 and (ny2 - ny1) >= 2.0:
                    kept_pos.append((idx, [nx1, ny1, nx2, ny2]))
                else:
                    # Clipped-but-visible target -> ignore region, NOT background false negative!
                    new_ign.append([nx1, ny1, nx2, ny2])

            for x1, y1, x2, y2 in ign_boxes:
                nx1, ny1 = max(0.0, x1 - x0), max(0.0, y1 - y0)
                nx2, ny2 = min(float(cw), x2 - x0), min(float(ch), y2 - y0)
                if nx2 > nx1 + 1.0 and ny2 > ny1 + 1.0:
                    new_ign.append([nx1, ny1, nx2, ny2])

            return img, kept_pos, new_ign

        return img, list(enumerate(boxes)), ign_boxes

    def __getitem__(self, idx: int) -> dict:
        row = self.rows[idx]
        with Image.open(row["file"]) as raw:
            img = raw.convert("RGB")

        pos_boxes, pos_labels, ign_boxes = [], [], []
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
            x1 -= offset_x; y1 -= offset_y; x2 -= offset_x; y2 -= offset_y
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

        c_mask = build_class_mask(row["annotated_classes"]) if "annotated_classes" in row else self.default_mask.clone()
        out = {"id": row["id"], "image": tensor, "info": info, "class_mask": c_mask}

        if self.compute_targets:
            boxes_lb = forward_boxes(np.asarray(pos_boxes, dtype=np.float32), info) if pos_boxes else torch.zeros((0, 4), dtype=torch.float32)
            labels_t = torch.tensor(pos_labels, dtype=torch.int64) if pos_labels else torch.zeros((0,), dtype=torch.int64)
            ign_lb = forward_boxes(np.asarray(ign_boxes, dtype=np.float32), info) if ign_boxes else None
            tgts, _ = assign_image_targets(boxes_lb, labels_t, info, self.level_shapes, variant=self.variant, k_max=self.k_max)
            spatial_masks = {
                lvl: _spatial_valid_not_ignored(h, w, STRIDES[lvl], info, ign_lb)
                for lvl, (h, w) in self.level_shapes.items()
            }
            out["targets"] = tgts
            out["spatial_masks"] = spatial_masks
        return out


def fast_collate(batch: list[dict]) -> dict:
    out = {
        "ids": [item["id"] for item in batch],
        "images": torch.stack([item["image"] for item in batch], dim=0),
        "infos": [item["info"] for item in batch],
        "class_masks": torch.stack([item["class_mask"] for item in batch], dim=0),
    }
    if "targets" in batch[0]:
        packed = {}
        for lvl in batch[0]["targets"].keys():
            s_masks = torch.stack([item["spatial_masks"][lvl] for item in batch], dim=0)
            pbs, pys, pxs, pcs, pbs_box, pds, pws = [], [], [], [], [], [], []
            for b_idx, item in enumerate(batch):
                t = item["targets"][lvl]
                n = t.pos_y.numel()
                if n > 0:
                    pbs.append(torch.full((n,), b_idx, dtype=torch.int64))
                    pys.append(t.pos_y)
                    pxs.append(t.pos_x)
                    pcs.append(t.pos_cls)
                    pbs_box.append(t.pos_box)
                    pds.append(t.pos_delta)
                    pws.append(t.pos_weight)
            if pbs:
                packed[lvl] = {
                    "spatial_mask": s_masks,
                    "pos_b": torch.cat(pbs, dim=0),
                    "pos_y": torch.cat(pys, dim=0),
                    "pos_x": torch.cat(pxs, dim=0),
                    "pos_cls": torch.cat(pcs, dim=0),
                    "pos_box": torch.cat(pbs_box, dim=0),
                    "pos_delta": torch.cat(pds, dim=0),
                    "pos_weight": torch.cat(pws, dim=0),
                }
            else:
                packed[lvl] = {
                    "spatial_mask": s_masks,
                    "pos_b": torch.zeros((0,), dtype=torch.int64),
                    "pos_y": torch.zeros((0,), dtype=torch.int64),
                    "pos_x": torch.zeros((0,), dtype=torch.int64),
                    "pos_cls": torch.zeros((0,), dtype=torch.int64),
                    "pos_box": torch.zeros((0, 4), dtype=torch.float32),
                    "pos_delta": torch.zeros((0, 4), dtype=torch.float32),
                    "pos_weight": torch.zeros((0,), dtype=torch.float32),
                }
        out["packed_levels"] = packed
    return out
