"""Anchor-free FP32 box geometry, letterbox transforms, and tiling helpers."""
from dataclasses import dataclass
import math

import numpy as np
from PIL import Image
import torch

EXP_CLAMP_MIN = -4.0
EXP_CLAMP_MAX = 6.0


@dataclass(frozen=True)
class LetterboxInfo:
    orig_w: int
    orig_h: int
    out_w: int
    out_h: int
    scale_x: float
    scale_y: float
    pad_left: int
    pad_top: int
    new_w: int
    new_h: int

    @property
    def valid_xyxy(self) -> tuple[float, float, float, float]:
        return (
            float(self.pad_left),
            float(self.pad_top),
            float(self.pad_left + self.new_w),
            float(self.pad_top + self.new_h),
        )


def letterbox_image(image: Image.Image, out_wh: tuple[int, int], fill=(114, 114, 114)) -> tuple[Image.Image, LetterboxInfo]:
    """Aspect-preserving resize + center padding to (out_w, out_h) multiples of 32."""
    out_w, out_h = out_wh
    if out_w % 32 != 0 or out_h % 32 != 0:
        raise ValueError(f"Input resolution must be a multiple of 32, got {out_wh}")
    orig_w, orig_h = image.size
    scale = min(out_w / orig_w, out_h / orig_h)
    new_w = max(1, round(orig_w * scale))
    new_h = max(1, round(orig_h * scale))
    pad_left = (out_w - new_w) // 2
    pad_top = (out_h - new_h) // 2
    canvas = Image.new("RGB", (out_w, out_h), fill)
    resized = image.convert("RGB").resize((new_w, new_h), Image.Resampling.BILINEAR)
    canvas.paste(resized, (pad_left, pad_top))
    info = LetterboxInfo(
        orig_w=orig_w,
        orig_h=orig_h,
        out_w=out_w,
        out_h=out_h,
        scale_x=new_w / orig_w,
        scale_y=new_h / orig_h,
        pad_left=pad_left,
        pad_top=pad_top,
        new_w=new_w,
        new_h=new_h,
    )
    return canvas, info


def letterbox_info_only(orig_wh: tuple[int, int], out_wh: tuple[int, int]) -> LetterboxInfo:
    orig_w, orig_h = orig_wh
    out_w, out_h = out_wh
    scale = min(out_w / orig_w, out_h / orig_h)
    new_w = max(1, round(orig_w * scale))
    new_h = max(1, round(orig_h * scale))
    pad_left = (out_w - new_w) // 2
    pad_top = (out_h - new_h) // 2
    return LetterboxInfo(
        orig_w=orig_w,
        orig_h=orig_h,
        out_w=out_w,
        out_h=out_h,
        scale_x=new_w / orig_w,
        scale_y=new_h / orig_h,
        pad_left=pad_left,
        pad_top=pad_top,
        new_w=new_w,
        new_h=new_h,
    )


def forward_boxes(boxes_xyxy: np.ndarray | torch.Tensor, info: LetterboxInfo) -> torch.Tensor:
    """Map original image boxes (N, 4) -> letterbox coordinates (FP32)."""
    b = torch.as_tensor(boxes_xyxy, dtype=torch.float32).clone()
    if b.numel() == 0:
        return b.reshape(0, 4)
    b[:, [0, 2]] = b[:, [0, 2]] * info.scale_x + info.pad_left
    b[:, [1, 3]] = b[:, [1, 3]] * info.scale_y + info.pad_top
    b[:, [0, 2]] = b[:, [0, 2]].clamp(info.pad_left, info.pad_left + info.new_w)
    b[:, [1, 3]] = b[:, [1, 3]].clamp(info.pad_top, info.pad_top + info.new_h)
    return b


def inverse_boxes(boxes_xyxy: torch.Tensor, info: LetterboxInfo, clip: bool = True) -> torch.Tensor:
    """Map letterbox boxes (N, 4) -> original image coordinates (FP32)."""
    b = boxes_xyxy.to(dtype=torch.float32).clone()
    if b.numel() == 0:
        return b.reshape(0, 4)
    b[:, [0, 2]] = (b[:, [0, 2]] - info.pad_left) / info.scale_x
    b[:, [1, 3]] = (b[:, [1, 3]] - info.pad_top) / info.scale_y
    if clip:
        b[:, [0, 2]] = b[:, [0, 2]].clamp(0.0, float(info.orig_w))
        b[:, [1, 3]] = b[:, [1, 3]].clamp(0.0, float(info.orig_h))
    return b


def grid_centers(h: int, w: int, stride: int, device=None) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (qx, qy) of shape (h, w) in FP32 input pixel coordinates."""
    ys = (torch.arange(h, device=device, dtype=torch.float32) + 0.5) * float(stride)
    xs = (torch.arange(w, device=device, dtype=torch.float32) + 0.5) * float(stride)
    qy, qx = torch.meshgrid(ys, xs, indexing="ij")
    return qx, qy


def valid_center_mask(h: int, w: int, stride: int, info: LetterboxInfo, device=None) -> torch.Tensor:
    """Boolean mask (h, w) True iff grid center lies inside unpadded image region."""
    qx, qy = grid_centers(h, w, stride, device=device)
    x1, y1, x2, y2 = info.valid_xyxy
    return (qx >= x1) & (qx <= x2) & (qy >= y1) & (qy <= y2)


def encode_boxes(
    boxes_xyxy: torch.Tensor,
    qx: torch.Tensor,
    qy: torch.Tensor,
    stride: float | torch.Tensor,
) -> torch.Tensor:
    """Encode (N, 4) xyxy boxes relative to centers (qx, qy) and stride -> (N, 4) (dx, dy, tw, th) in FP32."""
    b = boxes_xyxy.to(dtype=torch.float32)
    qx = qx.to(dtype=torch.float32)
    qy = qy.to(dtype=torch.float32)
    s = torch.as_tensor(stride, dtype=torch.float32, device=b.device)
    w = (b[:, 2] - b[:, 0]).clamp(min=1e-4)
    h = (b[:, 3] - b[:, 1]).clamp(min=1e-4)
    cx = 0.5 * (b[:, 0] + b[:, 2])
    cy = 0.5 * (b[:, 1] + b[:, 3])
    dx = (cx - qx) / s
    dy = (cy - qy) / s
    tw = torch.log(w / s).clamp(EXP_CLAMP_MIN, EXP_CLAMP_MAX)
    th = torch.log(h / s).clamp(EXP_CLAMP_MIN, EXP_CLAMP_MAX)
    return torch.stack((dx, dy, tw, th), dim=-1)


def decode_boxes(
    deltas: torch.Tensor,
    qx: torch.Tensor,
    qy: torch.Tensor,
    stride: float | torch.Tensor,
) -> torch.Tensor:
    """Decode (..., 4) (dx, dy, tw, th) relative to centers (qx, qy) and stride -> (..., 4) xyxy in FP32."""
    d = deltas.to(dtype=torch.float32)
    qx = qx.to(dtype=torch.float32)
    qy = qy.to(dtype=torch.float32)
    s = torch.as_tensor(stride, dtype=torch.float32, device=d.device)
    dx, dy = d[..., 0], d[..., 1]
    tw = d[..., 2].clamp(EXP_CLAMP_MIN, EXP_CLAMP_MAX)
    th = d[..., 3].clamp(EXP_CLAMP_MIN, EXP_CLAMP_MAX)
    cx = qx + s * dx
    cy = qy + s * dy
    w = s * torch.exp(tw)
    h = s * torch.exp(th)
    x1 = cx - 0.5 * w
    y1 = cy - 0.5 * h
    x2 = cx + 0.5 * w
    y2 = cy + 0.5 * h
    return torch.stack((x1, y1, x2, y2), dim=-1)


def generate_tiles(orig_w: int, orig_h: int, tile_size: int = 640, overlap: float = 0.2) -> list[tuple[int, int, int, int]]:
    """Generate complete-coverage overlapping tiles (x1, y1, x2, y2) in source pixels."""
    tw = min(tile_size, orig_w)
    th = min(tile_size, orig_h)
    step_x = max(1, int(round(tw * (1.0 - overlap))))
    step_y = max(1, int(round(th * (1.0 - overlap))))

    def axis_starts(total: int, win: int, step: int) -> list[int]:
        if win >= total:
            return [0]
        starts = list(range(0, total - win, step))
        if not starts or starts[-1] + win < total:
            starts.append(total - win)
        return sorted(set(starts))

    xs = axis_starts(orig_w, tw, step_x)
    ys = axis_starts(orig_h, th, step_y)
    return [(x, y, x + tw, y + th) for y in ys for x in xs]
