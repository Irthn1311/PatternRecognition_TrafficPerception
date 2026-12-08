"""TPNet — Traffic Pyramid Network: Custom Residual CNN Backbone, FPN P2-P5, Decoupled Anchor-Free Head.

All learned weights are initialized from scratch (random Kaiming initialization).
No external pretrained weights are loaded or referenced.
"""
import math
import torch
from torch import nn
import torch.nn.functional as F
from torchvision.ops import batched_nms

from project3_ml.tpnet.config import TPNetConfig, TPNET_S, STRIDES, LEVEL_NAMES
from project3_ml.tpnet.geometry import LetterboxInfo, decode_boxes, grid_centers, inverse_boxes, valid_center_mask


def gn_groups(channels: int, max_groups: int = 8) -> int:
    """Largest divisor of channels that is <= max_groups."""
    for g in range(min(max_groups, channels), 0, -1):
        if channels % g == 0:
            return g
    return 1


class ConvGNSiLU(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, kernel_size: int = 3, stride: int = 1,
                 padding: int | None = None, groups: int = 1, max_gn: int = 8):
        super().__init__()
        if padding is None:
            padding = kernel_size // 2
        self.conv = nn.Conv2d(in_ch, out_ch, kernel_size, stride=stride, padding=padding,
                              groups=groups, bias=False)
        self.gn = nn.GroupNorm(gn_groups(out_ch, max_gn), out_ch)
        self.act = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.gn(self.conv(x)))


class ResidualBlock(nn.Module):
    """Two 3x3 convs with GroupNorm + SiLU and identity or projection shortcut."""
    def __init__(self, in_ch: int, out_ch: int, stride: int = 1, max_gn: int = 8):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, stride=stride, padding=1, bias=False)
        self.gn1 = nn.GroupNorm(gn_groups(out_ch, max_gn), out_ch)
        self.act1 = nn.SiLU(inplace=True)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, stride=1, padding=1, bias=False)
        self.gn2 = nn.GroupNorm(gn_groups(out_ch, max_gn), out_ch)
        if stride != 1 or in_ch != out_ch:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, 1, stride=stride, bias=False),
                nn.GroupNorm(gn_groups(out_ch, max_gn), out_ch),
            )
        else:
            self.shortcut = nn.Identity()
        self.act2 = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.act1(self.gn1(self.conv1(x)))
        out = self.gn2(self.conv2(out))
        return self.act2(out + self.shortcut(x))


class DWConvBlock(nn.Module):
    """Depthwise 3x3 + Pointwise 1x1 block with GroupNorm + SiLU for shared head towers."""
    def __init__(self, channels: int, max_gn: int = 8):
        super().__init__()
        self.dw = ConvGNSiLU(channels, channels, kernel_size=3, stride=1, padding=1,
                             groups=channels, max_gn=max_gn)
        self.pw = ConvGNSiLU(channels, channels, kernel_size=1, stride=1, padding=0,
                             groups=1, max_gn=max_gn)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.pw(self.dw(x))


class TPNetBackbone(nn.Module):
    def __init__(self, cfg: TPNetConfig):
        super().__init__()
        self.stem = ConvGNSiLU(3, cfg.stem_channels, kernel_size=3, stride=2, padding=1, max_gn=cfg.max_gn_groups)
        stages = []
        in_ch = cfg.stem_channels
        for out_ch, num_blocks in zip(cfg.stage_channels, cfg.stage_blocks):
            blocks = [ResidualBlock(in_ch, out_ch, stride=2, max_gn=cfg.max_gn_groups)]
            for _ in range(num_blocks - 1):
                blocks.append(ResidualBlock(out_ch, out_ch, stride=1, max_gn=cfg.max_gn_groups))
            stages.append(nn.Sequential(*blocks))
            in_ch = out_ch
        self.stages = nn.ModuleList(stages)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, ...]:
        x = self.stem(x)
        outs = []
        for stage in self.stages:
            x = stage(x)
            outs.append(x)
        return tuple(outs)  # (C2, C3, C4, C5) at strides (4, 8, 16, 32)


class TopDownFPN(nn.Module):
    def __init__(self, in_channels: tuple[int, ...], out_channels: int, max_gn: int = 8):
        super().__init__()
        self.laterals = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(c, out_channels, 1, bias=False),
                nn.GroupNorm(gn_groups(out_channels, max_gn), out_channels),
            )
            for c in in_channels
        ])
        self.outputs = nn.ModuleList([
            ConvGNSiLU(out_channels, out_channels, kernel_size=3, stride=1, padding=1, max_gn=max_gn)
            for _ in in_channels
        ])

    def forward(self, feats: tuple[torch.Tensor, ...]) -> tuple[torch.Tensor, ...]:
        lats = [lat(f) for lat, f in zip(self.laterals, feats)]
        for i in range(len(lats) - 2, -1, -1):
            lats[i] = lats[i] + F.interpolate(lats[i + 1], size=lats[i].shape[-2:], mode="nearest")
        return tuple(out(lat) for out, lat in zip(self.outputs, lats))  # (P2, P3, P4, P5)


class SharedDecoupledHead(nn.Module):
    def __init__(self, fpn_channels: int, num_classes: int, head_depth: int = 2, max_gn: int = 8):
        super().__init__()
        self.cls_tower = nn.Sequential(*[DWConvBlock(fpn_channels, max_gn=max_gn) for _ in range(head_depth)])
        self.reg_tower = nn.Sequential(*[DWConvBlock(fpn_channels, max_gn=max_gn) for _ in range(head_depth)])
        self.cls_pred = nn.Conv2d(fpn_channels, num_classes, kernel_size=1, bias=True)
        self.reg_pred = nn.Conv2d(fpn_channels, 4, kernel_size=1, bias=True)

    def forward(self, feat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.cls_pred(self.cls_tower(feat)), self.reg_pred(self.reg_tower(feat))


class TPNet(nn.Module):
    """Traffic Pyramid Network (random Kaiming init only)."""
    def __init__(self, cfg: TPNetConfig = TPNET_S):
        super().__init__()
        self.cfg = cfg
        self.backbone = TPNetBackbone(cfg)
        self.fpn = TopDownFPN(cfg.stage_channels, cfg.fpn_channels, max_gn=cfg.max_gn_groups)
        self.head = SharedDecoupledHead(cfg.fpn_channels, cfg.num_classes, cfg.head_depth, max_gn=cfg.max_gn_groups)
        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.GroupNorm):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
        # Classification prior bias for focal loss stability
        prior_bias = -math.log((1.0 - self.cfg.prior_prob) / self.cfg.prior_prob)
        nn.init.constant_(self.head.cls_pred.bias, prior_bias)
        # Regression bias: dx=0, dy=0, tw=log(2.0), th=log(2.0) -> initial box ~2*stride
        with torch.no_grad():
            self.head.reg_pred.bias.copy_(torch.tensor([0.0, 0.0, math.log(2.0), math.log(2.0)]))

    def forward(self, x: torch.Tensor) -> dict[int, tuple[torch.Tensor, torch.Tensor]]:
        """Returns {level_idx: (cls_logits [B, C, H, W], reg_deltas [B, 4, H, W])} for active_levels."""
        c_feats = self.backbone(x)
        p_feats = self.fpn(c_feats)
        return {lvl: self.head(p_feats[lvl]) for lvl in self.cfg.active_levels}

    def parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def estimate_macs(self, input_hw: tuple[int, int] = (768, 1280)) -> int:
        """Measure actual Conv2d MACs via forward hooks on a single dummy input."""
        total = 0
        hooks = []

        def hook(mod: nn.Conv2d, inp, out):
            nonlocal total
            _, c_out, h_out, w_out = out.shape
            c_in = mod.in_channels
            kh, kw = mod.kernel_size
            total += int(h_out * w_out * c_out * (c_in // mod.groups) * kh * kw)

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                hooks.append(m.register_forward_hook(hook))
        was_training = self.training
        self.eval()
        device = next(self.parameters()).device
        with torch.no_grad():
            self.forward(torch.zeros(1, 3, input_hw[0], input_hw[1], device=device))
        for h in hooks:
            h.remove()
        self.train(was_training)
        return total


@torch.no_grad()
def decode_predictions(
    outputs: dict[int, tuple[torch.Tensor, torch.Tensor]],
    infos: list[LetterboxInfo],
    score_thresh: float = 0.05,
    nms_thresh: float = 0.50,
    topk_per_level: int = 300,
    max_det: int = 200,
    allowed_classes: list[int] | None = None,
) -> list[dict[str, torch.Tensor]]:
    """Decode batch outputs into original-image xyxy boxes, scores, and class labels (FP32 + GPU NMS)."""
    first_cls = next(iter(outputs.values()))[0]
    batch_size = first_cls.shape[0]
    device = first_cls.device
    results = []

    for b in range(batch_size):
        info = infos[b]
        all_boxes = []
        all_scores = []
        all_labels = []

        for lvl, (cls_map, reg_map) in outputs.items():
            stride = STRIDES[lvl]
            cls_b = cls_map[b].float()  # (C, H, W)
            reg_b = reg_map[b].float()  # (4, H, W)
            num_c, h, w = cls_b.shape
            valid = valid_center_mask(h, w, stride, info, device=device)  # (H, W)
            probs = torch.sigmoid(cls_b)  # (C, H, W)
            probs = probs * valid.unsqueeze(0)
            if allowed_classes is not None:
                cls_mask = torch.zeros(num_c, device=device, dtype=torch.bool)
                cls_mask[allowed_classes] = True
                probs = probs * cls_mask.view(-1, 1, 1)

            flat_probs = probs.reshape(-1)
            keep_mask = flat_probs >= score_thresh
            if not keep_mask.any():
                continue
            cand_scores = flat_probs[keep_mask]
            cand_flat_idx = torch.nonzero(keep_mask, as_tuple=False).squeeze(1)
            if cand_scores.numel() > topk_per_level:
                cand_scores, top_i = torch.topk(cand_scores, topk_per_level)
                cand_flat_idx = cand_flat_idx[top_i]

            hw = h * w
            cand_cls = torch.div(cand_flat_idx, hw, rounding_mode="floor")
            spatial_idx = cand_flat_idx % hw
            yi = torch.div(spatial_idx, w, rounding_mode="floor")
            xj = spatial_idx % w

            qx = (xj.float() + 0.5) * float(stride)
            qy = (yi.float() + 0.5) * float(stride)
            deltas = reg_b[:, yi, xj].transpose(0, 1)  # (K, 4)
            boxes_lb = decode_boxes(deltas, qx, qy, stride)
            boxes_orig = inverse_boxes(boxes_lb, info, clip=True)

            # Filter degenerate boxes
            bw = boxes_orig[:, 2] - boxes_orig[:, 0]
            bh = boxes_orig[:, 3] - boxes_orig[:, 1]
            non_empty = (bw >= 1.0) & (bh >= 1.0)
            if not non_empty.any():
                continue
            all_boxes.append(boxes_orig[non_empty])
            all_scores.append(cand_scores[non_empty])
            all_labels.append(cand_cls[non_empty])

        if not all_boxes:
            results.append({
                "boxes": torch.zeros((0, 4), dtype=torch.float32, device=device),
                "scores": torch.zeros((0,), dtype=torch.float32, device=device),
                "labels": torch.zeros((0,), dtype=torch.int64, device=device),
            })
            continue

        boxes = torch.cat(all_boxes, dim=0)
        scores = torch.cat(all_scores, dim=0)
        labels = torch.cat(all_labels, dim=0)
        keep = batched_nms(boxes, scores, labels, nms_thresh)
        if keep.numel() > max_det:
            keep = keep[:max_det]
        results.append({
            "boxes": boxes[keep],
            "scores": scores[keep],
            "labels": labels[keep],
        })
    return results
