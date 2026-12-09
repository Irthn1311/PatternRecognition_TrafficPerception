"""M2-F TPNetQuality: Extends TPNet with a lightweight class-agnostic IoU-Quality head (97 params for TPNet-M).

Strictly loads all M2-H scratch weights (backbone, FPN, cls/reg towers & heads); only qual_pred is
randomly initialized. When qual_beta=0.0, decoding is mathematically identical to M2-H TPNet.
"""
from pathlib import Path
import torch
from torch import nn
from torchvision.ops import batched_nms

from project3_ml.gtsrb import sha256
from project3_ml.tpnet.config import STRIDES, TPNET_M, TPNetConfig
from project3_ml.tpnet.geometry import LetterboxInfo, decode_boxes, inverse_boxes, valid_center_mask
from project3_ml.tpnet.model import TPNet


class TPNetQuality(TPNet):
    """TPNet + single 1x1 class-agnostic localization quality logit on reg_tower."""
    def __init__(self, cfg: TPNetConfig = TPNET_M):
        super().__init__(cfg)
        self.qual_pred = nn.Conv2d(cfg.fpn_channels, 1, kernel_size=1, bias=True)
        nn.init.normal_(self.qual_pred.weight, mean=0.0, std=0.01)
        nn.init.constant_(self.qual_pred.bias, 0.0)  # sigmoid(0) = 0.5 neutral initial quality

    def forward(self, x: torch.Tensor) -> dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        """Returns {level_idx: (cls_logits [B,C,H,W], reg_deltas [B,4,H,W], qual_logits [B,1,H,W])}."""
        c_feats = self.backbone(x)
        p_feats = self.fpn(c_feats)
        outs = {}
        for lvl in self.cfg.active_levels:
            f = p_feats[lvl]
            cls_feat = self.head.cls_tower(f)
            reg_feat = self.head.reg_tower(f)
            outs[lvl] = (
                self.head.cls_pred(cls_feat),
                self.head.reg_pred(reg_feat),
                self.qual_pred(reg_feat),
            )
        return outs

    def load_from_m2h(self, ckpt_path: Path) -> dict:
        """Strictly load all M2-H scratch weights; allow only qual_pred.* as newly initialized keys."""
        artifact = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        prov = artifact.get("init_provenance", {})
        if prov.get("external_pretrained", True):
            raise ValueError(f"Refusing non-scratch parent checkpoint: {ckpt_path}")
        state = artifact["state_dict"]
        res = self.load_state_dict(state, strict=False)
        allowed_missing = {"qual_pred.weight", "qual_pred.bias"}
        if res.unexpected_keys or not set(res.missing_keys).issubset(allowed_missing):
            raise ValueError(f"Unexpected state_dict mismatch: missing={res.missing_keys}, unexpected={res.unexpected_keys}")
        return {
            "type": "own_tpnet_m2f_continuation",
            "parent_checkpoint": ckpt_path.as_posix(),
            "parent_sha256": sha256(ckpt_path),
            "parent_lineage": prov,
            "newly_initialized_keys": sorted(res.missing_keys),
            "external_pretrained": False,
        }


@torch.no_grad()
def decode_predictions_f(
    outputs: dict[int, tuple[torch.Tensor, ...]],
    infos: list[LetterboxInfo],
    score_thresh: float = 0.05,
    nms_thresh: float = 0.50,
    topk_per_level: int = 300,
    max_det: int = 200,
    allowed_classes: list[int] | None = None,
    qual_beta: float = 0.5,
) -> list[dict[str, torch.Tensor]]:
    """Decode TPNetQuality (or plain TPNet) outputs using s = p * (q ** qual_beta) before top-k/NMS."""
    first_cls = next(iter(outputs.values()))[0]
    batch_size = first_cls.shape[0]
    device = first_cls.device
    results = []

    for b in range(batch_size):
        info = infos[b]
        all_boxes, all_scores, all_labels = [], [], []

        for lvl, lvl_out in outputs.items():
            stride = STRIDES[lvl]
            cls_b = lvl_out[0][b].float()  # (C, H, W)
            reg_b = lvl_out[1][b].float()  # (4, H, W)
            qual_b = lvl_out[2][b].float() if (len(lvl_out) >= 3 and qual_beta > 0.0) else None
            num_c, h, w = cls_b.shape
            valid = valid_center_mask(h, w, stride, info, device=device)  # (H, W)

            probs = torch.sigmoid(cls_b)
            if qual_b is not None:
                q_prob = torch.sigmoid(qual_b)  # (1, H, W)
                if qual_beta == 1.0:
                    probs = probs * q_prob
                else:
                    probs = probs * (q_prob.clamp(min=1e-6) ** float(qual_beta))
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
            deltas = reg_b[:, yi, xj].transpose(0, 1)
            boxes_lb = decode_boxes(deltas, qx, qy, stride)
            boxes_orig = inverse_boxes(boxes_lb, info, clip=True)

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
