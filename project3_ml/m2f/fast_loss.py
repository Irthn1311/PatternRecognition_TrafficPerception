"""Vectorized FP32 TPNet Loss with optional IoU-Quality head (4 level-level batched calls instead of 64 loops)."""
import torch
import torch.nn.functional as F

from project3_ml.tpnet.config import STRIDES
from project3_ml.tpnet.geometry import decode_boxes
from project3_ml.tpnet.loss import generalized_box_iou_diag


def box_iou_diag(boxes1: torch.Tensor, boxes2: torch.Tensor) -> torch.Tensor:
    """Element-wise standard IoU in [0, 1] between aligned (N, 4) xyxy boxes (FP32)."""
    b1 = boxes1.float()
    b2 = boxes2.float()
    x1 = torch.maximum(b1[:, 0], b2[:, 0])
    y1 = torch.maximum(b1[:, 1], b2[:, 1])
    x2 = torch.minimum(b1[:, 2], b2[:, 2])
    y2 = torch.minimum(b1[:, 3], b2[:, 3])
    inter = (x2 - x1).clamp(min=0.0) * (y2 - y1).clamp(min=0.0)
    area1 = (b1[:, 2] - b1[:, 0]).clamp(min=1e-6) * (b1[:, 3] - b1[:, 1]).clamp(min=1e-6)
    area2 = (b2[:, 2] - b2[:, 0]).clamp(min=1e-6) * (b2[:, 3] - b2[:, 1]).clamp(min=1e-6)
    union = (area1 + area2 - inter).clamp(min=1e-6)
    return (inter / union).clamp(0.0, 1.0)


class FastTPNetLoss(torch.nn.Module):
    """Batch-vectorized FP32 Focal + GIoU + SmoothL1 + optional detached IoU-Quality loss.

    Mathematically equivalent to TPNetLoss when w_qual=0 or qual_logits is absent.
    """
    def __init__(
        self,
        alpha: float = 0.25,
        gamma: float = 2.0,
        w_cls: float = 1.0,
        w_giou: float = 2.0,
        w_reg: float = 0.5,
        w_qual: float = 0.5,
        smooth_l1_beta: float = 0.11,
    ):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.w_cls = w_cls
        self.w_giou = w_giou
        self.w_reg = w_reg
        self.w_qual = w_qual
        self.smooth_l1_beta = smooth_l1_beta

    def forward(
        self,
        outputs: dict[int, tuple[torch.Tensor, ...]],
        packed_levels: dict[int, dict[str, torch.Tensor]],
        class_masks: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        first_cls = next(iter(outputs.values()))[0]
        device = first_cls.device
        batch_size, num_classes = first_cls.shape[0], first_cls.shape[1]
        c_mask = class_masks.to(device=device, dtype=torch.float32, non_blocking=True).view(batch_size, num_classes, 1, 1)

        cls_loss_sum = torch.zeros((), dtype=torch.float32, device=device)
        giou_loss_sum = torch.zeros((), dtype=torch.float32, device=device)
        reg_loss_sum = torch.zeros((), dtype=torch.float32, device=device)
        qual_loss_sum = torch.zeros((), dtype=torch.float32, device=device)
        matched_gt_total = torch.zeros((), dtype=torch.float32, device=device)

        for lvl, lvl_out in outputs.items():
            stride = float(STRIDES[lvl])
            cls_logits = lvl_out[0].float()  # (B, C, H, W)
            reg_deltas = lvl_out[1].float()  # (B, 4, H, W)
            qual_logits = lvl_out[2].float() if len(lvl_out) >= 3 else None

            pack = packed_levels[lvl]
            spatial_mask = pack["spatial_mask"].to(device=device, dtype=torch.float32, non_blocking=True).unsqueeze(1)  # (B, 1, H, W)
            elem_weight = c_mask * spatial_mask  # (B, C, H, W)
            target_cls = torch.zeros_like(cls_logits)

            pb = pack["pos_b"]
            if pb.numel() > 0:
                pb = pb.to(device=device, non_blocking=True)
                py = pack["pos_y"].to(device=device, non_blocking=True)
                px = pack["pos_x"].to(device=device, non_blocking=True)
                pc = pack["pos_cls"].to(device=device, non_blocking=True)
                pw = pack["pos_weight"].to(device=device, non_blocking=True)
                pbox = pack["pos_box"].to(device=device, non_blocking=True)
                pdelta = pack["pos_delta"].to(device=device, non_blocking=True)

                matched_gt_total = matched_gt_total + pw.sum()

                # Verified positives are always valid regardless of ignore mask
                target_cls[pb, pc, py, px] = 1.0
                elem_weight[pb, pc, py, px] = pw

                # Vectorized FP32 box regression
                pred_deltas = reg_deltas[pb, :, py, px]  # (P, 4)
                qx = (px.float() + 0.5) * stride
                qy = (py.float() + 0.5) * stride
                pred_boxes = decode_boxes(pred_deltas, qx, qy, stride)
                giou = generalized_box_iou_diag(pred_boxes, pbox)
                giou_loss_sum = giou_loss_sum + ((1.0 - giou) * pw).sum()
                sl1 = F.smooth_l1_loss(pred_deltas, pdelta, beta=self.smooth_l1_beta, reduction="none").sum(dim=-1)
                reg_loss_sum = reg_loss_sum + (sl1 * pw).sum()

                # Detached IoU-Quality loss on assigned positives (FP32)
                if qual_logits is not None and self.w_qual > 0.0:
                    pred_q = qual_logits[pb, 0, py, px]  # (P,)
                    with torch.no_grad():
                        target_q = box_iou_diag(pred_boxes.detach(), pbox)
                    q_bce = F.binary_cross_entropy_with_logits(pred_q, target_q, reduction="none")
                    qual_loss_sum = qual_loss_sum + (q_bce * pw).sum()

            # Vectorized FP32 Binary Focal BCE across entire batch on this level
            bce = F.binary_cross_entropy_with_logits(cls_logits, target_cls, reduction="none")
            p = torch.sigmoid(cls_logits)
            pt = target_cls * p + (1.0 - target_cls) * (1.0 - p)
            alpha_t = target_cls * self.alpha + (1.0 - target_cls) * (1.0 - self.alpha)
            focal = alpha_t * ((1.0 - pt).clamp(min=0.0) ** self.gamma) * bce
            cls_loss_sum = cls_loss_sum + (focal * elem_weight).sum()

        denom = matched_gt_total.clamp(min=1.0)
        l_cls = cls_loss_sum / denom
        l_giou = giou_loss_sum / denom
        l_reg = reg_loss_sum / denom
        l_qual = qual_loss_sum / denom
        total = self.w_cls * l_cls + self.w_giou * l_giou + self.w_reg * l_reg + self.w_qual * l_qual
        return {
            "loss": total,
            "cls_loss": l_cls.detach(),
            "giou_loss": l_giou.detach(),
            "reg_loss": l_reg.detach(),
            "qual_loss": l_qual.detach(),
            "matched_gt": matched_gt_total.detach(),
        }
