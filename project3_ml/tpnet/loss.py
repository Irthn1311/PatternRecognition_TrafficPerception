"""TPNet Loss: FP32 Binary Focal BCE + GIoU + SmoothL1 with partial-annotation & ignore masking."""
import torch
import torch.nn.functional as F

from project3_ml.tpnet.assign import LevelTargets
from project3_ml.tpnet.config import STRIDES
from project3_ml.tpnet.geometry import LetterboxInfo, decode_boxes, grid_centers, valid_center_mask


def generalized_box_iou_diag(boxes1: torch.Tensor, boxes2: torch.Tensor) -> torch.Tensor:
    """Element-wise GIoU between aligned (N, 4) xyxy boxes in FP32."""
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
    iou = inter / union

    cx1 = torch.minimum(b1[:, 0], b2[:, 0])
    cy1 = torch.minimum(b1[:, 1], b2[:, 1])
    cx2 = torch.maximum(b1[:, 2], b2[:, 2])
    cy2 = torch.maximum(b1[:, 3], b2[:, 3])
    c_area = ((cx2 - cx1).clamp(min=1e-6) * (cy2 - cy1).clamp(min=1e-6)).clamp(min=1e-6)
    return iou - (c_area - union) / c_area


def _spatial_ignore_mask(
    h: int,
    w: int,
    stride: int,
    ignore_boxes_lb: torch.Tensor | None,
    device: torch.device,
) -> torch.Tensor:
    """Boolean (H, W) mask True where grid center falls inside an ignore/crowd box."""
    mask = torch.zeros((h, w), dtype=torch.bool, device=device)
    if ignore_boxes_lb is None or ignore_boxes_lb.numel() == 0:
        return mask
    qx, qy = grid_centers(h, w, stride, device=device)  # (H, W)
    ib = ignore_boxes_lb.to(device=device, dtype=torch.float32)  # (M, 4)
    in_x = (qx.unsqueeze(0) >= ib[:, 0].view(-1, 1, 1)) & (qx.unsqueeze(0) <= ib[:, 2].view(-1, 1, 1))
    in_y = (qy.unsqueeze(0) >= ib[:, 1].view(-1, 1, 1)) & (qy.unsqueeze(0) <= ib[:, 3].view(-1, 1, 1))
    return (in_x & in_y).any(dim=0)


class TPNetLoss(torch.nn.Module):
    """Fixed-normalization FP32 loss across assignment ablations.

    - Classification: Binary Focal BCE (alpha=0.25, gamma=2.0) over valid, non-ignored,
      annotated-class locations. Positive cells for GT g get weight 1/n_g; verified positives
      are always valid regardless of ignore regions.
    - Regression: GIoU (1 - GIoU on decoded FP32 boxes) + SmoothL1 on encoded (dx, dy, tw, th),
      weighted by 1/n_g per positive cell.
    - Normalization: both cls and reg divide by max(total_matched_gt_in_batch, 1.0) so all-negative
      batches still receive finite classification gradients and zero regression loss.
    """
    def __init__(
        self,
        alpha: float = 0.25,
        gamma: float = 2.0,
        w_cls: float = 1.0,
        w_giou: float = 2.0,
        w_reg: float = 0.5,
        smooth_l1_beta: float = 0.11,
    ):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.w_cls = w_cls
        self.w_giou = w_giou
        self.w_reg = w_reg
        self.smooth_l1_beta = smooth_l1_beta

    def forward(
        self,
        outputs: dict[int, tuple[torch.Tensor, torch.Tensor]],
        batch_targets: list[dict[int, LevelTargets]],
        infos: list[LetterboxInfo],
        class_masks: torch.Tensor,
        ignore_boxes_list: list[torch.Tensor | None] | None = None,
    ) -> dict[str, torch.Tensor]:
        first_cls = next(iter(outputs.values()))[0]
        device = first_cls.device
        batch_size = first_cls.shape[0]
        num_classes = first_cls.shape[1]
        class_masks = class_masks.to(device=device, dtype=torch.float32)  # (B, C)

        cls_loss_sum = torch.zeros((), dtype=torch.float32, device=device)
        giou_loss_sum = torch.zeros((), dtype=torch.float32, device=device)
        reg_loss_sum = torch.zeros((), dtype=torch.float32, device=device)
        matched_gt_total = 0.0

        for b in range(batch_size):
            info = infos[b]
            c_mask = class_masks[b].view(num_classes, 1, 1)  # (C, 1, 1)
            ign_boxes = ignore_boxes_list[b] if ignore_boxes_list is not None else None

            for lvl, (cls_map, reg_map) in outputs.items():
                stride = STRIDES[lvl]
                cls_logits = cls_map[b].float()  # (C, H, W)
                reg_deltas = reg_map[b].float()  # (4, H, W)
                _, h, w = cls_logits.shape
                tgt = batch_targets[b][lvl]

                valid = valid_center_mask(h, w, stride, info, device=device)  # (H, W)
                ignored = _spatial_ignore_mask(h, w, stride, ign_boxes, device=device)  # (H, W)
                # Spatial mask: valid & not ignored
                spatial_mask = (valid & (~ignored)).float().unsqueeze(0)  # (1, H, W)
                elem_weight = c_mask * spatial_mask  # (C, H, W), 0 for unannotated classes or ignored/padded cells
                target_cls = torch.zeros((num_classes, h, w), dtype=torch.float32, device=device)

                n_pos = tgt.pos_y.numel()
                if n_pos > 0:
                    py = tgt.pos_y.to(device)
                    px = tgt.pos_x.to(device)
                    pc = tgt.pos_cls.to(device)
                    pw = tgt.pos_weight.to(device)
                    pbox = tgt.pos_box.to(device)
                    pdelta = tgt.pos_delta.to(device)

                    # Sum of 1/n_g over all positives == number of unique matched GTs on this level
                    matched_gt_total += float(pw.sum().item())

                    # Verified positives are ALWAYS valid (even if overlapping an ignore region)
                    target_cls[pc, py, px] = 1.0
                    elem_weight[pc, py, px] = pw

                    # Regression losses (FP32)
                    pred_deltas = reg_deltas[:, py, px].transpose(0, 1)  # (P, 4)
                    qx = (px.float() + 0.5) * float(stride)
                    qy = (py.float() + 0.5) * float(stride)
                    pred_boxes = decode_boxes(pred_deltas, qx, qy, stride)
                    giou = generalized_box_iou_diag(pred_boxes, pbox)
                    giou_loss_sum = giou_loss_sum + ((1.0 - giou) * pw).sum()
                    sl1 = F.smooth_l1_loss(pred_deltas, pdelta, beta=self.smooth_l1_beta, reduction="none").sum(dim=-1)
                    reg_loss_sum = reg_loss_sum + (sl1 * pw).sum()

                # Stable Binary Focal BCE in FP32
                bce = F.binary_cross_entropy_with_logits(cls_logits, target_cls, reduction="none")
                p = torch.sigmoid(cls_logits)
                pt = target_cls * p + (1.0 - target_cls) * (1.0 - p)
                alpha_t = target_cls * self.alpha + (1.0 - target_cls) * (1.0 - self.alpha)
                focal = alpha_t * ((1.0 - pt).clamp(min=0.0) ** self.gamma) * bce
                cls_loss_sum = cls_loss_sum + (focal * elem_weight).sum()

        denom = max(matched_gt_total, 1.0)
        l_cls = cls_loss_sum / denom
        l_giou = giou_loss_sum / denom
        l_reg = reg_loss_sum / denom
        total = self.w_cls * l_cls + self.w_giou * l_giou + self.w_reg * l_reg
        return {
            "loss": total,
            "cls_loss": l_cls.detach(),
            "giou_loss": l_giou.detach(),
            "reg_loss": l_reg.detach(),
            "matched_gt": torch.tensor(matched_gt_total, dtype=torch.float32, device=device),
        }
