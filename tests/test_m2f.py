"""Unit tests for M2-F: TPNetQuality, FastTPNetLoss parity, clipped-box ignore, and strict loading."""
from pathlib import Path

from PIL import Image
import torch

from project3_ml.m2f.fast_dataset import FastTPNetDataset, fast_collate
from project3_ml.m2f.fast_loss import FastTPNetLoss
from project3_ml.m2f.model_f import TPNetQuality, decode_predictions_f
from project3_ml.tpnet.assign import assign_image_targets
from project3_ml.tpnet.config import COARSE_CLASSES, STRIDES, TPNET_S
from project3_ml.tpnet.geometry import letterbox_info_only
from project3_ml.tpnet.loss import TPNetLoss
from project3_ml.tpnet.model import TPNet, decode_predictions


def test_quality_beta_zero_exact_parity_with_m2h():
    torch.manual_seed(7)
    base = TPNet(TPNET_S).eval()
    qual = TPNetQuality(TPNET_S).eval()
    qual.load_state_dict(base.state_dict(), strict=False)

    x = torch.randn(2, 3, 256, 256)
    infos = [letterbox_info_only((640, 480), (256, 256)), letterbox_info_only((640, 480), (256, 256))]
    with torch.no_grad():
        out_b = base(x)
        out_q = qual(x)
    pred_b = decode_predictions(out_b, infos, score_thresh=0.01, nms_thresh=0.5, max_det=50)
    pred_q0 = decode_predictions_f(out_q, infos, score_thresh=0.01, nms_thresh=0.5, max_det=50, qual_beta=0.0)
    for b in range(2):
        assert torch.allclose(pred_b[b]["boxes"], pred_q0[b]["boxes"], atol=1e-6)
        assert torch.allclose(pred_b[b]["scores"], pred_q0[b]["scores"], atol=1e-6)
        assert torch.equal(pred_b[b]["labels"], pred_q0[b]["labels"])


def test_fast_loss_exact_numerical_parity_with_reference_loss():
    torch.manual_seed(42)
    info = letterbox_info_only((640, 384), (640, 384))
    shapes = {lvl: (384 // s, 640 // s) for lvl, s in enumerate(STRIDES)}
    boxes = torch.tensor([[80.0, 60.0, 140.0, 120.0], [300.0, 180.0, 330.0, 210.0]], dtype=torch.float32)
    labels = torch.tensor([0, 2], dtype=torch.int64)
    ign = torch.tensor([[450.0, 250.0, 520.0, 320.0]], dtype=torch.float32)

    tgts, _ = assign_image_targets(boxes, labels, info, shapes, variant="T3", k_max=3)
    outputs = {
        lvl: (torch.randn(1, len(COARSE_CLASSES), h, w, requires_grad=True),
              torch.randn(1, 4, h, w, requires_grad=True))
        for lvl, (h, w) in shapes.items()
    }
    class_mask = torch.tensor([[1, 1, 1, 1, 1, 1, 0, 0]], dtype=torch.float32)

    ref_crit = TPNetLoss()
    ref_out = ref_crit(outputs, [tgts], [info], class_mask, [ign])

    # Build packed_levels for FastTPNetLoss
    from project3_ml.m2f.fast_dataset import _spatial_valid_not_ignored
    packed = {}
    for lvl, (h, w) in shapes.items():
        t = tgts[lvl]
        n = t.pos_y.numel()
        packed[lvl] = {
            "spatial_mask": _spatial_valid_not_ignored(h, w, STRIDES[lvl], info, ign).unsqueeze(0),
            "pos_b": torch.zeros((n,), dtype=torch.int64),
            "pos_y": t.pos_y, "pos_x": t.pos_x, "pos_cls": t.pos_cls,
            "pos_box": t.pos_box, "pos_delta": t.pos_delta, "pos_weight": t.pos_weight,
        }
    fast_crit = FastTPNetLoss(w_qual=0.0)
    fast_out = fast_crit(outputs, packed, class_mask)

    assert torch.allclose(ref_out["loss"], fast_out["loss"], atol=1e-5)
    assert torch.allclose(ref_out["cls_loss"], fast_out["cls_loss"], atol=1e-5)
    assert torch.allclose(ref_out["giou_loss"], fast_out["giou_loss"], atol=1e-5)
    assert torch.allclose(ref_out["reg_loss"], fast_out["reg_loss"], atol=1e-5)


def test_quality_loss_detached_target_and_finite_grad():
    torch.manual_seed(99)
    model = TPNetQuality(TPNET_S)
    x = torch.randn(2, 3, 256, 256)
    outs = model(x)
    info = letterbox_info_only((256, 256), (256, 256))
    shapes = {lvl: (256 // s, 256 // s) for lvl, s in enumerate(STRIDES)}
    tgts0, _ = assign_image_targets(torch.tensor([[40., 40., 100., 100.]]), torch.tensor([2]), info, shapes, variant="T3")
    tgts1, _ = assign_image_targets(torch.zeros((0, 4)), torch.zeros((0,), dtype=torch.int64), info, shapes, variant="T3")

    from project3_ml.m2f.fast_dataset import _spatial_valid_not_ignored
    items = [
        {"id": 0, "image": x[0], "info": info, "class_mask": torch.ones(len(COARSE_CLASSES)), "targets": tgts0,
         "spatial_masks": {l: _spatial_valid_not_ignored(h, w, STRIDES[l], info, None) for l, (h, w) in shapes.items()}},
        {"id": 1, "image": x[1], "info": info, "class_mask": torch.ones(len(COARSE_CLASSES)), "targets": tgts1,
         "spatial_masks": {l: _spatial_valid_not_ignored(h, w, STRIDES[l], info, None) for l, (h, w) in shapes.items()}},
    ]
    batch = fast_collate(items)
    crit = FastTPNetLoss(w_qual=0.5)
    res = crit(outs, batch["packed_levels"], batch["class_masks"])
    assert torch.isfinite(res["loss"]) and torch.isfinite(res["qual_loss"])
    assert res["qual_loss"].item() > 0.0
    res["loss"].backward()
    assert model.qual_pred.weight.grad is not None and torch.isfinite(model.qual_pred.weight.grad).all()


def test_strict_load_from_m2h_checkpoint(tmp_path: Path):
    base = TPNet(TPNET_S)
    p = tmp_path / "m2h_dummy.pt"
    torch.save({"state_dict": base.state_dict(), "init_provenance": {"external_pretrained": False}}, p)
    q = TPNetQuality(TPNET_S)
    prov = q.load_from_m2h(p)
    assert prov["external_pretrained"] is False
    assert set(prov["newly_initialized_keys"]) == {"qual_pred.bias", "qual_pred.weight"}
