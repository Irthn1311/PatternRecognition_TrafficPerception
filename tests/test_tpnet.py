"""Comprehensive unit tests for TPNet (H2): architecture, geometry, assignment, loss, checkpointing."""
import math
from pathlib import Path

from PIL import Image
import pytest
import torch

from project3_ml.tpnet.assign import assign_image_targets, select_level
from project3_ml.tpnet.config import COARSE_CLASSES, STRIDES, TPNET_M, TPNET_S, TPNET_S_P2
from project3_ml.tpnet.geometry import (
    decode_boxes,
    encode_boxes,
    forward_boxes,
    generate_tiles,
    inverse_boxes,
    letterbox_image,
    letterbox_info_only,
)
from project3_ml.tpnet.loss import TPNetLoss
from project3_ml.tpnet.model import TPNet, decode_predictions


def test_tpnet_shapes_and_param_counts():
    x = torch.randn(2, 3, 384, 640)
    m_s = TPNet(TPNET_S)
    m_p2 = TPNet(TPNET_S_P2)
    m_m = TPNet(TPNET_M)

    # Shared heads keep T0 and T1-T3 parameter count identical
    assert m_s.parameter_count() == m_p2.parameter_count()
    assert m_m.parameter_count() > m_s.parameter_count()

    outs_s = m_s(x)
    assert set(outs_s.keys()) == {0, 1, 2, 3}
    for lvl, s in enumerate(STRIDES):
        cls, reg = outs_s[lvl]
        assert cls.shape == (2, len(COARSE_CLASSES), 384 // s, 640 // s)
        assert reg.shape == (2, 4, 384 // s, 640 // s)
        assert torch.isfinite(cls).all() and torch.isfinite(reg).all()

    outs_p2 = m_p2(x)
    assert set(outs_p2.keys()) == {0}
    assert outs_p2[0][0].shape == (2, len(COARSE_CLASSES), 96, 160)


def test_geometry_encode_decode_and_letterbox_roundtrip():
    img = Image.new("RGB", (1360, 800), (50, 60, 70))
    canvas, info = letterbox_image(img, (960, 576))
    assert canvas.size == (960, 576)

    orig_boxes = torch.tensor([
        [10.0, 20.0, 42.0, 52.0],
        [0.0, 0.0, 12.0, 12.0],
        [1300.0, 740.0, 1360.0, 800.0],
        [400.0, 200.0, 405.0, 220.0],  # thin small box
    ], dtype=torch.float32)
    lb_boxes = forward_boxes(orig_boxes, info)
    recovered = inverse_boxes(lb_boxes, info, clip=True)
    assert torch.allclose(orig_boxes, recovered, atol=1e-4)

    # Encode / decode roundtrip across strides
    for stride in STRIDES:
        qx = torch.tensor([100.0, 10.0, 900.0, 300.0])
        qy = torch.tensor([100.0, 10.0, 500.0, 150.0])
        deltas = encode_boxes(lb_boxes, qx, qy, stride)
        decoded = decode_boxes(deltas, qx, qy, stride)
        assert torch.allclose(lb_boxes, decoded, atol=1e-3)


def test_level_selection_scale_and_short_side():
    # Elongated thin box: w=6, h=120 -> d=sqrt(720)=26.8 -> P2; w=12, h=200 -> d=49 -> T1=P3(s=8), min=12/8=1.5<2 -> T2=P2(s=4)
    assert select_level(12.0, 200.0, "T0")[0] == 0
    assert select_level(12.0, 200.0, "T1")[0] == 1
    assert select_level(12.0, 200.0, "T2")[0] == 0
    # Very small box 4x6: min(4,6)/4 = 1.0 < 2.0 -> flagged unresolvable even at P2
    lvl, unres = select_level(4.0, 6.0, "T2")
    assert lvl == 0 and unres is True


def test_assignment_coincident_and_cross_class_collision():
    info = letterbox_info_only((640, 384), (640, 384))
    shapes = {lvl: (384 // s, 640 // s) for lvl, s in enumerate(STRIDES)}
    # Two GT boxes at exact same center with DIFFERENT classes
    boxes = torch.tensor([
        [100.0, 100.0, 116.0, 116.0],
        [100.0, 100.0, 116.0, 116.0],
    ], dtype=torch.float32)
    labels = torch.tensor([0, 6], dtype=torch.int64)

    # T2 single-positive must NOT assign both to the same cell (1 collision, 1 matched)
    tgts_t2, stats_t2 = assign_image_targets(boxes, labels, info, shapes, variant="T2")
    assert stats_t2.matched_gt == 1 and stats_t2.collisions == 1 and stats_t2.unmatched_gt == 1

    # T3 coverage-first bipartite matching assigns BOTH GTs to distinct nearby cells!
    tgts_t3, stats_t3 = assign_image_targets(boxes, labels, info, shapes, variant="T3", k_max=3)
    assert stats_t3.matched_gt == 2 and stats_t3.unmatched_gt == 0
    # Verify uniqueness of (y, x) across all positives on level 0
    coords = list(zip(tgts_t3[0].pos_y.tolist(), tgts_t3[0].pos_x.tolist()))
    assert len(coords) == len(set(coords)), "Duplicate (y, x) assigned across GTs!"


def test_assignment_hall_deficient_and_greedy_counterexample():
    # 3x3 neighborhood has at most 9 cells; 12 identical-center small boxes -> Hall-deficient, max 9 matched
    info = letterbox_info_only((640, 384), (640, 384))
    shapes = {lvl: (384 // s, 640 // s) for lvl, s in enumerate(STRIDES)}
    boxes = torch.tensor([[100.0, 100.0, 112.0, 112.0]] * 12, dtype=torch.float32)
    labels = torch.zeros(12, dtype=torch.int64)
    tgts, stats = assign_image_targets(boxes, labels, info, shapes, variant="T3", k_max=3)
    assert stats.matched_gt == 9 and stats.unmatched_gt == 3
    coords = list(zip(tgts[0].pos_y.tolist(), tgts[0].pos_x.tolist()))
    assert len(coords) == len(set(coords)) == 9

    # Deterministic repeatability
    tgts2, stats2 = assign_image_targets(boxes, labels, info, shapes, variant="T3", k_max=3)
    assert torch.equal(tgts[0].pos_y, tgts2[0].pos_y)
    assert torch.equal(tgts[0].pos_x, tgts2[0].pos_x)
    assert stats.summary() == stats2.summary()


def test_loss_partial_annotation_and_ignore_mask_invariance():
    info = letterbox_info_only((640, 384), (640, 384))
    shapes = {lvl: (384 // s, 640 // s) for lvl, s in enumerate(STRIDES)}
    boxes = torch.tensor([[100.0, 100.0, 120.0, 120.0]], dtype=torch.float32)
    labels = torch.tensor([6], dtype=torch.int64)  # traffic_sign only
    tgts, _ = assign_image_targets(boxes, labels, info, shapes, variant="T3")

    torch.manual_seed(0)
    outputs = {
        lvl: (torch.randn(1, len(COARSE_CLASSES), h, w), torch.randn(1, 4, h, w))
        for lvl, (h, w) in shapes.items()
    }
    # Only class 6 (traffic_sign) is annotated; classes 0..5, 7 are unannotated
    class_mask = torch.tensor([[0, 0, 0, 0, 0, 0, 1, 0]], dtype=torch.float32)
    ignore_boxes = [torch.tensor([[300.0, 200.0, 400.0, 300.0]], dtype=torch.float32)]

    criterion = TPNetLoss()
    base = criterion(outputs, [tgts], [info], class_mask, ignore_boxes)

    # Perturb logits of unannotated classes -> loss MUST NOT change
    outputs_pert_cls = {
        lvl: (cls.clone(), reg.clone()) for lvl, (cls, reg) in outputs.items()
    }
    for lvl in shapes:
        outputs_pert_cls[lvl][0][:, :6, :, :] += 10.0
        outputs_pert_cls[lvl][0][:, 7:, :, :] -= 10.0
    pert1 = criterion(outputs_pert_cls, [tgts], [info], class_mask, ignore_boxes)
    assert torch.allclose(base["loss"], pert1["loss"], atol=1e-6)

    # Perturb logits strictly inside ignore region -> loss MUST NOT change
    outputs_pert_ign = {
        lvl: (cls.clone(), reg.clone()) for lvl, (cls, reg) in outputs.items()
    }
    # Center of ignore box [300..400, 200..300] at P2 (stride 4) is y=62, x=87
    outputs_pert_ign[0][0][:, 6, 62, 87] += 15.0
    pert2 = criterion(outputs_pert_ign, [tgts], [info], class_mask, ignore_boxes)
    assert torch.allclose(base["loss"], pert2["loss"], atol=1e-6)


def test_loss_empty_image_finite_gradient():
    info = letterbox_info_only((640, 384), (640, 384))
    shapes = {lvl: (384 // s, 640 // s) for lvl, s in enumerate(STRIDES)}
    tgts, stats = assign_image_targets(
        torch.zeros((0, 4), dtype=torch.float32),
        torch.zeros((0,), dtype=torch.int64),
        info,
        shapes,
        variant="T3",
    )
    assert stats.total_gt == 0
    model = TPNet(TPNET_S)
    x = torch.randn(1, 3, 384, 640)
    outs = model(x)
    criterion = TPNetLoss()
    res = criterion(outs, [tgts], [info], torch.ones((1, len(COARSE_CLASSES))), [None])
    assert torch.isfinite(res["loss"])
    assert res["giou_loss"].item() == 0.0 and res["reg_loss"].item() == 0.0
    res["loss"].backward()
    assert torch.isfinite(model.head.cls_pred.weight.grad).all()
    assert model.head.cls_pred.weight.grad.abs().sum().item() > 0.0


def test_checkpoint_strict_roundtrip(tmp_path: Path):
    torch.manual_seed(123)
    m1 = TPNet(TPNET_S).eval()
    x = torch.randn(1, 3, 256, 256)
    with torch.no_grad():
        out1 = m1(x)
    ckpt = tmp_path / "tpnet_test.pt"
    torch.save({"state_dict": m1.state_dict(), "config": TPNET_S.to_dict()}, ckpt)
    loaded = torch.load(ckpt, map_location="cpu", weights_only=True)
    m2 = TPNet(TPNET_S).eval()
    m2.load_state_dict(loaded["state_dict"], strict=True)
    with torch.no_grad():
        out2 = m2(x)
    for lvl in out1:
        assert torch.allclose(out1[lvl][0], out2[lvl][0], atol=0.0)
        assert torch.allclose(out1[lvl][1], out2[lvl][1], atol=0.0)


def test_tile_generation_complete_coverage():
    tiles = generate_tiles(1280, 720, tile_size=640, overlap=0.2)
    assert len(tiles) >= 4
    # Check corners covered
    assert any(x1 == 0 and y1 == 0 for x1, y1, _, _ in tiles)
    assert any(x2 == 1280 and y2 == 720 for _, _, x2, y2 in tiles)


def test_decode_predictions_smoke():
    model = TPNet(TPNET_S).eval()
    info = letterbox_info_only((1280, 720), (640, 384))
    with torch.no_grad():
        outs = model(torch.randn(1, 3, 384, 640))
    preds = decode_predictions(outs, [info], score_thresh=0.001, max_det=50)
    assert len(preds) == 1
    assert preds[0]["boxes"].shape[1] == 4
