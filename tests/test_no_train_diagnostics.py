import pytest

from project2_ui.simulator.ground_range import Calibration, estimate
from project2_ui.simulator.hazard_supervisor import HazardSupervisor


def camera():
    return Calibration((640, 360), (0., 0., 1.5), (1., 0., 0.),
                       (0., .004, 0.), (0., 0., -.004), (0., 0.), 0., 2.)


def detection(box=(300, 170, 340, 242), *, category="car", track=9):
    return {"coarse_class": category, "track_id": track, "bbox_xyxy_px": box}


def decide(policy, ticks, rows, *, response="x", episode="e", calibration=None, base=.5):
    return policy.decide(calibration=camera() if calibration is None else calibration,
                         rows=rows, stamp=ticks * .3, speed=3., packet_hash="x", response_hash=response,
                         episode=episode, base_action=base)


def test_projected_ground_metric_and_uncertainty():
    point = camera().ground(320, 230)
    assert point == pytest.approx((7.5, 0.))
    result = estimate(camera(), detection())
    assert result.status == "valid"
    assert result.gap_m == pytest.approx(1.5 / (.004 * 62) - 2.)
    assert result.lateral_m[0] < 0 < result.lateral_m[1]
    assert result.uncertainty_m > 0


@pytest.mark.parametrize("bbox,status", [((0, 170, 40, 220), "truncated_or_small"),
                                         ((300, 152, 340, 178), "invalid_ray"),
                                         ((300, 160, 340, 192), "out_of_range")])
def test_ground_range_rejects_invalid_geometry(bbox, status):
    assert estimate(camera(), detection(bbox)).status == status


def test_lead_hold_survives_drop_and_releases_after_two_matching_clear_frames():
    policy = HazardSupervisor(minimum_deceleration=2., corridor_half_width=1.)
    lead = detection()
    other_lane = detection((508, 170, 558, 242))
    assert decide(policy, 0, [lead])[:2] == (-1., "brake_for_lead")
    assert decide(policy, 1, [])[:2] == (-1., "hazard_unknown_hold")
    assert decide(policy, 2, [other_lane])[:2] == (-1., "hazard_unknown_hold")
    assert decide(policy, 3, [other_lane])[:2] == (.5, "base")


def test_wrong_hash_repeated_tick_and_new_episode():
    policy = HazardSupervisor(minimum_deceleration=2., corridor_half_width=1.)
    assert decide(policy, 0, [])[:2] == (.5, "base")
    assert decide(policy, 0, [])[:2] == (-1., "hazard_unknown_hold")
    assert decide(policy, 1, [], response="late")[:2] == (-1., "hazard_unknown_hold")
    assert decide(policy, 0, [], episode="new")[:2] == (.5, "base")


def test_pedestrian_in_corridor_overrides_base_throttle_and_truth_fields_are_irrelevant():
    baseline = detection(category="person")
    policy = HazardSupervisor(minimum_deceleration=2., corridor_half_width=1.)
    noisy = dict(baseline, actor_pose=[129., 80.], actor_id="arbitrary", ground_truth_distance=130.)
    a = decide(policy, 0, [baseline])
    b = decide(policy, 0, [noisy], episode="other")
    assert a == b
    assert a[:2] == (-1., "yield_to_person")


def test_lookup_preprocessing_matches_frozen_float32_normalization_bitwise():
    import numpy as np
    from PIL import Image
    from perception_core.fp32_preprocess import LookupPreprocess
    from project3_ml.tpnet.geometry import letterbox_image

    mean = np.array([.485, .446, .406], dtype=np.float32).reshape(3, 1, 1)
    std = np.array([.225, .224, .221], dtype=np.float32).reshape(3, 1, 1)
    rgb = np.arange(19 * 31 * 3, dtype=np.uint16).astype(np.uint8).reshape(19, 31, 3)
    image = Image.fromarray(rgb)
    for shape in ((32, 32), (64, 96), (192, 64)):
        canvas, info = letterbox_image(image, shape)
        expected = (np.asarray(canvas, dtype=np.float32).transpose(2, 0, 1) / 255.0 - mean) / std
        tensor, actual = LookupPreprocess(shape, mean, std)(image)
        assert actual == info
        assert tensor.numpy().strides == expected.strides
        assert np.array_equal(tensor.numpy(), expected)


def test_live_pins_runtime_policy_even_when_model_weights_match(monkeypatch):
    from project2_ui.simulator.m4_transport import ApiFailure, FREEZE_SHA, Perception

    client = Perception(8043)
    freeze = client.freeze
    registry = {
        "instance_id": "same-instance",
        "full_frame": {
            "profile": "m2f", "status": "ready", "device": "cuda", "precision": "FP32",
            "freeze_sha256": FREEZE_SHA, "models": freeze["models"], "model_versions": freeze["model_versions"],
            "execution": {"policy": "fp32-lookup"}, "thresholds": freeze["thresholds"],
        },
        **{family: {"status": "ready", "device": "cuda", "sha256": freeze["models"][family]["sha256"]}
           for family in ("sign", "light")},
    }
    monkeypatch.setattr(Perception, "request", lambda self, path: (registry, registry["instance_id"]))
    candidate = Perception(8043, execution_policy="fp32-lookup")
    try:
        with pytest.raises(ApiFailure, match="pinned"):
            client.registry()
        assert candidate.registry()["execution_policy"] == "fp32-lookup"
        registry["full_frame"].pop("execution")
        assert client.registry()["execution_policy"] == "fp32"
        with pytest.raises(ApiFailure, match="pinned"):
            candidate.registry()
        thresholds = registry["full_frame"]["thresholds"]
        registry["full_frame"]["thresholds"] = {**thresholds, "general": -1}
        with pytest.raises(ApiFailure, match="pinned"):
            client.registry()
    finally:
        client.http.close()
        candidate.http.close()


@pytest.mark.parametrize(
    ("profile", "device", "policy", "error"),
    [
        ("m2f", "cuda", "fp16-forward", "Use fp32 or fp32-lookup"),
        ("m2f", "cpu", "fp32-lookup", "requires the M2-F CUDA profile"),
        ("m2h", "cuda", "fp32-lookup", "requires the M2-F CUDA profile"),
    ],
)
def test_production_startup_rejects_unapproved_model_execution(monkeypatch, profile, device, policy, error):
    from fastapi.testclient import TestClient

    from project1_api.app import create_app

    monkeypatch.setenv("TRAFFIC_PERCEPTION_PROFILE", profile)
    monkeypatch.setenv("TRAFFIC_M2_DEVICE", device)
    monkeypatch.setenv("TRAFFIC_M2F_EXECUTION", policy)
    with pytest.raises(ValueError, match=error), TestClient(create_app()):
        pytest.fail("Unsupported execution configuration started")
