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
