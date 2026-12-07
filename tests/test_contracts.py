import numpy as np
import pytest
from pydantic import ValidationError

from perception_core.contracts import Action, Detection, DetectionResult, Frame, FrameIdentity
from perception_core.contracts import EgoState, RouteGeometry, SceneState
from project2_ui.simulator.supervisor import Supervisor


def synthetic_identity(frame_id=0, episode="fixture-episode", captured=10.0, source="fixture-camera"):
    return FrameIdentity(episode_id=episode, frame_id=frame_id,
                         captured_monotonic_s=captured, source=source)


def test_frame_metadata_and_gt_exclusion():
    metadata = synthetic_identity().model_dump()
    rgb = np.zeros((3, 4, 3), dtype=np.uint8)
    frame = Frame(**metadata, width=4, height=3, sim_time_s=None, rgb=rgb)
    assert "rgb" not in frame.model_dump()
    for change in ({"rgb": rgb.astype(float)}, {"height": 2}, {"ground_truth": []}):
        with pytest.raises(ValidationError):
            Frame(**metadata, **({"width": 4, "height": 3, "sim_time_s": None, "rgb": rgb} | change))
    with pytest.raises(ValidationError):
        Frame(width=4, height=3, sim_time_s=None, rgb=rgb)


@pytest.mark.parametrize("change", [
    {"bbox_xyxy_px": (0, 0, 0, 2)}, {"bbox_xyxy_px": (-1, 0, 4, 2)},
    {"detector_score": 1.01}, {"detector_score": float("nan")},
    {"classifier_label": "fake"}, {"classifier_status": "known"},
])
def test_invalid_detection(change):
    values = dict(bbox_xyxy_px=(0, 0, 4, 2), detector_score=0.3, coarse_class="sign",
                  model_id="fixture-detector", classifier_status="unknown")
    with pytest.raises(ValidationError):
        Detection(**(values | change))


def test_detection_bounds_and_error():
    detection = Detection(bbox_xyxy_px=(0, 0, 4, 2), detector_score=1., coarse_class="sign",
                          model_id="fixture-detector", classifier_status="rejected", classifier_score=0.1)
    values = dict(frame=synthetic_identity(), width=4, height=2, model_versions=("fixture-detector",),
                  latency_ms=1., detections=(detection,), status="ok")
    assert DetectionResult(**values).detections == (detection,)
    for changes in ({"width": 3}, {"status": "error"}):
        with pytest.raises(ValidationError):
            DetectionResult(**(values | changes))
    assert DetectionResult(**(values | {"status": "error", "detections": ()})).status == "error"


@pytest.mark.parametrize("value", [1.01, -1.01, float("nan"), float("inf"), True])
def test_invalid_actions(value):
    with pytest.raises(ValidationError):
        Action(steering=value, throttle_brake=0.0)


def test_unknown_validation():
    with pytest.raises(ValidationError):
        SceneState(frame=synthetic_identity(), unknown=True, observed_label="red")


def test_synthetic_supervisor_red_hold_release_and_reset():
    supervisor = Supervisor()
    supervisor.reset("fixture-episode")
    action = Action(steering=0.2, throttle_brake=0.4)
    route = RouteGeometry(stop_line_distance_m=10.0)
    ego = EgoState(speed_mps=2.0, monotonic_s=10.1)

    def scene(identity, label, stale=False, signal="fixture-signal"):
        return SceneState(frame=identity, unknown=label is None, observed_label=label,
                          confidence=0.9 if label else None, association="matched", stale=stale,
                          relevant_signal_ids=(signal,))

    red = supervisor.evaluate(action, scene(synthetic_identity(), "red"), ego, route)
    assert red.intervention and red.applied_action == Action(steering=0.2, throttle_brake=-1.0)
    for frame, label, stale, status in (
        (synthetic_identity(1), None, False, "ok"),
        (synthetic_identity(2, captured=9.0), "green", False, "stale"),
        (synthetic_identity(2, "different"), "green", False, "cross_episode"),
        (synthetic_identity(2, source="different"), "green", False, "cross_source"),
        (synthetic_identity(2, captured=10.2), "green", False, "future"),
        (synthetic_identity(2), "green", True, "stale"),
        (synthetic_identity(1), "green", False, "out_of_order"),
    ):
        result = supervisor.evaluate(action, scene(frame, label, stale), ego, route)
        assert result.status == status and result.applied_action == red.applied_action
    other_green = scene(synthetic_identity(2), "green", signal="other-fixture-signal")
    assert supervisor.evaluate(action, other_green, ego, route).applied_action == red.applied_action
    assert supervisor.evaluate(action, scene(synthetic_identity(3), "green"), ego, route).applied_action == action
    supervisor.reset("next")
    assert supervisor.evaluate(action, scene(synthetic_identity(episode="next"), None), ego, route).applied_action == action
