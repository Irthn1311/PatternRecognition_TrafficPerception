import json

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from perception_core.contracts import Detection, FrameIdentity
from perception_core.detectors import iou, letterbox, pixel_box
from perception_core.full_frame import merged_boxes
from perception_core.tracking import Tracker
from project1_api.app import create_app
from project1_api.traffic import FrameMeta, Sessions
from project3_ml.m2.det_metrics import match
from project3_ml.m2.detection_data import verify_box


def identity(i, episode="episode", source="camera"):
    return FrameIdentity(episode_id=episode, source=source, frame_id=i, captured_monotonic_s=1. + i * .1)


def lamp(box=(0, 0, 12, 10), label="red"):
    return Detection(bbox_xyxy_px=box, coarse_class="traffic_light", detector_score=.9, model_id="test",
                     classifier_label=label, classifier_score=.95 if label else None,
                     classifier_status="known" if label else "unknown")


def test_letterbox_inverse_and_border_clipping():
    image = Image.new("RGB", (1360, 800))
    result, transform = letterbox(image)
    assert result.size == (640, 384)
    box = (5, 8, 21, 34)
    assert transform.inverse(transform.forward(box)) == pytest.approx(box)
    assert pixel_box((-2.1, 1.5, 9.1, 12.8), 10, 10) == (0, 1, 10, 10)
    assert pixel_box((10, 0, 12, 2), 10, 10) is None
    with pytest.raises(ValueError):
        verify_box([0, 2, 11, 8], 10, 10)


def test_dedup_preserves_other_signs_and_lights():
    box = [0, 0, 20, 20]
    d0 = [{"xyxy": box, "class": "stop_sign", "score": .9},
          {"xyxy": [30, 0, 50, 20], "class": "stop_sign", "score": .83},
          {"xyxy": box, "class": "traffic_light", "score": .7}]
    d1 = [{"xyxy": box, "class": "traffic_sign", "score": .8}]
    combined = merged_boxes(d0, d1, {"stop_sign": .25, "traffic_sign": .25, "traffic_light": .2})
    assert sum(row["class"] == "traffic_sign" for row in combined) == 2
    assert combined[1]["score"] == .8 and combined[-1]["class"] == "traffic_light"


def test_tracking_green_confirmation_and_contradiction():
    tracker = Tracker()
    red, _ = tracker.update(identity(0), (lamp(), lamp((30, 0, 42, 10), "green")))
    assert red[0].track_id != red[1].track_id
    out = None
    for i in (1, 2, 3):
        _, out = tracker.update(identity(i), (lamp(label="green"), lamp((30, 0, 42, 10), "green")))
        assert out[0]["label"] == ("green" if i == 3 else None)
    _, out = tracker.update(identity(4), (lamp(),))
    assert out[0]["label"] == "red" and not out[1]["observed"] and out[1]["label"] is None
    later, out = tracker.update(identity(5), (lamp(label=None), lamp((30, 0, 42, 10), "green")))
    assert later[1].track_id == red[1].track_id and out[1]["label"] is None


def test_frame_order_gaps_and_episode_reset():
    tracker = Tracker()
    before, _ = tracker.update(identity(10), (lamp(),))
    for frame in (identity(10), identity(9), identity(11, episode="other"), identity(11, source="other")):
        with pytest.raises(ValueError):
            tracker.update(frame, ())
    after, _ = tracker.update(identity(17), (lamp(),))
    assert after[0].track_id != before[0].track_id
    tracker.reset()
    tracker.update(identity(0, episode="other"), ())


def test_session_sources_and_identical_ids_are_isolated():
    pool = Sessions(capacity=2, ttl=60)
    pool.apply(identity(8, source="A"), (lamp(),))
    pool.apply(identity(0, source="B"), (lamp(),))
    with pytest.raises(ValueError):
        pool.apply(identity(6, source="A"), ())
    pool.apply(identity(0, source="A"), (), reset=True)
    assert len(pool.values) == 2


def test_gt_is_not_public_metadata():
    with pytest.raises(ValueError):
        FrameMeta.model_validate_json(json.dumps({"episode_id": "ep", "frame_id": 1, "source": "cam", "gt": []}))


def test_missing_pipeline_and_light_fail_closed(tmp_path, monkeypatch):
    monkeypatch.setenv("TRAFFIC_M2_FREEZE", str(tmp_path / "missing.json"))
    with TestClient(create_app(tmp_path / "no-sign.pt")) as client:
        assert client.get("/models").json()["full_frame"]["status"] == "missing"
        for endpoint in ("/analyze/image", "/predict/light"):
            assert client.post(endpoint, files={"file": ("fixture.png", b"fixture")}).status_code == 503


def test_one_to_one_and_crowd_accounting():
    category = "traffic_light"
    ground = [{"id": 1, "boxes": [{"xyxy": [0, 0, 10, 10], "class": category},
                                 {"xyxy": [30, 30, 50, 50], "class": category, "crowd": True}]}]
    pred = {1: [{"xyxy": box, "class": category, "score": score} for box, score in [
        ([1, 1, 9, 9], .9), ([0, 0, 10, 10], .8), ([35, 35, 43, 42], .7)]]}
    result = match(ground, pred, [category], {category: 0})[category]
    assert iou([1, 1, 9, 9], [0, 0, 10, 10]) == .64
    assert (result["tp"], result["fp"], result["crowd_ignored"], result["gt"]) == (1, 1, 1, 1)
