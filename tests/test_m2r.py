import pytest
from fastapi.testclient import TestClient

from perception_core.contracts import Detection, FrameIdentity
from perception_core.detectors import iou, pixel_box
from perception_core.full_frame import merged_boxes
from perception_core.refinement import budget
from perception_core.refinement_models import resize_image, tile_geometry
from perception_core.tracking import Tracker
from project1_api.app import create_app
from project1_api.traffic import FrameMeta, Sessions


def identity(frame_id,timestamp,source="road"):
    return FrameIdentity(episode_id="trial",source=source,frame_id=frame_id,captured_monotonic_s=timestamp)


def light(label="green",box=(10,10,20,35)):
    return Detection(bbox_xyxy_px=box,coarse_class="traffic_light",detector_score=.25,model_id="test",
                     classifier_status="known" if label else "unknown",
                     classifier_label=label,classifier_score=.9 if label else None)


def test_box_budget_reserves_fine_families_in_crowded_scene():
    candidates=([{"class":"car"}]*110 + [{"class":"traffic_light"}]*20 + [{"class":"traffic_sign"}]*18)
    kept,classified,counts=budget(candidates)
    assert len(kept)==100 and len(classified)==32
    assert set(range(110,126)) <= classified and set(range(130,146)) <= classified
    assert counts["traffic_sign"]["roi_cap_skipped"]==2
    assert counts["traffic_light"]["roi_cap_skipped"]==4


def test_observed_gaps_and_coverage_checks():
    tracker=Tracker(allow_id_gaps=True)
    for i,(idx,seconds) in enumerate(((4,1.),(7,1.12),(30,1.28))):
        _,states=tracker.update(identity(idx,seconds),(light(),))
        assert states[0]["label"]==("green" if i==2 else None)
    assert states[0]["evidence_span_s"]==pytest.approx(.28)
    _,states=tracker.update(identity(31,1.36),())
    assert states[0]["observed"] is False and states[0]["label"] is None
    _,states=tracker.update(identity(34,1.5),(light(),))
    assert states[0]["accepted_observations"]==1
    _,states=tracker.update(identity(37,1.91),(light(),))
    assert states[0]["accepted_observations"]==1
    _,states=tracker.update(identity(39,2.01),(light(None),))
    assert states[0]["accepted_observations"]==0


def test_each_light_has_independent_votes_and_red_interrupts():
    tracker=Tracker(allow_id_gaps=True)
    for i in range(3):
        _,states=tracker.update(identity(i*2,1.+i*.1),(light(),light("red",(50,10,60,35))))
    assert [x["label"] for x in states]==["green","red"]
    _,states=tracker.update(identity(7,1.4),(light("red"),light("green",(50,10,60,35))))
    assert [x["label"] for x in states]==["red",None]


def test_timestamp_policy_and_session_domains():
    assert FrameMeta(episode_id="e",source="s",frame_id=10,source_fps=5.,clock_domain="media").source_fps==5.
    with pytest.raises(ValueError):
        FrameMeta(episode_id="e",source="s",frame_id=10,source_timestamp_s=1.)
    with pytest.raises(ValueError):
        FrameMeta(episode_id="e",source="s",frame_id=10,source_fps=5.,clock_domain="host_monotonic")
    with pytest.raises(ValueError):
        FrameMeta(episode_id="e",source="s",frame_id=10,source_timestamp_s=float("nan"),clock_domain="media")
    pool=Sessions(capacity=2,refined=True)
    pool.apply(identity(0,1.),(),domain="media")
    with pytest.raises(ValueError):
        pool.apply(identity(1,2.),(),domain="host_monotonic")
    pool.apply(identity(0,1.),(),reset=True,domain="host_monotonic")


def test_profile_selection_fails_closed(tmp_path,monkeypatch):
    monkeypatch.setenv("TRAFFIC_PERCEPTION_PROFILE","m2r")
    monkeypatch.setenv("TRAFFIC_M2R_FREEZE",str(tmp_path/"absent.json"))
    with TestClient(create_app(tmp_path/"none.pt")) as client:
        status=client.get("/models").json()
        assert status["full_frame"]["profile"]=="m2r"
        assert status["full_frame"]["status"]=="missing"
        result=client.post("/analyze/image",files={"file":("dummy.png",b"x")})
        assert result.status_code==503


def test_letterbox_inverse_tiles_and_shared_iou_boundary():
    from PIL import Image

    picture = Image.new("RGB", (1280, 720))
    _, transform = resize_image(picture, (960, 576))
    box = [100.2, 210.3, 107.4, 239.0]
    assert transform.inverse(transform.forward(box)) == pytest.approx(box)
    left, right = tile_geometry(picture.size)
    assert left[0] == 0 and right[2] == picture.width and left[2] > right[0]
    box0, box1 = (0, 0, 10, 10), (0, 0, 5, 10)
    assert iou(box0, box1) == iou(pixel_box(box0, 20, 20), pixel_box(box1, 20, 20)) == .5
    stop = {"class":"stop_sign", "xyxy":box1, "score":.8}
    sign = {"class":"traffic_sign", "xyxy":box0, "score":.7}
    assert merged_boxes([stop], [sign], {"stop_sign":.5, "traffic_sign":.5}) == [sign]
