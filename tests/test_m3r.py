from concurrent.futures import ThreadPoolExecutor

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from perception_core.contracts import FrameIdentity
from project1_api.app import create_app
from project1_api.traffic import FrameMeta, Sessions


def frame(index, episode="episode", stamp=None):
    return FrameIdentity(episode_id=episode, source="video", frame_id=index,
                         captured_monotonic_s=float(index if stamp is None else stamp))


def apply(sessions, identity, reset=False, domain="media"):
    expected = sessions.check(identity, reset, domain)
    return sessions.apply(identity, (), reset, domain, strict=True, expected=expected)


def test_strict_metadata_requires_initial_reset_only():
    fields = dict(episode_id="e", source="video", strict_session=True)
    assert FrameMeta(**fields, frame_id=0, reset=True).strict_session
    assert not FrameMeta(episode_id="e", source="video", frame_id=8).strict_session
    for index, reset in [(0, False), (1, True)]:
        with pytest.raises(ValidationError):
            FrameMeta(**fields, frame_id=index, reset=reset)


def test_expiry_eviction_and_legacy_continuation():
    now = [0.]
    sessions = Sessions(capacity=1, ttl=2, clock=lambda: now[0], refined=True)
    apply(sessions, frame(0), True)
    now[0] = 3.
    with pytest.raises(ValueError, match="expired or unavailable"):
        apply(sessions, frame(1))
    apply(sessions, frame(0, "second"), True)
    apply(sessions, frame(0, "third"), True)
    with pytest.raises(ValueError, match="expired or unavailable"):
        apply(sessions, frame(1, "second"))
    sessions.apply(frame(8, "legacy"), (), domain="media")
    sessions.apply(frame(9, "legacy"), (), domain="media")


def test_atomic_recheck_during_inference():
    now = [0.]
    sessions = Sessions(ttl=2, clock=lambda: now[0])
    apply(sessions, frame(0), True)
    expected = sessions.check(frame(1), False, "media")
    now[0] = 3.
    with pytest.raises(ValueError, match="expired or unavailable"):
        sessions.apply(frame(1), (), domain="media", strict=True, expected=expected)
    apply(sessions, frame(0), True)
    expected = sessions.check(frame(1), False, "media")
    now[0] = 6.
    apply(sessions, frame(0), True)
    with pytest.raises(ValueError, match="changed during inference"):
        sessions.apply(frame(1), (), domain="media", strict=True, expected=expected)


def test_strict_clock_domain_order_and_duplicate_admission():
    sessions = Sessions()
    apply(sessions, frame(0), True)
    with pytest.raises(ValueError, match="clock"):
        apply(sessions, frame(1), domain="server_receive")
    with pytest.raises(ValueError, match="already exists"):
        apply(sessions, frame(0), True)

    def submit():
        try:
            apply(sessions, frame(1))
        except ValueError:
            return 409
        return 200

    with ThreadPoolExecutor(2) as workers:
        assert sorted(workers.map(lambda _: submit(), range(2))) == [200, 409]
    with pytest.raises(ValueError):
        apply(sessions, frame(2, stamp=0))


def test_model_health_identity_and_post_restart_guard(tmp_path, monkeypatch):
    monkeypatch.setenv("TRAFFIC_PERCEPTION_PROFILE", "unsupported-test")
    first = create_app(tmp_path / "missing")
    with TestClient(first) as client:
        response = client.get("/models")
        registry = response.json()
        assert response.headers["X-Traffic-Instance"] == registry["instance_id"]
        assert registry["full_frame"]["profile"] == "unsupported-test"
        assert registry["sign"]["sha256"] is None
    with TestClient(first) as client:
        response = client.post("/predict/sign", headers={"X-Traffic-Instance": registry["instance_id"]})
        assert response.status_code == 409 and response.headers["X-Traffic-Error"] == "instance_changed"
        assert client.post("/predict/sign", files={"file": ("sample.png", b"test")}).status_code == 503
