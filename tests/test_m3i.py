from types import SimpleNamespace

from fastapi.testclient import TestClient
import pytest

from project1_api.app import create_app
from project1_api.demo import active_profile_receipt, research
from project1_api.final_model import FREEZE_COMMIT, FREEZE_SHA256, read_approved_freeze
from project1_api.final_research import research_final
from project1_api.traffic import load_m2f


@pytest.mark.parametrize("present, status", [(False, "missing"), (True, "unavailable")])
def test_final_freeze_failure_is_closed(tmp_path, monkeypatch, present, status):
    path = tmp_path / "freeze.json"
    if present:
        path.write_text('{"profile":"m2f"}', encoding="utf-8")
    monkeypatch.setenv("TRAFFIC_PERCEPTION_PROFILE", "m2f")
    monkeypatch.setenv("TRAFFIC_M2F_FREEZE", str(path))
    with TestClient(create_app(tmp_path / "absent.pt")) as client:
        info = client.get("/models").json()
        assert "m2f" in info["supported_profiles"]
        assert info["full_frame"]["status"] == status
        assert info["sign"]["sha256"] is None
        assert client.get("/health").json()["status"] == "ok"
        assert client.get("/demo/profile-receipt").json() is None
        file = {"file": ("test.png", b"test")}
        assert client.post("/analyze/image", files=file).status_code == 503
        assert client.post("/predict/sign", files=file).status_code == 503


def test_final_profile_receipt_is_bound_to_registry():
    config = read_approved_freeze()
    registry = config | {"device": "cuda", "status": "ready"}
    receipt = active_profile_receipt(registry)
    assert receipt["freeze"]["commit"] == FREEZE_COMMIT and receipt["freeze"]["sha256"] == FREEZE_SHA256
    assert len(receipt["models"]) == 5
    with pytest.raises(ValueError, match="registry"):
        active_profile_receipt(registry | {"model_versions": ["other"]})


def test_final_metrics_keep_cohort_and_macro_definitions():
    final = research_final()
    assert final["dataset"]["confirmation"] == 600
    assert final["cohorts"]["bosch_diagnostic_dev_frames"] == 732
    assert final["cohorts"]["bosch_fresh_test_status"].startswith("BLOCKED")
    h, f = final["comparison"]["m2h"], final["comparison"]["m2f"]
    assert f["macro_f1"] == pytest.approx(.55717646)
    assert f["macro_recall"] < h["macro_recall"] and f["macro_ap50"] > h["macro_ap50"]
    assert len(final["training"]["general"]["curve"]) == 25
    assert len(final["training"]["light"]["curve"]) == 12


def test_missing_research_does_not_remove_historical_view(monkeypatch):
    def unavailable():
        raise ValueError("changed receipt")

    monkeypatch.setattr("project1_api.demo.research_final", unavailable)
    result = research()
    assert result["final"] is None and result["final_receipts_status"] == "unavailable"
    assert result["ablation"]["screening"]


def test_explicit_unavailable_device_never_keeps_a_cpu_sign_roi(monkeypatch):
    config = read_approved_freeze()
    model_status = {"status": "ready", "sha256": config["models"]["sign"]["sha256"]}
    app = SimpleNamespace(state=SimpleNamespace(bundle=(object(), {}), model_status=model_status, light=None))
    status = {"full_frame": {"profile": "m2f", "status": "missing"}, "light": {"status": "missing"}}
    monkeypatch.setenv("TRAFFIC_M2_DEVICE", "invalid-test-device")
    load_m2f(app, status)
    assert status["full_frame"]["reason"] == "device_unavailable"
    assert status["light"]["status"] == "unavailable"
    assert app.state.bundle is None and model_status["sha256"] is None
