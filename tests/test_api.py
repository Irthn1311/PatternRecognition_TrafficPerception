from fastapi.testclient import TestClient

from project1_api.app import create_app


def test_missing_checkpoint_is_unavailable(tmp_path):
    with TestClient(create_app(tmp_path / "missing.pt")) as client:
        assert client.get("/health").json() == {"status": "ok"}
        assert client.get("/models").json()["sign"]["status"] == "missing"
        assert client.post("/predict/sign", files={"file": ("fixture.png", b"fixture")}).status_code == 503


def test_invalid_checkpoint_is_unavailable(tmp_path):
    checkpoint = tmp_path / "invalid.pt"
    checkpoint.write_bytes(b"invalid fixture")
    with TestClient(create_app(checkpoint)) as client:
        assert client.get("/models").json()["sign"]["status"] == "invalid"
        assert client.post("/predict/sign", files={"file": ("fixture.png", b"fixture")}).status_code == 503
