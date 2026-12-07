import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient
from PIL import Image

from perception_core.sign import DEFAULT_STATS, MODEL_ID, SignCNN
from perception_core.sign_m1 import load_m1, make_model, prepare_roi
from project1_api.app import create_app
from project3_ml.gtsrb import LABELS
from project3_ml.m1 import train
from project3_ml.m1.data import development_arrays, transform, channel_stats
from project3_ml.m1.metrics import matrix, report


def test_development_loader_rejects_official_test():
    with pytest.raises(ValueError):
        development_arrays("test")
    with pytest.raises(ValueError):
        train.DevelopmentDataset("test")


def test_train_and_api_share_rgb_preprocess():
    image = Image.fromarray(np.random.default_rng(8).integers(0, 256, (33, 25, 3), dtype=np.uint8))
    raw = transform(image)[None].copy()
    stats = channel_stats(raw)
    training, _ = train.prepare_batch((torch.from_numpy(raw), torch.tensor([2])), "cpu",
                                      train.norm_tensors({"stats": stats}, "cpu"))
    torch.testing.assert_close(training, prepare_roi(image, stats), rtol=0, atol=0)


def test_directional_augmentation_keeps_left_right_orientation():
    images = torch.zeros(16, 3, 64, 64)
    images[:, 0, 15:48, 4:24] = 1.
    seeded = train.augment(images)
    assert seeded.shape == images.shape
    assert seeded[:, 0, :, :32].mean() > seeded[:, 0, :, 32:].mean() + .1
    assert train.AUGMENTATION["flip"] is False


def test_all_class_macro_fixture():
    result = report(matrix([0, 0, 1], [0, 1, 1]))
    assert result["accuracy"] == 2 / 3
    assert result["macro_f1"] == pytest.approx(4 / (3 * 43))
    assert result["per_class"][42]["recall"] == 0.


@pytest.mark.parametrize("name", ("E1", "E2", "E3"))
def test_model_shape_and_gradients(name):
    torch.set_num_threads(2)
    model = make_model(name)
    out = model(torch.zeros(2, 3, 64, 64))
    assert out.shape == (2, 43)
    torch.nn.functional.cross_entropy(out, torch.tensor([0, 1])).backward()
    assert all(param.grad.isfinite().all() for param in model.parameters())
    assert isinstance(model, SignCNN) == (name != "E3")


def test_validation_eval_mode_preserves_batchnorm_stats():
    model = make_model("E1")
    bn = model.network[1]
    before = bn.running_var.clone()
    raw = (torch.zeros(2, 64, 64, 3, dtype=torch.uint8), torch.tensor([0, 1]))
    norm = train.norm_tensors({"stats": {"mean": [0.] * 3, "std": [1.] * 3}}, "cpu")
    metrics, _, _ = train.evaluate(model, [raw], norm, "cpu")
    assert not model.training and metrics["n"] == 2
    assert torch.equal(bn.running_var, before)


def test_m0_fixture_is_rejected_by_m1_default_but_explicit_opt_in_works(tmp_path, monkeypatch):
    smoke = tmp_path / "synthetic_m0.pt"
    torch.save({"model_id": MODEL_ID, "size": 64, "labels": list(LABELS),
                "stats": DEFAULT_STATS, "state_dict": SignCNN().state_dict()}, smoke)
    monkeypatch.setenv("TRAFFIC_SIGN_CHECKPOINT", str(smoke))
    with TestClient(create_app()) as client:
        assert client.get("/models").json()["sign"]["status"] == "invalid"
        assert client.post("/predict/sign", files={"file": ("fixture.png", b"fixture")}).status_code == 503
    with TestClient(create_app(smoke, allow_m0=True)) as client:
        assert client.get("/models").json()["sign"]["model_id"] == MODEL_ID


def test_boundary_resume_matches_uninterrupted_and_loads_export(monkeypatch, tmp_path):
    generator = np.random.default_rng(42)
    images = generator.integers(0, 256, (8, 64, 64, 3), dtype=np.uint8)
    labels = np.arange(8, dtype=np.int64)
    monkeypatch.setattr(train, "DEV_COUNTS", {"train": 8, "val": 8})
    monkeypatch.setattr(train, "development_arrays", lambda split: (images, labels))
    preprocess = {"size": 64, "color": "RGB", "resize": "PIL bilinear", "stats": channel_stats(images)}
    monkeypatch.setattr(train, "provenance", lambda: {
        "preprocess": preprocess, "preprocess_sha256": train.digest_json(preprocess),
    })
    config = {"device": "cpu", "amp": False, "workers": 0, "epochs": 2, "patience": 2, "batch": 4,
              "lr": .001, "min_lr": .0001, "weight_decay": .01}
    first, second = tmp_path / "full", tmp_path / "resume"
    uninterrupted = train.run("E2", 42, config, first)
    assert train.run("E2", 42, config, second, pause_after=1) is None
    resumed = train.run("E2", 42, config, second, resume=True)
    a = torch.load(first / "last.pt", weights_only=True, map_location="cpu")
    b = torch.load(second / "last.pt", weights_only=True, map_location="cpu")
    assert a["scheduler"] == b["scheduler"] and torch.equal(a["rng"]["sampler"], b["rng"]["sampler"])
    assert resumed["epochs"] == uninterrupted["epochs"] == 2
    for name, value in a["state_dict"].items():
        assert torch.equal(value, b["state_dict"][name])
    model, metadata = load_m1(second / "best.pt")
    assert not model.training and metadata["experiment"] == "E2"
