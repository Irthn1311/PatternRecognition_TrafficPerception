"""Versioned GTSRB recognition models and inference artifacts."""
import math

import torch
from torch import nn

from perception_core.sign import SignCNN, normalize, pixels
from project3_ml.gtsrb import LABELS
from project3_ml.m1.data import MANIFEST_HASH, SIZE, SOURCE_HASHES, digest_json

MODEL_VERSION = "sign-recognition-gtsrb-m1-v1"
ARCHITECTURES = {"E1": "signcnn-v1", "E2": "signcnn-v1", "E3": "residual-signcnn-v2"}


class ResidualBlock(nn.Module):
    def __init__(self, channels_in, channels_out, stride=1):
        super().__init__()
        self.convs = nn.Sequential(
            nn.Conv2d(channels_in, channels_out, 3, stride, 1, bias=False),
            nn.BatchNorm2d(channels_out), nn.ReLU(),
            nn.Conv2d(channels_out, channels_out, 3, 1, 1, bias=False),
            nn.BatchNorm2d(channels_out),
        )
        self.skip = (nn.Identity() if stride == 1 and channels_in == channels_out else nn.Sequential(
            nn.Conv2d(channels_in, channels_out, 1, stride, bias=False), nn.BatchNorm2d(channels_out)
        ))

    def forward(self, x):
        return torch.relu(self.convs(x) + self.skip(x))


class ResidualSignCNN(nn.Sequential):
    def __init__(self):
        super().__init__(
            nn.Conv2d(3, 32, 3, 2, 1, bias=False), nn.BatchNorm2d(32), nn.ReLU(),
            ResidualBlock(32, 32), ResidualBlock(32, 64, 2), ResidualBlock(64, 128, 2),
            nn.AdaptiveAvgPool2d((2, 2)), nn.Flatten(), nn.Linear(512, len(LABELS)),
        )


def make_model(experiment):
    architecture = ARCHITECTURES[experiment]
    return SignCNN() if architecture == "signcnn-v1" else ResidualSignCNN()


def load_m1(path):
    artifact = torch.load(path, map_location="cpu", weights_only=True)
    experiment = artifact["experiment"]
    preprocess = artifact["preprocess"]
    if (artifact["model_version"] != MODEL_VERSION
            or artifact["architecture_id"] != ARCHITECTURES[experiment]
            or tuple(artifact["labels"]) != LABELS or preprocess["color"] != "RGB"
            or preprocess["size"] != SIZE or preprocess["resize"] != "PIL bilinear"
            or artifact["manifest_sha256"] != MANIFEST_HASH or artifact["archive_sha256"] != SOURCE_HASHES
            or digest_json(preprocess) != artifact["preprocess_sha256"]
            or not 0 <= artifact["seed"]):
        raise ValueError("Unsupported M1 artifact metadata")
    for key in ("mean", "std"):
        values = preprocess["stats"][key]
        if len(values) != 3 or not all(math.isfinite(value) for value in values):
            raise ValueError("Invalid RGB channel statistics")
    if min(preprocess["stats"]["std"]) <= 0:
        raise ValueError("Expected positive RGB standard deviations")
    if digest_json(artifact["config"]) != artifact["config_sha256"]:
        raise ValueError("Training configuration hash mismatch")
    model = make_model(experiment)
    if not all(value.isfinite().all().item() for value in artifact["state_dict"].values()):
        raise ValueError("Non-finite classifier tensors")
    model.load_state_dict(artifact["state_dict"], strict=True)
    return model.eval(), artifact


def prepare_roi(image, stats):
    return normalize(pixels(image), stats).unsqueeze(0)
