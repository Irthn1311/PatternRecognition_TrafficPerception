"""SignCNN V1 shared by training and image inference."""
import math
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn

from project3_ml.gtsrb import LABELS

MODEL_ID = "signcnn-v1-m0-smoke"
SIZE = 64
DEFAULT_STATS = {"mean": [0.0] * 3, "std": [1.0] * 3}


def pixels(image: Image.Image) -> torch.Tensor:
    rgb = image.convert("RGB").resize((SIZE, SIZE), Image.Resampling.BILINEAR)
    return torch.from_numpy(np.array(rgb)).permute(2, 0, 1).float().div_(255)


def normalize(image: torch.Tensor, stats: dict) -> torch.Tensor:
    return (image - image.new_tensor(stats["mean"])[:, None, None]) / image.new_tensor(
        stats["std"]
    )[:, None, None]


class SignCNN(nn.Module):
    def __init__(self):
        super().__init__()
        layers = []
        for channels_in, channels_out in ((3, 32), (32, 64), (64, 128)):
            layers.extend((nn.Conv2d(channels_in, channels_out, 3, padding=1, bias=False),
                           nn.BatchNorm2d(channels_out), nn.ReLU(), nn.MaxPool2d(2)))
        self.network = nn.Sequential(
            *layers, nn.AdaptiveAvgPool2d((2, 2)), nn.Flatten(), nn.Linear(512, len(LABELS))
        )

    def forward(self, image):
        return self.network(image)


def load_sign(path: Path):
    artifact = torch.load(path, map_location="cpu", weights_only=True)
    if (artifact["model_id"], artifact["size"], tuple(artifact["labels"])) != (MODEL_ID, SIZE, LABELS):
        raise ValueError("Incompatible SignCNN metadata")
    stats = artifact["stats"]
    for key in ("mean", "std"):
        values = stats[key]
        if len(values) != 3 or any(not math.isfinite(value) for value in values):
            raise ValueError("Invalid RGB normalization")
    if min(stats["std"]) <= 0:
        raise ValueError("RGB standard deviations must be positive")
    if any(not tensor.isfinite().all().item() for tensor in artifact["state_dict"].values()):
        raise ValueError("Non-finite checkpoint parameters")
    model = SignCNN()
    model.load_state_dict(artifact["state_dict"], strict=True)
    return model.eval(), stats


@torch.inference_mode()
def predict_sign(model, stats, image, top_k=5):
    data = normalize(pixels(image), stats).unsqueeze(0).to(next(model.parameters()).device)
    scores = model(data).softmax(dim=1)[0]
    values, indices = scores.topk(top_k)
    return [{"class_id": index, "label": LABELS[index], "score": score}
            for index, score in zip(indices.tolist(), values.tolist())]
