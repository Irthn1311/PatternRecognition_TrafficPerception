"""Audited five-class signal classification and explicit rejection."""
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn

LIGHT_LABELS = ("red", "yellow", "green", "unknown", "not_traffic_light")
MODEL_ID = "carla-lightcnn-m2-v1"


def make_light():
    layers = []
    for a, b in ((3, 16), (16, 32), (32, 64)):
        layers.extend((nn.Conv2d(a, b, 3, padding=1, bias=False), nn.BatchNorm2d(b), nn.ReLU(), nn.MaxPool2d(2)))
    return nn.Sequential(*layers, nn.AdaptiveAvgPool2d((2, 2)), nn.Flatten(), nn.Linear(256, 5))


def prepare_lights(images, stats, device):
    x = torch.as_tensor(np.asarray(images), device=device).permute(0, 3, 1, 2).float().div_(255)
    mean, std = (torch.tensor(stats[key], device=device).view(1, 3, 1, 1) for key in ("mean", "std"))
    return (x - mean) / std


def roi_pixels(image):
    return np.array(image.convert("RGB").resize((32, 64), Image.Resampling.BILINEAR))


class LightModel:
    def __init__(self, path: Path, device):
        artifact = torch.load(path, weights_only=True, map_location="cpu")
        if (artifact["model_id"] != MODEL_ID or tuple(artifact["labels"]) != LIGHT_LABELS
                or not 0. <= artifact["threshold"] <= 1. or artifact["size_hw"] != [64, 32]):
            raise ValueError("Incompatible LightCNN checkpoint")
        self.device = device
        self.stats = artifact["normalization"]
        array = np.asarray([self.stats["mean"], self.stats["std"]])
        if array.shape != (2, 3) or not np.isfinite(array).all() or (array[1] <= 0).any():
            raise ValueError("Invalid LightCNN preprocessing")
        state = artifact["state_dict"]
        if not all(torch.isfinite(value).all().item() for value in state.values()):
            raise ValueError("Non-finite LightCNN checkpoint")
        self.model = make_light()
        self.model.load_state_dict(state, strict=True)
        self.model.to(device).eval()
        self.threshold = artifact["threshold"]

    @torch.inference_mode()
    def classify(self, images):
        batch = prepare_lights([roi_pixels(image) for image in images], self.stats, self.device)
        scores, indices = self.model(batch).softmax(1).max(1)
        outputs = []
        for index, score in zip(indices.tolist(), scores.tolist()):
            label = LIGHT_LABELS[index]
            status = "known" if index < 3 and score >= self.threshold else (
                "rejected" if index == 4 or (index < 3 and score < self.threshold) else "unknown")
            outputs.append({"status": status, "label": label if status == "known" else None,
                            "raw_label": label, "score": score})
        return outputs
