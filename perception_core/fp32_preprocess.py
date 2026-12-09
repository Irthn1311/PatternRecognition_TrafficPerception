"""Normalize detector pixels with the same FP32 values as the frozen pipeline."""

import numpy as np
import torch

from project3_ml.tpnet.geometry import letterbox_image


class LookupPreprocess:
    def __init__(self, out_wh, mean, std):
        self.out_wh = out_wh
        pixels = np.arange(256, dtype=np.float32).reshape(1, 1, 256)
        self.lookup = ((pixels / 255.0 - mean) / std).reshape(3, 256)
        self.lookup.setflags(write=False)

    def __call__(self, image):
        canvas, info = letterbox_image(image, self.out_wh)
        pixels = np.asarray(canvas)
        normalized = np.empty(pixels.shape, dtype=np.float32)
        for channel in range(3):
            normalized[..., channel] = self.lookup[channel, pixels[..., channel]]
        return torch.from_numpy(normalized.transpose(2, 0, 1)), info
