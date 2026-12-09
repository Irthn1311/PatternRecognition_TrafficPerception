"""Prepare small development-only ROI samples and an original distributable drawing."""
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from project1_api.demo import ROOT


def main():
    output = ROOT / "runs/m3/demo"
    output.mkdir(parents=True, exist_ok=True)
    street = ROOT / "runs/m3/samples/m2h_api_smoke/coco_dev_0.jpg"
    if street.is_file():
        with Image.open(street) as source:
            orientation = Image.Exif()
            orientation[274] = 6
            source.transpose(Image.Transpose.ROTATE_90).save(output / "exif-test.jpg", exif=orientation)
    cache = ROOT / "datasets/processed/gtsrb-m1"
    if (cache / "val_labels.npy").exists():
        labels = np.load(cache / "val_labels.npy", allow_pickle=False)
        images = np.load(cache / "val_images.npy", mmap_mode="r", allow_pickle=False)
        idx = int(np.flatnonzero(labels == 14)[0])
        Image.fromarray(images[idx]).save(output / "sign-crop.png")

    manifest = ROOT / "datasets/processed/m2r/bosch_dev.json"
    if manifest.exists():
        for row in json.loads(manifest.read_bytes()):
            selected = next((b for b in row["boxes"] if b["label"] in {"red", "green", "yellow"}
                             and b["xyxy"][2] - b["xyxy"][0] >= 16), None)
            if selected and (path := ROOT / row["file"]).exists():
                with Image.open(path) as source:
                    source.convert("RGB").crop(tuple(map(int, selected["xyxy"]))).save(output / "light-crop.png")
                break

    path = ROOT / "project1_api/samples/stop.png"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        image = Image.new("RGB", (256, 256), "#aebbc1")
        draw = ImageDraw.Draw(image)
        draw.regular_polygon((128, 128, 108), 8, rotation=22.5, fill="#e9e8df")
        draw.regular_polygon((128, 128, 101), 8, rotation=22.5, fill="#b01428")
        draw.text((128, 128), "STOP", fill="white", anchor="mm", font=ImageFont.load_default(size=51))
        image.save(path)


if __name__ == "__main__":
    main()
