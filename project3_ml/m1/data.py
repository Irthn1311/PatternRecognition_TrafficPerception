"""Verify the immutable development split and cache unaugmented CPU images."""
import argparse
import csv
import hashlib
import io
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image, ImageDraw

from project3_ml.gtsrb import LABELS, TEST, TEST_GT, TRAIN, sha256

SOURCE_HASHES = {
    TRAIN: "d32ac4b5fa9a1cbd1994768413902e8193599d9434cf0a8eb9cfd00a6d3a290c",
    TEST: "48ba6fab7e877eb64eaf8de99035b0aaecfbc279bee23e35deca4ac1d0a837fa",
    TEST_GT: "f94e5a7614d75845c74c04ddb26b8796b9e483f43541dd95dd5b726504e16d6d",
}
MANIFEST_HASH = "69ed5cbfc991db11bcb76f721d3dd076d00d901d3438580145f8548848df8ab5"
MANIFEST = Path("datasets/manifests/gtsrb_m0.csv")
DOWNLOADS = Path("datasets/downloads")
CACHE = Path("datasets/processed/gtsrb-m1")
RESULTS = Path("results/m1")
SIZE = 64
DEV_COUNTS = {"train": 31379, "val": 7830}
DEV_PATH = re.compile(r"GTSRB/Final_Training/Images/(\d{5})/(\d{5})_(\d{5})\.ppm")


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n",
                         encoding="utf-8", newline="\n")
    temporary.replace(path)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest_json(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def read_manifest(path=MANIFEST):
    if sha256(path) != MANIFEST_HASH:
        raise ValueError("Development manifest differs from the accepted M0 split")
    with path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    groups = defaultdict(set)
    for row in rows:
        match = DEV_PATH.fullmatch(row["image_path"])
        label = int(row["class_id"])
        if (match is None or not 0 <= label < len(LABELS) or int(match[1]) != label
                or row["group"] != f"{label:02d}/{match[2]}" or row["class_label"] != LABELS[label]):
            raise ValueError(f"Invalid development identity: {row['image_path']}")
        groups[row["split"]].add(row["group"])
    if (Counter(row["split"] for row in rows) != DEV_COUNTS or groups["train"] & groups["val"]
            or len(rows) != len({row["image_path"] for row in rows})):
        raise ValueError("Invalid development split inventory")
    for split in DEV_COUNTS:
        if {int(row["class_id"]) for row in rows if row["split"] == split} != set(range(len(LABELS))):
            raise ValueError(f"Missing class in {split}")
    return rows


def transform(image, box=None):
    rgb = image.convert("RGB")
    if box is not None:
        x1, y1, x2, y2 = box
        if not (0 <= x1 < x2 <= rgb.width and 0 <= y1 < y2 <= rgb.height):
            raise ValueError(f"ROI outside image: {box}, {rgb.size}")
        rgb = rgb.crop(box)
    return np.asarray(rgb.resize((SIZE, SIZE), Image.Resampling.BILINEAR))


def roi(row):
    return tuple(int(row[key]) for key in ("x1", "y1", "x2", "y2"))


def channel_stats(pixels):
    counts = np.zeros(3, dtype=np.float64)
    squared = counts.copy()
    for start in range(0, len(pixels), 512):
        batch = pixels[start:start + 512].astype(np.float64) / 255
        counts += batch.sum(axis=(0, 1, 2))
        squared += np.square(batch).sum(axis=(0, 1, 2))
    total = len(pixels) * SIZE * SIZE
    mean = counts / total
    return {"mean": mean.tolist(), "std": np.sqrt(squared / total - mean ** 2).tolist()}


def dhash(image):
    gray = np.asarray(image.convert("L").resize((9, 8), Image.Resampling.LANCZOS))
    return int.from_bytes(np.packbits(gray[:, 1:] > gray[:, :-1]).tobytes(), "big")


def near_duplicates(fingerprints, cache, limit=16):
    """Same-class cross-split exhaustive search for dHash Hamming distance <= 3."""
    index = defaultdict(list)
    for value, row in fingerprints["train"]:
        for shift in (0, 16, 32, 48):
            index[(row["class_id"], shift, (value >> shift) & 0xffff)].append((value, row))
    distances = Counter()
    examples = []
    for value, val in fingerprints["val"]:
        candidates = {}
        for shift in (0, 16, 32, 48):
            for other, train in index[(val["class_id"], shift, (value >> shift) & 0xffff)]:
                candidates[train["image_path"]] = (other, train)
        for other, train in candidates.values():
            distance = (value ^ other).bit_count()
            if distance <= 3:
                distances[distance] += 1
                examples.append((distance, train["image_path"], val["image_path"]))
    examples = sorted(examples)[:limit]
    if examples:
        canvas = Image.new("RGB", (8 * 112, ((len(examples) + 3) // 4) * 112), "#101822")
        draw = ImageDraw.Draw(canvas)
        with ZipFile(DOWNLOADS / TRAIN) as archive:
            for i, (distance, left, right) in enumerate(examples):
                x, y = i % 4 * 224, i // 4 * 112
                for offset, name in ((0, left), (112, right)):
                    with Image.open(io.BytesIO(archive.read(name))) as image:
                        view = image.convert("RGB")
                        view.thumbnail((106, 88))
                        canvas.paste(view.resize((100, 84)), (x + offset, y))
                draw.text((x, y + 88), f"{i + 1}. Hamming {distance}", fill="white")
        canvas.save(cache / "near_duplicates.png")
    return {"method": "same class, cross split, raw image dHash64 Hamming <=3",
            "counts_by_distance": dict(sorted(distances.items())),
            "review_sample": [{"distance": d, "train_member": a, "val_member": b} for d, a, b in examples],
            "montage": str((cache / "near_duplicates.png").as_posix()) if examples else None}


def prepare():
    for name, digest in SOURCE_HASHES.items():
        if sha256(DOWNLOADS / name) != digest:
            raise ValueError(f"Official source archive hash mismatch: {name}")
    rows = read_manifest()
    CACHE.mkdir(parents=True, exist_ok=True)
    provenance_path = CACHE / "provenance.json"
    if provenance_path.exists():
        provenance = read_json(provenance_path)
        verify_cache(provenance)
        return provenance
    fingerprints = defaultdict(list)
    pixel_splits = {}
    distribution = {}
    checks = {}
    exact_dupes = 0
    with ZipFile(DOWNLOADS / TRAIN) as archive:
        names = {name for name in archive.namelist() if name.endswith(".ppm")}
        if names != {row["image_path"] for row in rows}:
            raise ValueError("Manifest and official training ZIP member names differ")
        for split, count in DEV_COUNTS.items():
            split_rows = [row for row in rows if row["split"] == split]
            labels = np.asarray([int(row["class_id"]) for row in split_rows], dtype=np.int64)
            images_path = CACHE / f"{split}_images.npy"
            images = np.lib.format.open_memmap(images_path, "w+", dtype=np.uint8,
                                               shape=(count, SIZE, SIZE, 3))
            for index, row in enumerate(split_rows):
                data = archive.read(row["image_path"])
                if hashlib.sha256(data).hexdigest() != row["sha256"]:
                    raise ValueError(f"Manifest member hash mismatch: {row['image_path']}")
                with Image.open(io.BytesIO(data)) as image:
                    pixel_key = hashlib.sha256(f"{image.width}x{image.height}:".encode() +
                                               image.convert("RGB").tobytes()).digest()
                    if pixel_key in pixel_splits:
                        if pixel_splits[pixel_key] != split:
                            raise ValueError("Decoded identical image crosses development splits")
                        exact_dupes += 1
                    pixel_splits[pixel_key] = split
                    images[index] = transform(image, roi(row))
                    fingerprints[split].append((dhash(image), row))
            images.flush()
            del images
            np.save(CACHE / f"{split}_labels.npy", labels, allow_pickle=False)
            reopened = np.load(images_path, mmap_mode="r", allow_pickle=False)
            selected = np.linspace(0, count - 1, 24, dtype=int)
            for index in selected:
                row = split_rows[index]
                with Image.open(io.BytesIO(archive.read(row["image_path"]))) as image:
                    if not np.array_equal(reopened[index], transform(image, roi(row))):
                        raise ValueError("Cache differs from original ROI")
            checks[split] = len(selected)
            distribution[split] = np.bincount(labels, minlength=len(LABELS)).tolist()
    train = np.load(CACHE / "train_images.npy", mmap_mode="r", allow_pickle=False)
    preprocess = {"color": "RGB", "size": SIZE, "resize": "PIL bilinear",
                  "roi": "Provided crop at inference; GTSRB inclusive ROI converted to half-open",
                  "stats": channel_stats(train), "statistics_scope": "train only, unaugmented population moments"}
    report = {"manifest_sha256": MANIFEST_HASH, "archive_sha256": SOURCE_HASHES, "split_seed": 42,
              "counts": DEV_COUNTS, "class_counts": distribution, "classes": list(LABELS),
              "track_counts": {split: len({row["group"] for _, row in samples})
                               for split, samples in fingerprints.items()},
              "cross_split_track_overlap": 0, "exact_decoded_duplicates": exact_dupes,
              "preprocess": preprocess, "preprocess_sha256": digest_json(preprocess),
              "cache_equivalence_samples": checks, "near_duplicates": near_duplicates(fingerprints, CACHE),
              "cache_sha256": {p.name: sha256(p) for p in sorted(CACHE.glob("*.npy"))},
              "official_test_content_opened": False}
    write_json(CACHE / "provenance.json", report)
    return report


def verify_cache(provenance):
    if (provenance["manifest_sha256"] != MANIFEST_HASH or provenance["archive_sha256"] != SOURCE_HASHES
            or digest_json(provenance["preprocess"]) != provenance["preprocess_sha256"]
            or set(provenance["cache_sha256"]) != {f"{split}_{part}.npy"
                                                  for split in DEV_COUNTS for part in ("images", "labels")}):
        raise ValueError("Incompatible development cache provenance")
    for filename, digest in provenance["cache_sha256"].items():
        if sha256(CACHE / filename) != digest:
            raise ValueError(f"Development cache hash mismatch: {filename}")


def development_arrays(split):
    if split not in DEV_COUNTS:
        raise ValueError("Development loader accepts train or val only")
    images, labels = (np.load(CACHE / f"{split}_{part}.npy", mmap_mode="r", allow_pickle=False)
                      for part in ("images", "labels"))
    count = DEV_COUNTS[split]
    if images.shape != (count, SIZE, SIZE, 3) or images.dtype != np.uint8 or labels.shape != (count,):
        raise ValueError(f"Invalid cached tensors for {split}")
    return images, labels


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=RESULTS / "data.json")
    args = parser.parse_args()
    report = prepare()
    write_json(args.out, report)
    print(json.dumps({key: report[key] for key in ("counts", "preprocess_sha256", "exact_decoded_duplicates")}))
