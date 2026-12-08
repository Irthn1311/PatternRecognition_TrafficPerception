"""Prepare CARLA light crops with collection-prefix disjointness and duplicate filtering."""
import csv
import hashlib
import io
import itertools
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image, ImageDraw

from project3_ml.gtsrb import sha256
from project3_ml.m1.data import write_json

RESULTS = Path("results/m2")
CACHE = Path("datasets/processed/m2")
ARCHIVE = Path("datasets/downloads/carla_traffic_light_dataset.zip")
LABELS = ("red", "yellow", "green", "unknown", "not_traffic_light")
ORIGIN = "https://zenodo.org/records/20575485"


def assign_collections(collections):
    """Find closest feasible whole-collection membership to 70/15/15."""
    names = sorted(collections)
    matrix = np.array([collections[name] for name in names])
    total = matrix.sum(axis=0)
    target = np.array([.7, .15, .15])[:, None]
    best = None
    for assignment in itertools.product(range(3), repeat=len(names)):
        if len(set(assignment)) < 3:
            continue
        counts = np.zeros((3, 5), int)
        np.add.at(counts, list(assignment), matrix)
        if np.any(counts < 15):
            continue
        cost = np.square(counts / total - target).sum()
        if best is None or cost < best[0]:
            best = cost, assignment
    if best is None:
        raise ValueError("Collection groups cannot preserve required class coverage")
    return {name: ("train", "val", "test")[i] for name, i in zip(names, best[1])}


def reduced_hash(image):
    gray = np.asarray(image.convert("L").resize((9, 8), Image.Resampling.LANCZOS))
    return int.from_bytes(np.packbits(gray[:, 1:] > gray[:, :-1]).tobytes(), "little")


def prepare():
    if sha256(ARCHIVE) != "c3192a560ba4f164d6d5ca3c9da7092eae6ec2f431a7cd107b291c7e5d8e8ef8":
        raise ValueError("Unexpected CARLA archive")
    CACHE.mkdir(parents=True, exist_ok=True)
    with ZipFile(ARCHIVE) as archive:
        root = "carla_traffic_light_dataset/"
        rows = list(csv.DictReader(io.StringIO(archive.read(root + "label.csv").decode())))
        readme = archive.read(root + "Readme.txt").decode()
        if len(rows) != 18201 or any(f"{i}: {name}" not in readme for i, name in enumerate(LABELS)):
            raise ValueError("CARLA labels do not match the publisher taxonomy")
        names = [row["filename"] for row in rows]
        if len(set(names)) != len(names) or {root + "img/" + name for name in names} != {
            name for name in archive.namelist() if name.endswith(".png")
        }:
            raise ValueError("CARLA annotation/image bijection failed")
        pixels = np.empty((len(rows), 64, 32, 3), dtype=np.uint8)
        compare = np.empty((len(rows), 8, 8, 3), dtype=np.int16)
        collections = defaultdict(lambda: [0] * len(LABELS))
        exact = defaultdict(list)
        for index, row in enumerate(rows):
            name, label = row["filename"], int(row["label_id"])
            match = re.fullmatch(r"(dataset\d+)_cycle(\d+)_(.+)_(\d+)\.png", name)
            if match is None or not 0 <= label < len(LABELS):
                raise ValueError(f"Invalid crop identity: {name}")
            group, cycle, camera, instance = match.groups()
            data = archive.read(root + "img/" + name)
            with Image.open(io.BytesIO(data)) as image:
                if image.size != (32, 64):
                    raise ValueError("Unexpected CARLA crop dimensions")
                image = image.convert("RGB")
                pixels[index] = np.array(image)
                compare[index] = np.array(image.resize((8, 8), Image.Resampling.BILINEAR))
                signature = reduced_hash(image)
            pixel_sha = hashlib.sha256(pixels[index].tobytes()).hexdigest()
            exact[pixel_sha].append(index)
            collections[group][label] += 1
            row.update(group=group, cycle=int(cycle), camera=camera, instance=int(instance), label=label,
                       sha256=hashlib.sha256(data).hexdigest(), pixel_sha256=pixel_sha, dhash=signature)
    membership = assign_collections(collections)
    for row in rows:
        row["split"] = membership[row["group"]]
    conflicted = {index for group in exact.values() if len({rows[i]["label"] for i in group}) > 1 for index in group}
    excluded = []
    accepted = defaultdict(list)
    index_by_band = defaultdict(list)
    seen_pixels = set()
    for split in ("test", "val", "train"):
        for i, row in enumerate(rows):
            if row["split"] != split:
                continue
            keys = [(shift, (row["dhash"] >> shift) & 0xffff) for shift in (0, 16, 32, 48)]
            reason, duplicate = None, None
            if i in conflicted:
                reason = "exact_conflicting_labels"
            elif row["pixel_sha256"] in seen_pixels:
                reason = "exact_redundant"
            else:
                candidates = {j for key in keys for j in index_by_band[key] if rows[j]["split"] != split
                              and (row["dhash"] ^ rows[j]["dhash"]).bit_count() <= 2}
                if candidates:
                    ordered = sorted(candidates)
                    matches = np.flatnonzero(np.abs(compare[ordered] - compare[i]).mean(axis=(1, 2, 3)) <= 5)
                    if len(matches):
                        reason, duplicate = "cross_split_near_duplicate", rows[ordered[matches[0]]]["filename"]
            if reason:
                excluded.append({"filename": row["filename"], "split": split,
                                 "reason": reason, "matched_filename": duplicate})
            else:
                accepted[split].append(i)
                seen_pixels.add(row["pixel_sha256"])
                for key in keys:
                    index_by_band[key].append(i)
    manifest = CACHE / "carla_manifest.json"
    write_json(manifest, {"rows": [rows[i] for split in ("train", "val", "test") for i in accepted[split]],
                          "excluded": excluded})
    support = {}
    canvas = Image.new("RGB", (5 * 88, 3 * 88), "#15202c")
    draw = ImageDraw.Draw(canvas)
    for level, split in enumerate(("train", "val", "test")):
        indices = accepted[split]
        labels = np.array([rows[i]["label"] for i in indices])
        np.savez(CACHE / f"carla_{split}.npz", images=pixels[indices], labels=labels)
        support[split] = dict(zip(LABELS, np.bincount(labels, minlength=5).tolist()))
        if min(support[split].values()) == 0:
            raise ValueError("Duplicate handling eliminated a class")
        for label, name in enumerate(LABELS):
            i = next(i for i in indices if rows[i]["label"] == label)
            canvas.paste(Image.fromarray(pixels[i]), (label * 88 + 22, level * 88))
            draw.text((label * 88 + 2, level * 88 + 65), name[:15], fill="white")
    canvas.save(CACHE / "carla_montage.png")
    report = {"source": ORIGIN, "license": "CC BY 4.0, Dongchen Li", "archive_sha256": sha256(ARCHIVE),
              "raw_count": len(rows), "collection_counts": dict(collections), "prefix_membership": membership,
              "identity": "dataset prefix, cycle, camera and crop index recovered from filenames",
              "holdout_limit": "Prefix-disjoint in-domain proxy. Route, timestamps and independent drives unverified.",
              "dedup_rule": "Pixel SHA, then dHash Hamming <=2 and 8x8 RGB mean absolute delta <=5 across splits",
              "dedup_priority": ["test", "val", "train"], "exclusions": dict(Counter(x["reason"] for x in excluded)),
              "support": support, "manifest": manifest.as_posix(), "manifest_sha256": sha256(manifest),
              "cache_sha256": {split: sha256(CACHE / f"carla_{split}.npz") for split in accepted},
              "montage_sha256": sha256(CACHE / "carla_montage.png")}
    write_json(RESULTS / "carla_data.json", report)
    print(json.dumps({"prefix_membership": membership, "support": support, "exclusions": report["exclusions"]}))


if __name__ == "__main__":
    prepare()
