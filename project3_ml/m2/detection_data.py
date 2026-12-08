"""Audit GTSDB and a fixed category-stratified COCO val2017 subset."""
import argparse
import csv
import hashlib
import io
import json
import random
import re
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image, ImageDraw

from project3_ml.gtsrb import LABELS, sha256
from project3_ml.m1.data import write_json
from project3_ml.m2.acquire import ROOT, SOURCES, open_source
from project3_ml.m2.lights_data import CACHE, RESULTS

COCO_CLASSES = {1: "person", 2: "bicycle", 3: "car", 4: "motorcycle", 6: "bus",
                8: "truck", 10: "traffic_light", 13: "stop_sign"}
GTSDB_ZIP = ROOT / SOURCES["gtsdb"][1]
COCO_ZIP = ROOT / SOURCES["coco_images"][1]
COCO_LABELS = ROOT / SOURCES["coco_labels"][1]


def jpeg_or_png(archive, name):
    data = archive.read(name)
    with Image.open(io.BytesIO(data)) as image:
        return image.convert("RGB")


def verify_box(box, w, h):
    x1, y1, x2, y2 = box
    if not (0 <= x1 < x2 <= w and 0 <= y1 < y2 <= h):
        raise ValueError(f"Invalid half-open bbox: {box} for {(w, h)}")
    return box


def parse_sign(content):
    rows = defaultdict(list)
    for filename, x1, y1, x2, y2, kind in csv.reader(io.StringIO(content.decode("utf-8-sig")), delimiter=";"):
        label = int(kind)
        if not 0 <= label < len(LABELS):
            raise ValueError("Invalid GTSDB fine class")
        rows[Path(filename).name].append({"xyxy": [int(x1), int(y1), int(x2) + 1, int(y2) + 1],
                                          "class": "traffic_sign", "fine_id": label, "crowd": False})
    return rows


def publish_manifest(name, records, metadata):
    manifest = CACHE / f"{name}_manifest.json"
    write_json(manifest, records)
    report = {}
    for split in sorted({row["split"] for row in records}):
        subset = [r for r in records if r["split"] == split]
        boxes = [box for row in subset for box in row["boxes"]]
        report[split] = {"images": len(subset), "no_box_images": sum(not r["boxes"] for r in subset),
                         "class_support": dict(Counter(box["class"] for box in boxes)),
                         "crowd_boxes": sum(box["crowd"] for box in boxes),
                         "fine_sign_counts": dict(Counter(box["fine_id"] for box in boxes if "fine_id" in box)),
                         "size_support": dict(Counter(size_bin(box["xyxy"]) for box in boxes))}
    result = {"manifest": manifest.as_posix(), "manifest_sha256": sha256(manifest), "splits": report, **metadata}
    write_json(RESULTS / f"{name}_data.json", result)
    print(name, {split: value["images"] for split, value in report.items()}, flush=True)
    return result


def size_bin(box):
    x, y, xx, yy = box
    size = max(xx - x, yy - y)
    return "<16" if size < 16 else ("16-31" if size < 32 else ("32-63" if size < 64 else "64+"))


def montage(archive, records, path):
    canvas = Image.new("RGB", (960, 380), "#142032")
    draw = ImageDraw.Draw(canvas)
    for i, row in enumerate(records[:8]):
        picture = read_frame(row) if "file" in row else jpeg_or_png(archive, row["member"])
        w, h = picture.size
        picture.thumbnail((240, 168))
        sx, sy = picture.width / w, picture.height / h
        x, y = i % 4 * 240, i // 4 * 190
        canvas.paste(picture, (x, y))
        for box in row["boxes"]:
            a, b, c, d = box["xyxy"]
            draw.rectangle((x + a * sx, y + b * sy, x + c * sx, y + d * sy), outline="#18ffbb", width=2)
        draw.text((x + 4, y + 169), f"{row['id']}  {len(row['boxes'])} boxes", fill="white")
    canvas.save(path)


def gtsdb_publisher_audit():
    def indexed(archive):
        return {int(Path(name).stem): (archive.members[name] if hasattr(archive, "members")
                                       else archive.getinfo(name)).CRC
                for name in archive.namelist() if re.fullmatch(r"[^/]+/\d{5}\.ppm", name)}

    with open_source("gtsdb") as archive:
        full = indexed(archive)
        readme_name, = [name for name in archive.namelist() if name.lower().endswith("/readme.txt")]
        readme = archive.read(readme_name)
        if b"free to use this data package for any purpose" not in readme:
            raise ValueError("Unexpected GTSDB usage terms")
    with open_source("gtsdb_train") as archive:
        train = indexed(archive)
    with open_source("gtsdb_test") as archive:
        test = indexed(archive)
    if train != {i: full[i] for i in range(600)} or test != {i: full[i + 600] for i in range(300)}:
        raise ValueError("GTSDB split archive mappings differ")
    return {"train_crc_matches": 600, "test_crc_matches_with_full_id_plus_600": 300,
            "readme_sha256": hashlib.sha256(readme).hexdigest(),
            "source_terms": "Publisher permits use for any purpose and requests Houben et al. citation for publications"}


def gtsdb():
    from perception_core.detectors import letterbox
    CACHE.mkdir(parents=True, exist_ok=True)
    standalone = parse_sign(Path("datasets/downloads/gtsdb-test-gt.txt").read_bytes())
    with open_source("gtsdb") as archive:
        members = {Path(name).name: name for name in archive.namelist()
                   if re.fullmatch(r"[^/]+/\d{5}\.ppm", name)}
        gt_member, = [name for name in archive.namelist() if name.lower().endswith("/gt.txt")]
        content = archive.read(gt_member)
        annotations = parse_sign(content)
        if len(members) != 900 or not set(annotations) <= set(members):
            raise ValueError("Unexpected GTSDB full archive inventory")
        if not all(annotations[key] == boxes for key, boxes in standalone.items()):
            raise ValueError("Standalone gt.txt differs from the matching full archive rows")
        # Publisher statement and filename ranges distinguish the old 600/300 split.
        # Group consecutive development IDs into blocks; published capture sequences are unavailable.
        val_groups = set(random.Random(42).sample(range(60), 12))
        source_rows = []
        for filename, member in sorted(members.items()):
            index = int(Path(filename).stem)
            split = "holdout" if index >= 600 else ("val" if index // 10 in val_groups else "train")
            source_rows.append((index, filename, member, split))
        rng = random.Random(42)
        cohort = []
        for split, quota, negatives in (("train", 128, 18), ("val", 36, 7), ("holdout", 64, 14)):
            eligible = [row for row in source_rows if row[3] == split]
            with_boxes = [row for row in eligible if row[1] in annotations]
            without = [row for row in eligible if row[1] not in annotations]
            cohort.extend(rng.sample(with_boxes, quota - negatives))
            cohort.extend(rng.sample(without, negatives))
        root = CACHE / "frames" / "gtsdb"
        root.mkdir(parents=True, exist_ok=True)

        def fetch(item):
            index, filename, member, split = item
            path = root / filename
            if not path.exists():
                path.write_bytes(archive.read(member))
            raw = path.read_bytes()
            picture = Image.open(io.BytesIO(raw)).convert("RGB")
            w, h = picture.size
            if (w, h) != (1360, 800):
                raise ValueError("Unexpected GTSDB full-frame dimensions")
            boxes = annotations.get(filename, [])
            for box in boxes:
                verify_box(box["xyxy"], w, h)
            if split in {"train", "val"}:
                image, _ = letterbox(picture)
                file = CACHE / "gtsdb" / f"{index:05}.png"
                file.parent.mkdir(exist_ok=True, parents=True)
                image.save(file, compress_level=1)
            return {"id": index, "member": member, "split": split, "width": w, "height": h,
                    "file": path.as_posix(), "group": f"gtsdb-ordered-block-{index // 10}", "boxes": boxes,
                    "sha256": hashlib.sha256(raw).hexdigest()}
        with ThreadPoolExecutor(max_workers=12) as pool:
            records = list(pool.map(fetch, sorted(cohort)))
        if len({row["sha256"] for row in records}) != len(records):
            raise ValueError("GTSDB repeated source bytes detected")
        positives = [r for r in records if r["split"] == "train" and r["boxes"]][:6]
        negatives = [r for r in records if r["split"] == "train" and not r["boxes"]][:2]
        montage(archive, positives + negatives, CACHE / "gtsdb_montage.png")
    return publish_manifest("gtsdb", records, {
        "source": "https://github.com/houbensebastian/GermanTrafficSignBenchmarks#gtsdb--german-traffic-sign-detection-benchmark",
        "archive_sha256": sha256(GTSDB_ZIP) if GTSDB_ZIP.exists() else None,
        "source_inventory": {"frames": len(members), "frames_with_boxes": len(annotations),
                             "annotated_boxes": sum(map(len, annotations.values()))},
        "acquisition": "Official archive, member CRC verified. Local bounded subset, full archive hash unavailable for range acquisition.",
        "full_gt_sha256": hashlib.sha256(content).hexdigest(),
        "standalone_ids": len(standalone), "standalone_boxes": sum(map(len, standalone.values())),
        "standalone_relation": "All standalone rows match full archive GT for IDs 0-599",
        "annotations": "Full ZIP GT file; listed signs only. No-box rows are negatives for the annotated sign task.",
        "box_transform": "Integer PPM inclusive max converted to half-open; GT overlays audited",
        "split_rule": "IDs >=600 held out; 12/60 contiguous ID blocks in 0-599 for development validation. Fixed seed-42 bounded positive/empty cohort.",
        "license_scope": "Author-provided research benchmark. Keep images and learned weights local.",
        "overlap_limit": "GTSDB and GTSRB originate around Bochum. Raw collection/domain independence unverified.",
        "montage_sha256": sha256(CACHE / "gtsdb_montage.png"),
        "publisher_split_audit": gtsdb_publisher_audit(),
    })


def coco():
    with open_source("coco_labels") as archive:
        member = "annotations/instances_val2017.json"
        annotation_bytes = archive.read(member)
        data = json.loads(annotation_bytes)
    actual = {row["id"]: row["name"].replace(" ", "_") for row in data["categories"] if row["id"] in COCO_CLASSES}
    if actual != COCO_CLASSES:
        raise ValueError("COCO traffic subset class map differs")
    image_info = {row["id"]: row for row in data["images"]}
    annotations = defaultdict(list)
    candidates = defaultdict(set)
    invalid = clipped = 0
    for row in data["annotations"]:
        cls, image_id = row["category_id"], row["image_id"]
        if cls not in COCO_CLASSES:
            continue
        x, y, w, h = row["bbox"]
        width, height = image_info[image_id]["width"], image_info[image_id]["height"]
        box = [max(0., x), max(0., y), min(width, x + w), min(height, y + h)]
        if box[0] >= box[2] or box[1] >= box[3]:
            invalid += 1
            continue
        clipped += box != [x, y, x + w, y + h]
        crowd = bool(row["iscrowd"])
        annotations[image_id].append({"xyxy": box, "class": COCO_CLASSES[cls],
                                      "crowd": crowd, "area": row["area"]})
        if not crowd:
            candidates[cls].add(image_id)
    rng = random.Random(42)
    membership = {}
    for split, quota in (("val", 10), ("holdout", 22)):
        for category in sorted(COCO_CLASSES, key=lambda c: len(candidates[c])):
            eligible = sorted(candidates[category] - set(membership))
            for image_id in rng.sample(eligible, min(quota, len(eligible))):
                membership[image_id] = split
        negative = sorted(set(image_info) - set(annotations) - set(membership))
        for image_id in rng.sample(negative, quota):
            membership[image_id] = split
    root = CACHE / "frames" / "coco"
    root.mkdir(parents=True, exist_ok=True)
    with open_source("coco_images") as archive:
        def fetch(item):
            image_id, split = item
            meta = image_info[image_id]
            name = f"val2017/{meta['file_name']}"
            path = root / meta["file_name"]
            if not path.exists():
                path.write_bytes(archive.read(name))
            raw = path.read_bytes()
            with Image.open(io.BytesIO(raw)) as image:
                image.load()
                if image.size != (meta["width"], meta["height"]):
                    raise ValueError("COCO JPEG and annotation dimensions differ")
            return {"id": image_id, "member": name, "file": path.as_posix(), "split": split, "width": meta["width"],
                            "height": meta["height"], "sha256": hashlib.sha256(raw).hexdigest(),
                            "license_id": meta["license"], "boxes": annotations.get(image_id, [])}
        with ThreadPoolExecutor(max_workers=9) as pool:
            records = list(pool.map(fetch, sorted(membership.items())))
        montage(archive, [r for r in records if r["split"] == "val"], CACHE / "coco_montage.png")
    pixel_overlap = {r["sha256"] for r in records if r["split"] == "val"} & {
        r["sha256"] for r in records if r["split"] == "holdout"}
    if pixel_overlap:
        raise ValueError("COCO cohort byte duplicates cross splits")
    return publish_manifest("coco", records, {
        "source": "https://cocodataset.org/#download",
        "archive_sha256": {p.name: sha256(p) for p in (COCO_LABELS, COCO_ZIP) if p.exists()},
        "instances_val2017_sha256": hashlib.sha256(annotation_bytes).hexdigest(),
        "acquisition": "CRC-verified official archive members; SHA256 for each local image",
        "ontology": COCO_CLASSES, "source_validation_images": len(image_info), "seed": 42,
        "selection": "Rare-first per category quota, 10 dev and 22 held-out plus category-conditional empty images",
        "license_scope": "COCO annotation terms CC BY 4.0 and per-image license IDs. Images stay local.",
        "annotation_scope": "Use only audited COCO categories; no generic sign labels.",
        "invalid_filtered": invalid, "clipped_boxes": clipped,
        "pretrained_overlap_limit": "COCO val2017 is the published pretrained benchmark. This cohort is held out from local threshold selection.",
        "montage_sha256": sha256(CACHE / "coco_montage.png"),
    })


def read_frame(row):
    with Image.open(row["file"]) as image:
        return image.convert("RGB")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=("gtsdb", "coco"))
    args = parser.parse_args()
    gtsdb() if args.dataset == "gtsdb" else coco()
