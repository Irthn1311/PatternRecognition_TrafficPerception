"""Audit the official GTSRB archives without opening held-out test labels."""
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

SOURCE = "https://sid.erda.dk/public/archives/daaeac0d7ce1152aea9b61d9f1e19370"
TRAIN = "GTSRB_Final_Training_Images.zip"
TEST = "GTSRB_Final_Test_Images.zip"
TEST_GT = "GTSRB_Final_Test_GT.zip"
LABELS = (
    "Speed limit 20", "Speed limit 30", "Speed limit 50", "Speed limit 60",
    "Speed limit 70", "Speed limit 80", "End speed limit 80", "Speed limit 100",
    "Speed limit 120", "No passing", "No passing for heavy vehicles",
    "Right-of-way at next intersection", "Priority road", "Yield", "Stop",
    "No vehicles", "Heavy vehicles prohibited", "No entry", "General caution",
    "Curve left", "Curve right", "Double curve", "Bumpy road", "Slippery road",
    "Road narrows on right", "Road work", "Traffic signals", "Pedestrians",
    "Children crossing", "Bicycles crossing", "Beware of ice or snow",
    "Wild animals crossing", "End speed and passing restrictions", "Turn right ahead",
    "Turn left ahead", "Ahead only", "Ahead or right", "Ahead or left", "Keep right",
    "Keep left", "Roundabout mandatory", "End no passing",
    "End no passing for heavy vehicles",
)
FIELDS = ("dataset", "version", "image_path", "group", "split", "class_id",
          "class_label", "x1", "y1", "x2", "y2", "sha256", "annotation_source")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def metadata(archive):
    images = [name for name in archive.namelist() if name.lower().endswith(".ppm")]
    return set(images), len(images)


def read_train(archive):
    images, image_count = metadata(archive)
    seen = set()
    rows, invalid = [], []
    signatures = defaultdict(list)
    pixel_hashes = defaultdict(list)
    for table in sorted(archive.namelist()):
        if not re.search(r"/GT-\d{5}\.csv$", table):
            continue
        for entry in csv.DictReader(io.StringIO(archive.read(table).decode("utf-8-sig")), delimiter=";"):
            name = table.rsplit("/", 1)[0] + "/" + entry["Filename"]
            try:
                track, frame = re.fullmatch(r"(\d{5})_(\d{5})\.ppm", entry["Filename"]).groups()
                if int(frame) >= 30:
                    raise ValueError("Unexpected frame index within track")
                label = int(entry["ClassId"])
                if not 0 <= label < len(LABELS) or int(table.split("/")[-2]) != label:
                    raise ValueError("class folder mismatch")
                if name in seen:
                    raise ValueError("duplicate annotation")
                seen.add(name)
                data = archive.read(name)
                with Image.open(io.BytesIO(data)) as image:
                    w, h = image.size
                    x1, y1, x2, y2 = (int(entry[f"Roi.{axis}"]) for axis in ("X1", "Y1", "X2", "Y2"))
                    if (w, h) != (int(entry["Width"]), int(entry["Height"])):
                        raise ValueError("dimension mismatch")
                    if not (0 <= x1 <= x2 < w and 0 <= y1 <= y2 < h):
                        raise ValueError("invalid inclusive ROI")
                    pixels = image.convert("RGB").tobytes()
                    gray = np.asarray(image.convert("L").resize((9, 8), Image.Resampling.LANCZOS))
                    signature = np.packbits(gray[:, 1:] > gray[:, :-1]).tobytes()
                group = f"{label:02d}/{track}"
                rows.append(dict(dataset="GTSRB", version="Final", image_path=name, group=group,
                                 class_id=label, class_label=LABELS[label], x1=x1, y1=y1,
                                 x2=x2 + 1, y2=y2 + 1, sha256=hashlib.sha256(data).hexdigest(),
                                 annotation_source=table))
                pixel_hashes[hashlib.sha256(f"{w}x{h}:".encode() + pixels).hexdigest()].append(name)
                signatures[(label, signature)].append((group, name))
            except (AttributeError, KeyError, ValueError, OSError) as exc:
                invalid.append({"image_path": name, "error": str(exc)})
    invalid.extend({"image_path": name, "error": "missing annotation"} for name in sorted(images - seen))
    if image_count != len(images):
        invalid.append({"error": "repeated PPM member names in ZIP"})
    return rows, invalid, pixel_hashes, signatures


def split_tracks(rows, seed):
    groups = defaultdict(Counter)
    for row in rows:
        groups[row["class_id"]][row["group"]] += 1
    if set(groups) != set(range(len(LABELS))):
        raise ValueError("Expected all 43 official classes")
    validation = set()
    for label, tracks in sorted(groups.items()):
        if len(tracks) < 2:
            raise ValueError(f"Class {label} has fewer than two sign tracks")
        ranked = sorted(tracks, key=lambda group: hashlib.sha256(f"{seed}:{group}".encode()).digest())
        validation.update(ranked[:max(1, round(len(ranked) * 0.2))])
    for row in rows:
        row["split"] = "val" if row["group"] in validation else "train"


def montage(archive, rows, destination):
    tile = 80
    canvas = Image.new("RGB", (9 * tile, 5 * tile), "#18212b")
    draw = ImageDraw.Draw(canvas)
    samples = {}
    for row in rows:
        if row["split"] == "train":
            samples.setdefault(row["class_id"], row)
    for label, row in samples.items():
        x, y = label % 9 * tile, label // 9 * tile
        with Image.open(io.BytesIO(archive.read(row["image_path"]))) as image:
            canvas.paste(image.convert("RGB").resize((56, 56)), (x + 12, y + 4))
        draw.text((x + 12, y + 62), str(label), fill="white")
    destination.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(destination)


def audit(downloads: Path, manifest: Path, evidence: Path, seed: int = 42):
    evidence.mkdir(parents=True, exist_ok=True)
    archives = {name: {"bytes": (downloads / name).stat().st_size, "sha256": sha256(downloads / name)}
                for name in (TRAIN, TEST, TEST_GT)}
    with ZipFile(downloads / TEST) as held_out:
        test_names, test_count = metadata(held_out)
    if len(test_names) != test_count or test_count != 12630:
        raise ValueError("Unexpected official test inventory")
    with ZipFile(downloads / TRAIN) as archive:
        rows, invalid, pixels, signatures = read_train(archive)
        (evidence / "gtsrb_invalid.json").write_text(json.dumps(invalid, indent=2) + "\n")
        if invalid or len(rows) != 39209:
            raise ValueError(f"Unexpected official train inventory: {len(rows)} valid, {len(invalid)} invalid")
        split_tracks(rows, seed)
        splits = {row["image_path"]: row["split"] for row in rows}
        by_group = {row["group"]: row["split"] for row in rows}
        duplicates = [members for members in pixels.values() if len(members) > 1]
        cross_exact = sum(len({splits[name] for name in members}) > 1 for members in duplicates)
        cross_dhash = [
            {"class_id": label, "dhash": signature.hex(),
             "members": [{"group": group, "path": name, "split": by_group[group]}
                         for group, name in members]}
            for (label, signature), members in signatures.items()
            if len({by_group[group] for group, _ in members}) > 1
        ]
        if cross_exact:
            raise ValueError(f"Exact decoded training duplicates cross the split: {cross_exact}")
        manifest.parent.mkdir(parents=True, exist_ok=True)
        with manifest.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=FIELDS, lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        montage(archive, rows, Path("runs/m0/gtsrb_montage.png"))
    distribution = [{"class_id": label, "label": LABELS[label],
                     **{split: sum(row["class_id"] == label and row["split"] == split for row in rows)
                        for split in ("train", "val")}}
                    for label in range(len(LABELS))]
    summary = {
        "source": SOURCE, "archives": archives, "seed": seed,
        "official_test_images": test_count, "test_content_decoded": False,
        "test_labels_read": False, "official_training_images": len(rows), "invalid": len(invalid),
        "counts": dict(Counter(row["split"] for row in rows)),
        "track_counts": dict(Counter(by_group.values())), "cross_split_tracks": 0,
        "incomplete_tracks": {group: count for group, count in
                              Counter(row["group"] for row in rows).items() if count != 30},
        "exact_decoded_duplicate_sets": len(duplicates), "cross_split_exact_sets": cross_exact,
        "same_class_cross_split_dhash_signature_candidates": len(cross_dhash),
        "dhash_candidates": cross_dhash,
        "dhash_note": "Equal 64-bit difference hash flags candidates, with possible collisions. Track IDs define groups.",
        "distribution": distribution, "manifest": manifest.as_posix(), "manifest_sha256": sha256(manifest),
        "montage": {"path": "runs/m0/gtsrb_montage.png",
                    "sha256": sha256(Path("runs/m0/gtsrb_montage.png"))},
    }
    (evidence / "gtsrb_audit.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--downloads", type=Path, default=Path("datasets/downloads"))
    parser.add_argument("--manifest", type=Path, default=Path("datasets/manifests/gtsrb_m0.csv"))
    parser.add_argument("--evidence", type=Path, default=Path("results/m0"))
    args = parser.parse_args()
    print(json.dumps(audit(args.downloads, args.manifest, args.evidence), indent=2))
