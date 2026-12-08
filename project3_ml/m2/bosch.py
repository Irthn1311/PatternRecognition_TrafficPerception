"""Read selected official Bosch ZIP members instead of downloading its 12 GB image archive."""
import argparse
import io
import os
import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Lock
from zipfile import ZipFile

from PIL import Image

from project3_ml.gtsrb import sha256
from project3_ml.m1.data import write_json
from project3_ml.m2.acquire import ROOT, ranged
from project3_ml.m2.lights_data import CACHE, RESULTS

URL = "https://zenodo.org/records/12706046/files/dataset_test_rgb.zip?download=1"
SIZE = 12160942862


class RangeReader(io.RawIOBase):
    chunk = 2 * 1024 ** 2
    locks = tuple(Lock() for _ in range(97))

    def __init__(self):
        self.position = 0
        self.root = ROOT / "bosch_ranges"
        self.root.mkdir(parents=True, exist_ok=True)

    def seekable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=os.SEEK_SET):
        self.position = {0: 0, 1: self.position, 2: SIZE}[whence] + offset
        return self.position

    def read(self, size=-1):
        end = SIZE if size < 0 else min(SIZE, self.position + size)
        out = []
        while self.position < end:
            start = self.position // self.chunk * self.chunk
            stop = min(start + self.chunk, SIZE)
            with self.locks[(start // self.chunk) % len(self.locks)]:
                path = ranged(URL, start, stop - 1, SIZE, self.root / str(start))
            length = min(stop, end) - self.position
            with path.open("rb") as stream:
                stream.seek(self.position - start)
                out.append(stream.read(length))
            self.position += length
        return b"".join(out)


def archive_index():
    import yaml

    with ZipFile(RangeReader()) as archive:
        labels, = [name for name in archive.namelist() if name.lower().endswith((".yaml", ".yml"))]
        content = archive.read(labels)
        if not content:
            raise ValueError("No Bosch annotations")
        destination = ROOT / "bosch_test.yaml"
        destination.write_bytes(content)
        rows = yaml.safe_load(content)
        inventory = {Path(name).name: name for name in archive.namelist() if name.endswith(".png")}
    print(str(rows[:1])[:2500])
    print(f"{labels}, annotations {len(rows)}, images {len(inventory)}")
    return rows, inventory


def prepare():
    from perception_core.detectors import iou

    rows, inventory = archive_index()
    supported = {"red", "yellow", "green"}
    candidates = {key: [] for key in supported}
    omitted = Counter()
    for i, row in enumerate(rows):
        name = re.split(r"[/\\]", row["path"])[-1]
        if name not in inventory:
            raise ValueError("Bosch labeled image missing from official ZIP")
        for j, box in enumerate(row["boxes"]):
            label = box["label"].lower()
            if label in supported:
                candidates[label].append((i, j))
            else:
                omitted[label] += 1
    chosen = set()
    for queue in candidates.values():
        # Sampling spans the official sequence and gives rare yellow a comparable denominator.
        for rank in range(18):
            chosen.add(queue[rank * (len(queue) - 1) // 17])
    # Keep a contiguous yellow clip and, where available, two direct state-change clips.
    middle = candidates["yellow"][len(candidates["yellow"]) // 2][0]
    clips = {"yellow_context": list(range(max(0, middle - 9), min(len(rows), middle + 11)))}
    transitions = {}
    for index in range(1, len(rows)):
        before, after = rows[index - 1]["boxes"], rows[index]["boxes"]
        for a in before:
            for b in after:
                key = a["label"].lower() + "_to_" + b["label"].lower()
                if key not in {"red_to_green", "green_to_red"}:
                    continue
                boxes = [[x[k] for k in ("x_min", "y_min", "x_max", "y_max")] for x in (a, b)]
                if iou(*boxes) >= .4:
                    quality = min((box[2] - box[0]) * (box[3] - box[1]) for box in boxes)
                    if key not in transitions or quality > transitions[key][0]:
                        transitions[key] = (quality, index)
    for key, (_, index) in transitions.items():
        clips[key] = list(range(max(0, index - 6), min(len(rows), index + 10)))
    image_indices = sorted({i for i, _ in chosen} | {i for clip in clips.values() for i in clip})
    destination = CACHE / "bosch"
    destination.mkdir(parents=True, exist_ok=True)

    def fetch(i):
        row = rows[i]
        name = re.split(r"[/\\]", row["path"])[-1]
        target = destination / name
        if not target.exists():
            with ZipFile(RangeReader()) as archive:
                payload = archive.read(inventory[name])  # verifies member CRC from the official central directory
            temp = target.with_suffix(".part")
            temp.write_bytes(payload)
            temp.replace(target)
        with Image.open(target) as image:
            image.load()
            size = image.size
        record = {"index": i, "file": target.as_posix(), "member": inventory[name],
                  "sha256": sha256(target), "width": size[0], "height": size[1], "boxes": []}
        for j, box in enumerate(row["boxes"]):
            coordinates = [float(box[key]) for key in ("x_min", "y_min", "x_max", "y_max")]
            x1, y1, x2, y2 = coordinates
            clipped = [max(0, x1), max(0, y1), min(size[0], x2), min(size[1], y2)]
            if clipped[2] <= clipped[0] or clipped[3] <= clipped[1]:
                continue
            record["boxes"].append({"xyxy": clipped, "label": box["label"].lower(),
                                    "occluded": bool(box.get("occluded", False)), "oracle_cohort": (i, j) in chosen})
        return record

    with ThreadPoolExecutor(max_workers=6) as pool:
        records = list(pool.map(fetch, image_indices))
    manifest = CACHE / "bosch_manifest.json"
    write_json(manifest, {"images": records, "clips": clips})
    receipt = {"record": "https://zenodo.org/records/12706046", "archive": URL, "archive_published_bytes": SIZE,
               "acquisition": "Official archive selective HTTP ranges. ZIP CRC checked per fetched member.",
               "license": "Robert Bosch LLC noncommercial attribution/sharealike, version 2017-02-02",
               "license_document_sha256": sha256(ROOT / "bosch_license.pdf"),
               "annotations_sha256": sha256(ROOT / "bosch_test.yaml"), "source_frames": len(rows),
               "compatible_available": {label: len(items) for label, items in candidates.items()},
               "incompatible_labels_excluded": dict(omitted), "frames_acquired": len(records),
               "clip_frames": {key: len(value) for key, value in clips.items()},
               "clip_selection": "Yellow median; largest direct paired transitions matched by GT IoU>=0.4, if available.",
               "manifest_sha256": sha256(manifest)}
    write_json(RESULTS / "bosch_data.json", receipt)
    print(receipt)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", action="store_true")
    args = parser.parse_args()
    archive_index() if args.index else prepare()
