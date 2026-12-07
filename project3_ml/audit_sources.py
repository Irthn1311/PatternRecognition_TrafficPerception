"""Audit local CARLA labels and the original GTSDB evaluation annotation inventory."""
import argparse
import ast
import csv
import hashlib
import io
import json
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

from PIL import Image

from project3_ml.gtsrb import sha256

CARLA_URL = "https://zenodo.org/records/20575485"
GTSDB_URL = "https://sid.erda.dk/public/archives/ff17dc924eba88d5d01a807357d6614c/published-archive.html"
COCO_URL = "https://github.com/pytorch/vision/blob/v0.24.1/torchvision/models/_meta.py"
CARLA_LABELS = {0: "red", 1: "yellow", 2: "green", 3: "unknown", 4: "not_traffic_light"}


def carla(path):
    digest = hashlib.md5()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    if digest.hexdigest() != "bc53af7f2110d3d63306be16196b0ff8":
        raise ValueError("CARLA archive does not match the publisher's MD5")
    with ZipFile(path) as archive:
        names = archive.namelist()
        label_file, = [name for name in names if name.lower().endswith("/label.csv") or name == "label.csv"]
        table = csv.reader(io.StringIO(archive.read(label_file).decode("utf-8-sig")))
        rows = list(table)
        images = {Path(name).name: name for name in names if Path(name).suffix.lower() in {".png", ".jpg", ".jpeg"}}
        columns = rows[0]
        image_column, label_column = 0, 1
        if Path(columns[0]).suffix.lower() in {".png", ".jpg", ".jpeg"}:
            columns = []
        else:
            rows = rows[1:]
        counts = Counter()
        labeled = set()
        samples = {}
        for row in rows:
            name = Path(row[image_column]).name
            label = int(row[label_column])
            if name not in images or name in labeled or label not in CARLA_LABELS:
                raise ValueError(f"Invalid label entry: {row}")
            labeled.add(name)
            counts[label] += 1
            samples.setdefault(label, []).append(name)
        if set(counts) != set(CARLA_LABELS) or labeled != set(images) or len(labeled) != 18201:
            raise ValueError("Unexpected CARLA label/image inventory")
        dimensions = Counter()
        for label in sorted(samples):
            for name in samples[label][:5]:
                with Image.open(io.BytesIO(archive.read(images[name]))) as image:
                    image.load()
                    dimensions[f"{image.width}x{image.height}"] += 1
    return {"source": CARLA_URL, "license": "CC BY 4.0; Dongchen Li", "sha256": sha256(path),
            "label_file": label_file, "columns": columns, "class_ids": CARLA_LABELS,
            "counts": dict(sorted(counts.items())), "sample_decoded_dimensions": dict(dimensions),
            "directories": sorted({value.rsplit("/", 1)[0] for value in images.values()}),
            "official_split": "None supplied", "sequence_group": "No sequence column in label CSV",
            "negative_examples": counts[4], "unknown_examples": counts[3]}


def gtsdb(path):
    with path.open(encoding="utf-8") as stream:
        rows = list(csv.reader(stream, delimiter=";"))
    images = {int(Path(row[0]).stem) for row in rows}
    if min(images) != 0 or max(images) != 599:
        raise ValueError("Unexpected numbering in the standalone GTSDB GT table")
    classes = Counter(int(row[-1]) for row in rows)
    return {"source": GTSDB_URL, "training_images_published": 600, "eval_images_published": 300,
            "gt_image_id_min": min(images), "gt_image_id_max": max(images),
            "gt_annotated_images": len(images), "ids_without_boxes_in_0_599": 600 - len(images),
            "gt_annotations": len(rows), "class_ids_present": sorted(classes),
            "source_scope": ("Standalone gt.txt uses 0–599 despite the catalog's test GT description. "
                             "Treat missing rows as candidate negatives only. Match split archives before training."),
            "annotation_sha256": sha256(path)}


def coco(path):
    module = ast.parse(path.read_text(encoding="utf-8"))
    categories = next(ast.literal_eval(node.value) for node in module.body
                      if isinstance(node, ast.Assign)
                      and any(isinstance(target, ast.Name) and target.id == "_COCO_CATEGORIES"
                              for target in node.targets))
    traffic = {"person", "bicycle", "car", "motorcycle", "bus", "truck", "traffic light", "stop sign"}
    mapping = {index: name for index, name in enumerate(categories) if name in traffic}
    if set(mapping.values()) != traffic or "traffic sign" in categories:
        raise ValueError("Unexpected pretrained COCO traffic mapping")
    return {"source": COCO_URL, "sha256": sha256(path),
            "baseline": "Torchvision SSDLite320 MobileNet V3 Large COCO_V1, batch 1",
            "traffic_class_ids": mapping, "generic_sign_class": False,
            "training_annotations": "COCO 2017 train split", "eval_annotations": "COCO 2017 val split",
            "negative_policy": "Empty or other-class annotations are category-conditional. No universal negative label.",
            "weights": "https://download.pytorch.org/models/ssdlite320_mobilenet_v3_large_coco-a79551df.pth",
            "run_status": "NOT_RUN"}


def main(downloads, output):
    sources = {
        "carla": (carla, "carla_traffic_light_dataset.zip"),
        "gtsdb": (gtsdb, "gtsdb-test-gt.txt"),
        "coco": (coco, "torchvision-coco-meta.py"),
    }
    results = {}
    for label, (audit, name) in sources.items():
        try:
            results[label] = {"status": "PASS", **audit(downloads / name)}
        except FileNotFoundError:
            results[label] = {"status": "BLOCKED", "error": f"Missing local file: {name}"}
        except (ValueError, OSError) as exc:
            results[label] = {"status": "FAIL", "error": str(exc)}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results, indent=2))
    return all(result["status"] == "PASS" for result in results.values())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--downloads", type=Path, default=Path("datasets/downloads"))
    parser.add_argument("--output", type=Path, default=Path("results/m0/source_audit.json"))
    args = parser.parse_args()
    raise SystemExit(0 if main(args.downloads, args.output) else 1)
