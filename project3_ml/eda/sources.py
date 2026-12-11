"""Load frozen cohorts and retain their annotation and image provenance."""

import csv
from dataclasses import dataclass
from hashlib import sha256
import io
import json
from pathlib import Path
import random
from zipfile import ZipFile

from project3_ml.gtsrb import LABELS
from project3_ml.tpnet.config import GENERAL_SIX

LIGHTS = ("red", "yellow", "green", "unknown", "not_traffic_light")


def digest(path):
    result = sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


def checked(payload, expected, name):
    actual = sha256(payload).hexdigest()
    if actual != expected:
        raise ValueError(f"Historical checksum mismatch for {name}")
    return payload


@dataclass
class Cohort:
    dataset: str
    stage: str
    split: str
    rows: list
    source: str
    sha: str
    labels: tuple
    image_unit: str = "frame"
    resolution: tuple | None = None


class Sources:
    def __init__(self, repo, roots, migration, stack):
        self.repo = repo
        self.roots = roots
        self.migration = migration
        self.stack = stack
        self.archives = {}

    def receipt(self, relative):
        return json.loads((self.repo / "results" / (relative + ".json")).read_bytes())

    def locate(self, relative):
        return next((root / relative for root in self.roots if (root / relative).is_file()), None)

    def archive(self, path):
        if path not in self.archives:
            self.archives[path] = self.stack.enter_context(ZipFile(path))
        return self.archives[path]

    def data(self, name, expected, bundle=None):
        path = self.locate(name)
        if not path and not (bundle and self.migration):
            return None
        data = path.read_bytes() if path else self.archive(
            self.migration / f"TrafficPerception_{bundle}_Handoff.zip").read(name)
        return checked(data, expected, name)

    def gtsrb(self):
        receipt = self.receipt("m1/data")
        manifest = "datasets/manifests/gtsrb_m0.csv"
        raw = self.data(manifest, receipt["manifest_sha256"], "Core")
        archives = {}
        for name, expected in receipt["archive_sha256"].items():
            path = self.locate("datasets/downloads/" + name)
            if path:
                if digest(path) != expected:
                    raise ValueError(f"Archive checksum mismatch: {name}")
                archives[name] = self.archive(path)
        if raw:
            train_zip = archives.get("GTSRB_Final_Training_Images.zip")
            for split in ("train", "val"):
                rows = []
                for r in csv.DictReader(io.StringIO(raw.decode("utf-8-sig"))):
                    if r["split"] == split:
                        rows.append(dict(id=r["image_path"], group=r["group"], label=int(r["class_id"]),
                                         roi=tuple(int(r[k]) for k in ("x1","y1","x2","y2")),
                                         pixels=(train_zip, r["image_path"]) if train_zip else None))
                yield Cohort("GTSRB", "locked", split, rows, manifest, receipt["manifest_sha256"],
                             tuple(range(43)), "ROI")
        gt = archives.get("GTSRB_Final_Test_GT.zip")
        images = archives.get("GTSRB_Final_Test_Images.zip")
        if gt:
            name, = gt.namelist()
            raw = gt.read(name)
            rows = []
            for r in csv.DictReader(io.StringIO(raw.decode("utf-8-sig")), delimiter=";"):
                member = "GTSRB/Final_Test/Images/" + r["Filename"]
                coords = [int(r[f"Roi.{axis}"]) for axis in ("X1","Y1","X2","Y2")]
                coords[2] += 1
                coords[3] += 1
                rows.append(dict(id=member, group=None, label=int(r["ClassId"]), roi=coords,
                                 width=int(r["Width"]), height=int(r["Height"]),
                                 pixels=(images, member) if images else None))
            yield Cohort("GTSRB", "locked", "test", rows, "GTSRB_Final_Test_GT.zip",
                         receipt["archive_sha256"]["GTSRB_Final_Test_GT.zip"], tuple(range(43)), "ROI")

    def carla(self):
        receipt = self.receipt("m2/carla_data")
        name = receipt["manifest"]
        raw = self.data(name, receipt["manifest_sha256"], "Core")
        path = self.locate("datasets/downloads/carla_traffic_light_dataset.zip")
        archive = None
        if path:
            if digest(path) != receipt["archive_sha256"]:
                raise ValueError("CARLA archive checksum mismatch")
            archive = self.archive(path)
        if raw:
            rows = json.loads(raw)["rows"]
            for split in ("train", "val", "test"):
                selected = [dict(id=r["filename"], group=r["group"], label=LIGHTS[r["label"]],
                                 recorded_hash=r["pixel_sha256"],
                                 pixels=(archive, "carla_traffic_light_dataset/img/" + r["filename"])
                                 if archive else None) for r in rows if r["split"] == split]
                yield Cohort("CARLA", "deduplicated", split, selected, name,
                             receipt["manifest_sha256"], LIGHTS, "ROI")
        if archive:
            raw = archive.read("carla_traffic_light_dataset/label.csv")
            rows = [dict(id=r["filename"], group=r["filename"].split("_", 1)[0],
                         label=LIGHTS[int(r["label_id"])]) for r in csv.DictReader(io.StringIO(raw.decode()))]
            yield Cohort("CARLA", "raw", "all", rows, "CARLA ZIP/label.csv",
                         receipt["archive_sha256"], LIGHTS, "ROI")

    def gtsdb(self):
        receipt = self.receipt("m2h/h1_dataset_audit")["gtsdb"]
        sha = receipt["gt_sha256"]
        name = "datasets/downloads/migration_annotations/gtsdb_full_gt.txt"
        raw = self.data(name, sha, "Dataset")
        if not raw:
            return
        from project3_ml.m2.detection_data import parse_sign
        boxes = parse_sign(raw)
        dev_groups = set(random.Random(42).sample(range(60), 12))
        splits = {"train": [i for i in range(600) if i // 10 not in dev_groups],
                  "dev": [i for i in range(600) if i // 10 in dev_groups]}
        if self.migration:
            path = self.migration / "DATASET_ACCESS_IDS.json"
            expected = next(line.split()[0] for line in
                            (self.migration / "SHA256SUMS.txt").read_text().splitlines()
                            if line.split()[-1] == path.name)
            prior = json.loads(checked(path.read_bytes(), expected, path.name))
            excluded = prior["sources"]["gtsdb"]["minimum_conservative_prior_exclusion_ids"]
            splits["confirmation"] = sorted(set(range(600, 900)) - set(map(int, excluded)))
        for split, ids in splits.items():
            rows = []
            for i in ids:
                possible = (f"datasets/processed/m2h/gtsdb_dev_all/{i:05d}.png",
                            f"datasets/processed/m2r/gtsdb/{i:05d}.ppm",
                            f"datasets/processed/m2/frames/gtsdb/{i:05d}.ppm")
                pixels = next((p for n in possible if (p := self.locate(n))), None)
                rows.append(dict(id=i, group=i//10, width=1360, height=800,
                                 boxes=boxes.get(f"{i:05d}.ppm", []), pixels=pixels))
            prefix = "confirm_untouched" if split == "confirmation" else split
            if (len(rows), sum(len(r["boxes"]) for r in rows)) != (
                receipt[prefix + "_frames"], receipt[prefix + "_boxes"]
            ):
                raise ValueError(f"GTSDB {split}: historical cohort counts differ")
            yield Cohort("GTSDB", "locked", split, rows, name, sha, tuple(range(43)),
                         resolution=(1280, 768))

    def detectors(self):
        historical = self.receipt("m2r/data_audit")["cohorts"]
        coco = self.receipt("m2f/f1_dataset_audit")
        trial = {"COCO": ("coco_dev", "coco_confirmation"),
                 "Bosch": ("bosch_train", "bosch_dev", "bosch_confirmation")}
        final = {
            "COCO": [("train", coco["coco_train_30k"]["manifest"], coco["coco_train_30k"]["manifest_sha256"]),
                     ("dev", coco["coco_dev_1k_unchanged"]["manifest"], coco["coco_dev_1k_unchanged"]["manifest_sha256"]),
                     ("confirmation", coco["coco_confirm_f_preregistration"]["plan_path"],
                      coco["coco_confirm_f_preregistration"]["plan_sha256"])],
            "Bosch": [],
        }
        for dataset, keys in trial.items():
            labels = GENERAL_SIX if dataset == "COCO" else tuple(sorted({
                label for k in keys for label in historical[k]["states"]}))
            size = (960, 576) if dataset == "COCO" else (640, 640)
            candidates = [(k.split("_", 1)[1], f"datasets/processed/m2r/{k}.json",
                           historical[k]["local_sha256"], "historical_m2r", "Core") for k in keys]
            candidates += [(split, name, expected, "locked", None) for split, name, expected in final[dataset]]
            for split, name, expected, stage, bundle in candidates:
                raw = self.data(name, expected, bundle)
                if not raw:
                    continue
                rows = json.loads(raw)
                for row in rows:
                    row["pixels"] = self.locate(row["file"]) if row.get("file") else self.locate(
                        f"datasets/processed/m2f/coco_train2017_imgs/{row.get('file_name')}")
                yield Cohort(dataset, stage, split, rows, name, expected, labels, resolution=size)
