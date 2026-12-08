"""Lock source membership and materialize research frames from official ZIP members."""
import argparse
import copy
import hashlib
import random
import re
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from zipfile import ZipFile

import yaml
from PIL import Image

from project3_ml.gtsrb import sha256
from project3_ml.m1.data import read_json, write_json
from project3_ml.m2.acquire import ArchiveIndex, RemoteArchive, SOURCES
from project3_ml.m2.detection_data import COCO_CLASSES, parse_sign
from project3_ml.m2.lights_data import CACHE as M2_CACHE

CACHE = Path("datasets/processed/m2r")
DOWNLOADS = Path("datasets/downloads/m2r")
RESULTS = Path("results/m2r")
RUNS = Path("runs/m2r")
PLAN = RESULTS / "cohorts.json"
LOCAL_PLAN = CACHE / "cohort_annotations.json"
SEED = 2303
BOSCH = "https://zenodo.org/records/12706046/files/"
CONFIRM_KEYS = {"gtsdb_confirmation", "coco_confirmation", "bosch_confirmation"}
ACQUISITION = RESULTS / "acquisition.json"


def archive(source):
    urls = SOURCES | {
        "bosch_train": (BOSCH + "dataset_train_rgb.zip?download=1", None, 6179029947),
        "bosch_test": (BOSCH + "dataset_test_rgb.zip?download=1", None, 12160942862),
    }
    url, _, size = urls[source]
    result = object.__new__(RemoteArchive)
    result.reader = ArchiveIndex(url, size, DOWNLOADS / source)
    with ZipFile(result.reader) as handle:
        result.members = {member.filename: member for member in handle.infolist()}
    return result


def box_size(box):
    x, y, xx, yy = box["xyxy"]
    return (xx - x, yy - y)


def gtsdb():
    source = archive("gtsdb")
    truth_name, = [name for name in source.namelist() if name.endswith("/gt.txt")]
    truth_bytes = source.read(truth_name)
    truth = parse_sign(truth_bytes)
    old = read_json(M2_CACHE / "gtsdb_manifest.json")
    old_test = {row["id"] for row in old if row["split"] == "holdout"}
    val_blocks = set(random.Random(42).sample(range(60), 12))
    assert all((row["id"] // 10 in val_blocks) == (row["split"] == "val")
               for row in old if row["id"] < 600)
    heldout = sorted(set(range(600, 900)) - old_test)
    # Preserve all remaining official held-out IDs.
    groups = {key: [] for key in ("train", "dev", "confirmation")}
    for i in list(range(600)) + heldout:
        filename = f"{i:05}.ppm"
        split = "confirmation" if i >= 600 else ("dev" if i // 10 in val_blocks else "train")
        groups[split].append({"id": i, "source": "gtsdb", "group": i // 10,
                              "member": f"FullIJCNN2013/{filename}", "width": 1360, "height": 800,
                              "boxes": truth.get(filename, [])})
    return groups, {"gt_sha256": hashlib.sha256(truth_bytes).hexdigest(), "excluded_old": sorted(old_test),
                    "split_rule": "M2 contiguous 10-frame development block assignment; all remaining official test IDs."}


def coco():
    import json

    labels = archive("coco_labels").read("annotations/instances_val2017.json")
    data = json.loads(labels)
    old = read_json(M2_CACHE / "coco_manifest.json")
    excluded = {row["id"] for row in old if row["split"] == "holdout"}
    old_dev = {row["id"] for row in old if row["split"] == "val"}
    photos = {row["id"]: row for row in data["images"]}
    lookup = defaultdict(list)
    by_cat = defaultdict(set)
    for box in data["annotations"]:
        i, cls = box["image_id"], box["category_id"]
        if cls not in COCO_CLASSES:
            continue
        x, y, w, h = box["bbox"]
        xyxy = [max(0., x), max(0., y), min(x + w, photos[i]["width"]), min(y + h, photos[i]["height"])]
        if xyxy[2] <= xyxy[0] or xyxy[3] <= xyxy[1]:
            continue
        lookup[i].append({"xyxy": xyxy, "class": COCO_CLASSES[cls], "crowd": bool(box["iscrowd"]), "area": box["area"]})
        if not box["iscrowd"]:
            by_cat[cls].add(i)

    rng = random.Random(SEED)
    used = excluded | old_dev
    cohorts = {}
    for split, quota in (("dev", 7), ("confirmation", 18)):
        selected = set()
        for cat in sorted(by_cat, key=lambda key: (len(by_cat[key]), key)):
            candidates = sorted(by_cat[cat] - used)
            chosen = set(rng.sample(candidates, min(quota, len(candidates))))
            selected |= chosen
            used |= chosen
        negative = set(rng.sample(sorted(set(photos) - set(lookup) - used), quota))
        selected |= negative
        used |= negative
        if split == "dev":
            selected |= old_dev
        cohorts[split] = [{"id": i, "source": "coco_images", "group": i, "member": f"val2017/{photos[i]['file_name']}",
                           "width": photos[i]["width"], "height": photos[i]["height"], "license_id": photos[i]["license"],
                           "boxes": lookup.get(i, [])} for i in sorted(selected)]
    return cohorts, {"annotation_sha256": hashlib.sha256(labels).hexdigest(), "excluded_old": sorted(excluded),
                     "scope": "COCO val2017; upstream COCO pretrained benchmark overlap. Source sequence metadata unavailable."}


def bosch_rows(source):
    zipped = archive(source)
    name, = [member for member in zipped.namelist() if member.endswith((".yaml", ".yml"))]
    labels = zipped.read(name)
    inventory = {Path(member).name: member for member in zipped.namelist() if member.lower().endswith(".png")}
    rows = []
    for index, record in enumerate(yaml.safe_load(labels)):
        parts = re.split(r"[/\\]", record["path"])
        filename = parts[-1]
        if filename not in inventory:
            raise ValueError("Bosch image missing from official inventory")
        boxes = []
        for label in record["boxes"]:
            x, y, xx, yy = [float(label[name]) for name in ("x_min", "y_min", "x_max", "y_max")]
            area = [max(0., x), max(0., y), min(1280., xx), min(720., yy)]
            if area[2] > area[0] and area[3] > area[1]:
                boxes.append({"xyxy": area, "label": label["label"].casefold(), "class": "traffic_light",
                              "crowd": False, "occluded": bool(label.get("occluded", False))})
        recording = parts[-2]
        rows.append({"id": index, "source": source, "member": inventory[filename], "recording": recording,
                     "width": 1280, "height": 720, "boxes": boxes})
    return rows, hashlib.sha256(labels).hexdigest()


def bosch():
    training, train_hash = bosch_rows("bosch_train")
    testing, test_hash = bosch_rows("bosch_test")
    assert len(training) == 5093 and len(testing) == 8334
    # Read the recording path where available. Contiguous windows are only a proxy
    # when one path covers different drives.
    rng = random.Random(SEED)
    records = defaultdict(list)
    for row in training:
        records[row["recording"]].append(row)
    partitions = defaultdict(list)
    for recording, rows in sorted(records.items()):
        for i, row in enumerate(rows):
            block = i // 80
            row["group"] = f"{recording}/{block}"
            if i % 80 in range(0, 5) or i % 80 in range(75, 80):
                continue
            split = "dev" if block % 5 == 2 else "train"
            partitions[split].append(row)

    def stratified(rows, quota):
        # Label-first coverage. Include unannotated frames for per-frame FP
        # diagnostics, but exclude them from supervised Bosch training.
        sample = {}
        for name in ("yellow", "red", "green", "off", "empty"):
            eligible = [row for row in rows if row["id"] not in sample and (
                not row["boxes"] if name == "empty" else any(box["label"] == name for box in row["boxes"])
            )]
            for row in rng.sample(eligible, min(quota // 8, len(eligible))):
                sample[row["id"]] = row
        remaining = [row for row in rows if row["id"] not in sample]
        for row in rng.sample(remaining, min(len(remaining), quota - len(sample))):
            sample[row["id"]] = row
        return sorted(sample.values(), key=lambda row: row["id"])

    old_ids = {row["index"] for row in read_json(M2_CACHE / "bosch_manifest.json")["images"]}
    buffer = 150
    remaining = set(range(len(testing))) - {i for old in old_ids for i in range(old-buffer, old+buffer+1)}
    blocks = []
    for start in range(0, len(testing) - 11, 12):
        ids = set(range(start, start + 12))
        if ids <= remaining:
            support = Counter(box["label"] for i in ids for box in testing[i]["boxes"])
            blocks.append((start, support, any(not testing[i]["boxes"] for i in ids)))
    selected = []
    for name in ("yellow", "red", "green", "off", "empty", "yellow", "red", "green", "off", "empty"):
        candidates = [item for item in blocks if all(abs(item[0] - other) >= 72 for other in selected)
                      and (item[2] if name == "empty" else item[1][name] > 0)]
        if candidates:
            selected.append(rng.choice(sorted(candidates))[0])
    if not selected:
        raise ValueError("No Bosch test block clears adjacency buffer")
    confirmation = []
    for start in sorted(selected):
        for i in range(start, start + 12):
            row = testing[i]
            row["group"] = f"clip-{start}"
            confirmation.append(row)
    return {"train": stratified(partitions["train"], 500), "dev": stratified(partitions["dev"], 100),
            "confirmation": confirmation}, {
                "train_annotations_sha256": train_hash, "test_annotations_sha256": test_hash,
                "excluded_old": sorted(old_ids), "adjacency_buffer_frames": buffer, "block_starts": sorted(selected),
                "training_recordings": dict(Counter(row["recording"] for row in training)),
                "training_labels": dict(Counter(box["label"] for row in training for box in row["boxes"])),
                "scope": "Official train/test sources; recording and padded 80-row train windows are proxies. "
                         "Confirmation blocks are selected by annotations only; missing-box frames are diagnostics."}


def make_plan():
    if PLAN.exists():
        raise ValueError("Existing cohort plan is immutable")
    groups, source_receipts = {}, {}
    for name, plan in (("gtsdb", gtsdb), ("coco", coco), ("bosch", bosch)):
        splits, detail = plan()
        source_receipts[name] = detail
        sets = [{row["id"] for row in rows} for rows in splits.values()]
        if name != "bosch":
            assert len(set.union(*sets)) == sum(map(len, sets))
        for split, rows in splits.items():
            if split == "confirmation":
                assert not {row["id"] for row in rows} & set(detail["excluded_old"])
            groups[f"{name}_{split}"] = rows
        print(name, {split: len(rows) for split, rows in splits.items()}, flush=True)
    # Confirmation image membership is committed before any model selection.
    write_json(LOCAL_PLAN, groups)
    write_json(PLAN, {"seed": SEED, "sources": source_receipts,
                      "local_annotations_sha256": sha256(LOCAL_PLAN),
                      "cohorts": {key: [row["id"] for row in values] for key, values in groups.items()},
                      "confirmation_pixels_opened": False,
                      "objectives": {"sign": {"recall": .60, "precision": .70},
                                     "light": {"recall": .50, "precision": .70},
                                     "general": {"max_person_motorcycle_recall_drop": .03,
                                                 "max_macro_fp_per_frame_increase": .35},
                                     "red_as_green": 0},
                      "protocol": "One paired FP32 confirmation pass, COCO AP50:95 and IoU>=.5 ranked greedy "
                                  "operating point, source width/min/max side bins, exact M2 baseline."})


def verify_published(path, commit):
    import subprocess

    def git(*args):
        return subprocess.check_output(["git", *args]).strip()
    branch = b"refs/heads/feat/m2-r-perception-refinement"
    tip = git("ls-remote", "origin", branch.decode()).split()[0].decode()
    if subprocess.run(["git", "merge-base", "--is-ancestor", commit, tip], check=False).returncode:
        raise ValueError("Freeze commit has not been published on M2-R")
    if git("show", f"{commit}:{path.as_posix()}") != path.read_bytes().strip():
        raise ValueError("Working receipt differs from published freeze")


def materialize(keys, commit=None):
    plan = read_json(PLAN)
    if sha256(LOCAL_PLAN) != plan["local_annotations_sha256"]:
        raise ValueError("Local cohort annotations differ from the locked inventory")
    groups = read_json(LOCAL_PLAN)
    if set(keys) & CONFIRM_KEYS:
        if not commit:
            raise ValueError("Confirmation acquisition requires the published model freeze")
        freeze = RESULTS / "freeze.json"
        verify_published(freeze, commit)
        config = read_json(freeze)
        if config["data_plan_sha256"] != sha256(PLAN) or config["acquisition_sha256"] != sha256(ACQUISITION):
            raise ValueError("Cohort plan differs from model freeze")
    for key in keys:
        rows = selected_rows(key, groups)
        if not rows:
            continue
        source = rows[0]["source"]
        zipped = archive(source)
        directory = CACHE / source
        directory.mkdir(parents=True, exist_ok=True)

        def fetch(item):
            row = copy.deepcopy(item)
            path = directory / Path(row["member"]).name
            member = zipped.members[row["member"]]
            if not path.exists():
                temporary = path.with_suffix(".partial")
                former = M2_CACHE / "frames" / ("coco" if source == "coco_images" else source) / path.name
                payload = former.read_bytes() if former.is_file() else zipped.read(row["member"])
                temporary.write_bytes(payload)
                temporary.replace(path)
            import zlib
            payload = path.read_bytes()
            if len(payload) != member.file_size or zlib.crc32(payload) != member.CRC:
                raise ValueError(f"Local CRC mismatch for {path.name}")
            with Image.open(path) as image:
                image.load()
                if image.size != (row["width"], row["height"]):
                    raise ValueError(f"Image dimensions differ for {path.name}")
            row.update(file=path.as_posix(), sha256=hashlib.sha256(payload).hexdigest(), crc32=member.CRC)
            return row

        with ThreadPoolExecutor(max_workers=16) as pool:
            records = list(pool.map(fetch, rows))
        target = CACHE / f"{key}.json"
        write_json(target, records)
        print(f"{key}: {len(records)} verified images SHA256 {sha256(target)}", flush=True)


def rows(key):
    return read_json(CACHE / f"{key}.json")


def selected_rows(key, groups=None):
    if groups is None:
        groups = read_json(LOCAL_PLAN)
    if ACQUISITION.exists():
        bounded = read_json(ACQUISITION)["selected_ids"].get(key)
        if bounded is not None:
            return [row for row in groups[key] if row["id"] in set(bounded)]
    return groups[key]


def bound_sign_acquisition():
    """Preserve old development members, then fill a quota round-robin by ID block."""
    if ACQUISITION.exists():
        raise ValueError("Acquisition policy already exists")
    groups = read_json(LOCAL_PLAN)
    old = read_json(M2_CACHE / "gtsdb_manifest.json")
    selected_ids = {}
    for split, n in (("train", 320), ("dev", 90), ("confirmation", 120)):
        key = "gtsdb_" + split
        seed = random.Random(SEED + n)
        old_members = {row["id"] for row in old if row["split"] == ("val" if split == "dev" else split)}
        bins = defaultdict(list)
        for row in groups[key]:
            if row["id"] not in old_members:
                bins[row["group"]].append(row["id"])
        for members in bins.values():
            seed.shuffle(members)
        order = sorted(bins)
        seed.shuffle(order)
        selected = set(old_members)
        while len(selected) < n:
            for group in order:
                if bins[group] and len(selected) < n:
                    selected.add(bins[group].pop())
        selected_ids[key] = sorted(selected)
    write_json(ACQUISITION, {"plan_sha256": sha256(PLAN), "selected_ids": selected_ids,
                            "decision": "Official GTSDB 4 MiB HTTPS range timed out on both publisher hosts at 35s. "
                                        "Bound the subset before R2 selection to 320 train, 90 dev, 120 confirmation. "
                                        "Use seeded round robin by locked 10-frame block with full original dev coverage."})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("keys", nargs="*")
    parser.add_argument("--plan", action="store_true")
    parser.add_argument("--bound-sign-acquisition", action="store_true")
    parser.add_argument("--freeze-commit")
    args = parser.parse_args()
    if args.plan:
        make_plan()
    if args.bound_sign_acquisition:
        bound_sign_acquisition()
    if args.keys:
        materialize(args.keys, args.freeze_commit)
