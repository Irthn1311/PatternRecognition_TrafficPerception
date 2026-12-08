"""H1 Dataset Expansion, Audit, and Fresh Confirmation Pre-Registration (no test pixel decoding before H5)."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import random
import re
import subprocess
import urllib.request
from zipfile import ZipFile

from PIL import Image
import yaml

from project3_ml.gtsrb import sha256
from project3_ml.m2.detection_data import parse_sign
from project3_ml.tpnet.config import GENERAL_SIX

DOWNLOADS = Path("datasets/downloads/m2h")
PROCESSED = Path("datasets/processed/m2h")
RESULTS = Path("results/m2h")
ACCESS_IDS_PATH = Path("_handoff/DATASET_ACCESS_IDS.json")

COCO_SIX_MAP = {
    1: "person",
    2: "bicycle",
    3: "car",
    4: "motorcycle",
    6: "bus",
    8: "truck",
}

GTSDB_URL = "https://sid.erda.dk/public/archives/ff17dc924eba88d5d01a807357d6614c/FullIJCNN2013.zip"
BOSCH_TRAIN_URL = "https://zenodo.org/records/12706046/files/dataset_train_rgb.zip?download=1"
COCO_ANN_URL = "http://images.cocodataset.org/annotations/annotations_trainval2017.zip"
COCO_TRAIN_IMG_BASE = "http://images.cocodataset.org/train2017/"
COCO_VAL_IMG_BASE = "http://images.cocodataset.org/val2017/"


def curl_download(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    cmd = ["curl", "-fSL", "-C", "-", "--retry", "5", "--retry-delay", "3", "-o", str(dest), url]
    subprocess.run(cmd, check=True)


def load_exclusions() -> dict[str, set[int]]:
    data = json.loads(ACCESS_IDS_PATH.read_text(encoding="utf-8"))
    src = data["sources"]
    return {
        "gtsdb_test": {int(x) for x in src["gtsdb"]["minimum_conservative_prior_exclusion_ids"]},
        "coco_val2017": {int(x) for x in src["coco"]["minimum_conservative_prior_exclusion_ids"]},
        "bosch_test": {int(x) for x in src["bosch"]["minimum_conservative_prior_exclusion_ids"]},
    }


def build_gtsdb(exclusions: set[int]) -> dict:
    zip_path = DOWNLOADS / "FullIJCNN2013.zip"
    if not zip_path.exists() or zip_path.stat().st_size < 1_600_000_000:
        print("[H1] Downloading FullIJCNN2013.zip (1.66 GB)...", flush=True)
        curl_download(GTSDB_URL, zip_path)

    out_dir = PROCESSED / "gtsdb_dev_all"
    out_dir.mkdir(parents=True, exist_ok=True)
    with ZipFile(zip_path) as zf:
        gt_name = next(n for n in zf.namelist() if n.endswith("/gt.txt"))
        gt_bytes = zf.read(gt_name)
        truth = parse_sign(gt_bytes)
        val_blocks = set(random.Random(42).sample(range(60), 12))

        train_rows, dev_rows, confirm_meta = [], [], []
        # Extract ONLY dev IDs 0..599 (NEVER extract test 600..899 before H5 freeze!)
        for i in range(600):
            fname = f"{i:05d}.ppm"
            member = f"FullIJCNN2013/{fname}"
            dest = out_dir / f"{i:05d}.png"
            if not dest.exists():
                with zf.open(member) as src_f:
                    with Image.open(src_f) as im:
                        im.convert("RGB").save(dest)
            row = {
                "id": i,
                "source": "gtsdb",
                "group": i // 10,
                "file": dest.as_posix(),
                "width": 1360,
                "height": 800,
                "annotated_classes": ["traffic_sign"],
                "boxes": truth.get(fname, []),
            }
            if (i // 10) in val_blocks:
                dev_rows.append(row)
            else:
                train_rows.append(row)

        # Pre-register strictly untouched official test IDs (metadata only, NO pixel decoding!)
        untouched_ids = sorted(set(range(600, 900)) - exclusions)
        for i in untouched_ids:
            fname = f"{i:05d}.ppm"
            confirm_meta.append({
                "id": i,
                "source": "gtsdb",
                "group": i // 10,
                "member": f"FullIJCNN2013/{fname}",
                "width": 1360,
                "height": 800,
                "annotated_classes": ["traffic_sign"],
                "boxes": truth.get(fname, []),
            })

    (PROCESSED / "gtsdb_train.json").write_text(json.dumps(train_rows, indent=2), encoding="utf-8")
    (PROCESSED / "gtsdb_dev.json").write_text(json.dumps(dev_rows, indent=2), encoding="utf-8")
    (PROCESSED / "gtsdb_confirm_plan.json").write_text(json.dumps(confirm_meta, indent=2), encoding="utf-8")
    return {
        "archive_sha256": sha256(zip_path),
        "gt_sha256": hashlib.sha256(gt_bytes).hexdigest(),
        "train_frames": len(train_rows),
        "train_boxes": sum(len(r["boxes"]) for r in train_rows),
        "dev_frames": len(dev_rows),
        "dev_boxes": sum(len(r["boxes"]) for r in dev_rows),
        "excluded_test_ids": len(exclusions),
        "confirm_untouched_frames": len(confirm_meta),
        "confirm_untouched_boxes": sum(len(r["boxes"]) for r in confirm_meta),
        "confirm_pixels_decoded": False,
    }


def build_bosch(exclusions: set[int]) -> dict:
    zip_path = DOWNLOADS / "bosch_train_rgb.zip"
    if not zip_path.exists() or zip_path.stat().st_size < 6_170_000_000:
        print("[H1] Downloading Bosch dataset_train_rgb.zip (6.18 GB)...", flush=True)
        curl_download(BOSCH_TRAIN_URL, zip_path)

    out_dir = PROCESSED / "bosch_train_full"
    out_dir.mkdir(parents=True, exist_ok=True)
    with ZipFile(zip_path) as zf:
        yaml_name = next(n for n in zf.namelist() if n.endswith((".yaml", ".yml")))
        yaml_bytes = zf.read(yaml_name)
        inventory = {Path(m).name: m for m in zf.namelist() if m.lower().endswith(".png")}
        records = yaml.safe_load(yaml_bytes)
        all_rows = []
        for idx, rec in enumerate(records):
            parts = re.split(r"[/\\]", rec["path"])
            fname = parts[-1]
            member = inventory[fname]
            dest = out_dir / fname
            if not dest.exists():
                dest.write_bytes(zf.read(member))
            boxes = []
            for lbl in rec["boxes"]:
                x1, y1, x2, y2 = [float(lbl[k]) for k in ("x_min", "y_min", "x_max", "y_max")]
                x1, y1 = max(0.0, x1), max(0.0, y1)
                x2, y2 = min(1280.0, x2), min(720.0, y2)
                if x2 > x1 and y2 > y1:
                    boxes.append({
                        "xyxy": [x1, y1, x2, y2],
                        "label": lbl["label"].casefold(),
                        "class": "traffic_light",
                        "crowd": False,
                        "occluded": bool(lbl.get("occluded", False)),
                    })
            all_rows.append({
                "id": idx,
                "source": "bosch_train",
                "recording": parts[-2],
                "file": dest.as_posix(),
                "width": 1280,
                "height": 720,
                "annotated_classes": ["traffic_light"],
                "boxes": boxes,
            })

    # Apply exact M2-R recording/block boundary split (80-frame blocks, 5-frame edge buffers, block%5==2 -> dev)
    by_rec = defaultdict(list)
    for row in all_rows:
        by_rec[row["recording"]].append(row)
    train_rows, dev_rows = [], []
    for rec_name, rlist in sorted(by_rec.items()):
        for i, row in enumerate(rlist):
            blk = i // 80
            row["group"] = f"{rec_name}/{blk}"
            if (i % 80) < 5 or (i % 80) >= 75:
                continue
            if blk % 5 == 2:
                dev_rows.append(row)
            else:
                train_rows.append(row)

    # For supervised detector training, keep frames with >=1 annotated box (following M2-R completeness rule)
    train_supervised = [r for r in train_rows if r["boxes"]]

    # Pre-register fresh Bosch test confirmation blocks (metadata ONLY via M2-R range cache, ZERO pixel decode!)
    from project3_ml.m2r.data import bosch_rows
    test_meta, test_yaml_sha = bosch_rows("bosch_test")
    buf = 150
    blocked = {i for ex in exclusions for i in range(ex - buf, ex + buf + 1)}
    remaining = set(range(len(test_meta))) - blocked

    blocks = []
    for start in range(0, len(test_meta) - 11, 12):
        ids = set(range(start, start + 12))
        if ids <= remaining:
            sup = Counter(b["label"] for i in ids for b in test_meta[i]["boxes"])
            has_empty = any(not test_meta[i]["boxes"] for i in ids)
            blocks.append((start, sup, has_empty))

    # Deterministic state-stratified block selection aiming >=50 each red, yellow, green from >=3 separated blocks
    rng = random.Random(2026)
    selected_starts: list[int] = []
    totals = Counter()
    state_blocks = Counter()

    def can_add(st: int) -> bool:
        return all(abs(st - o) >= 72 for o in selected_starts)

    # First ensure yellow (rarest), then red, then green, then off/empty
    for target_state, min_boxes, min_blks in (("yellow", 50, 3), ("red", 50, 3), ("green", 50, 3), ("off", 20, 2)):
        cands = [b for b in blocks if b[1][target_state] > 0 and can_add(b[0])]
        cands.sort(key=lambda b: (-b[1][target_state], b[0]))
        for st, sup, _ in cands:
            if totals[target_state] >= min_boxes and state_blocks[target_state] >= min_blks:
                break
            if not can_add(st):
                continue
            selected_starts.append(st)
            totals.update(sup)
            for s_name, cnt in sup.items():
                if cnt > 0:
                    state_blocks[s_name] += 1

    # Add 2 empty-inclusive blocks if available
    empty_cands = [b for b in blocks if b[2] and can_add(b[0])]
    rng.shuffle(empty_cands)
    for st, sup, _ in empty_cands[:2]:
        if can_add(st):
            selected_starts.append(st)
            totals.update(sup)

    confirm_meta = []
    for st in sorted(selected_starts):
        for i in range(st, st + 12):
            row = dict(test_meta[i])
            row["group"] = f"clip-{st}"
            row["annotated_classes"] = ["traffic_light"]
            confirm_meta.append(row)

    (PROCESSED / "bosch_train_all.json").write_text(json.dumps(train_rows, indent=2), encoding="utf-8")
    (PROCESSED / "bosch_train.json").write_text(json.dumps(train_supervised, indent=2), encoding="utf-8")
    (PROCESSED / "bosch_dev.json").write_text(json.dumps(dev_rows, indent=2), encoding="utf-8")
    (PROCESSED / "bosch_confirm_plan.json").write_text(json.dumps(confirm_meta, indent=2), encoding="utf-8")

    return {
        "train_archive_sha256": sha256(zip_path),
        "train_yaml_sha256": hashlib.sha256(yaml_bytes).hexdigest(),
        "test_yaml_sha256": test_yaml_sha,
        "train_all_frames": len(train_rows),
        "train_supervised_frames": len(train_supervised),
        "train_boxes": sum(len(r["boxes"]) for r in train_supervised),
        "train_state_counts": dict(Counter(b["label"] for r in train_supervised for b in r["boxes"])),
        "dev_frames": len(dev_rows),
        "dev_boxes": sum(len(r["boxes"]) for r in dev_rows),
        "dev_state_counts": dict(Counter(b["label"] for r in dev_rows for b in r["boxes"])),
        "excluded_test_ids": len(exclusions),
        "adjacency_buffer_frames": buf,
        "confirm_blocks": len(selected_starts),
        "confirm_frames": len(confirm_meta),
        "confirm_state_counts": dict(totals),
        "confirm_state_blocks": dict(state_blocks),
        "confirm_pixels_decoded": False,
    }


def _download_one_coco(file_name: str, out_dir: Path, base_url: str) -> tuple[str, bool]:
    dest = out_dir / file_name
    if dest.exists() and dest.stat().st_size > 1000:
        return file_name, True
    url = base_url + file_name
    for _ in range(3):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "TrafficPerception-H1/1.0"})
            with urllib.request.urlopen(req, timeout=20) as resp:
                data = resp.read()
            tmp = dest.with_suffix(".tmp")
            tmp.write_bytes(data)
            with Image.open(tmp) as im:
                im.verify()
            tmp.replace(dest)
            return file_name, True
        except Exception:
            continue
    return file_name, False


def build_coco(exclusions: set[int], train_target: int = 12000, dev_target: int = 1000, confirm_target: int = 500) -> dict:
    ann_zip = DOWNLOADS / "annotations_trainval2017.zip"
    if not ann_zip.exists() or ann_zip.stat().st_size < 250_000_000:
        print("[H1] Downloading COCO annotations_trainval2017.zip (252 MB)...", flush=True)
        curl_download(COCO_ANN_URL, ann_zip)

    with ZipFile(ann_zip) as zf:
        train_json_bytes = zf.read("annotations/instances_train2017.json")
        train_data = json.loads(train_json_bytes)

    photos = {img["id"]: img for img in train_data["images"]}
    boxes_by_img = defaultdict(list)
    imgs_by_cls = defaultdict(set)
    for ann in train_data["annotations"]:
        cid = ann["category_id"]
        if cid not in COCO_SIX_MAP:
            continue
        img_id = ann["image_id"]
        ph = photos[img_id]
        x, y, w, h = ann["bbox"]
        x1, y1 = max(0.0, float(x)), max(0.0, float(y))
        x2, y2 = min(float(ph["width"]), float(x + w)), min(float(ph["height"]), float(y + h))
        if x2 <= x1 + 1.0 or y2 <= y1 + 1.0:
            continue
        cls_name = COCO_SIX_MAP[cid]
        boxes_by_img[img_id].append({
            "xyxy": [x1, y1, x2, y2],
            "class": cls_name,
            "crowd": bool(ann["iscrowd"]),
            "area": float(ann["area"]),
        })
        if not ann["iscrowd"]:
            imgs_by_cls[cls_name].add(img_id)

    rng = random.Random(2026)
    all_ids = sorted(photos.keys())
    neg_ids = sorted(set(all_ids) - set(boxes_by_img.keys()))

    # 1. Select disjoint dev (1,000) and train (12,000) with rare-class priority + ~8% negatives
    def select_stratified(total_n: int, used: set[int]) -> list[int]:
        chosen = set()
        # Rare classes first: bicycle, motorcycle, bus, truck, car, person
        rare_order = sorted(imgs_by_cls.keys(), key=lambda c: len(imgs_by_cls[c]))
        per_cls_quota = int(total_n * 0.22)
        for c in rare_order:
            pool = sorted(imgs_by_cls[c] - used - chosen)
            k = min(per_cls_quota, len(pool), total_n - len(chosen) - int(total_n * 0.08))
            if k > 0:
                chosen.update(rng.sample(pool, k))
        # Diverse negative scenes (~8%)
        neg_quota = min(int(total_n * 0.08), len(neg_ids))
        neg_pool = sorted(set(neg_ids) - used - chosen)
        if neg_quota > 0 and neg_pool:
            chosen.update(rng.sample(neg_pool, min(neg_quota, len(neg_pool))))
        # Fill remainder from traffic-containing images
        rem = total_n - len(chosen)
        if rem > 0:
            pos_pool = sorted(set(boxes_by_img.keys()) - used - chosen)
            chosen.update(rng.sample(pos_pool, min(rem, len(pos_pool))))
        out = list(chosen)
        rng.shuffle(out)
        return out

    used_ids: set[int] = set()
    dev_ids = select_stratified(dev_target, used_ids)
    used_ids.update(dev_ids)
    train_ids = select_stratified(train_target, used_ids)

    # Download images concurrently (24 workers)
    img_dir = PROCESSED / "coco_train2017_imgs"
    img_dir.mkdir(parents=True, exist_ok=True)
    needed_files = [photos[i]["file_name"] for i in (dev_ids + train_ids)]
    print(f"[H1] Downloading {len(needed_files)} COCO train2017 images (24 workers)...", flush=True)
    ok_files = set()
    failed = 0
    with ThreadPoolExecutor(max_workers=24) as pool:
        futs = [pool.submit(_download_one_coco, fn, img_dir, COCO_TRAIN_IMG_BASE) for fn in needed_files]
        for idx, fut in enumerate(as_completed(futs), 1):
            fn, ok = fut.result()
            if ok:
                ok_files.add(fn)
            else:
                failed += 1
            if idx % 2000 == 0 or idx == len(needed_files):
                print(f"[H1] COCO progress: {idx}/{len(needed_files)} (ok={len(ok_files)}, failed={failed})", flush=True)

    def make_rows(id_list: list[int]) -> list[dict]:
        rows = []
        for i in id_list:
            ph = photos[i]
            if ph["file_name"] not in ok_files:
                continue
            rows.append({
                "id": i,
                "source": "coco_train2017",
                "group": i,
                "file": (img_dir / ph["file_name"]).as_posix(),
                "width": ph["width"],
                "height": ph["height"],
                "license_id": ph["license"],
                "annotated_classes": list(GENERAL_SIX),
                "boxes": boxes_by_img.get(i, []),
            })
        return rows

    train_rows = make_rows(train_ids)
    dev_rows = make_rows(dev_ids)
    # Nested subsets (preserving stratified shuffle order)
    (PROCESSED / "coco_train_4k.json").write_text(json.dumps(train_rows[:4000], indent=2), encoding="utf-8")
    (PROCESSED / "coco_train_8k.json").write_text(json.dumps(train_rows[:8000], indent=2), encoding="utf-8")
    (PROCESSED / "coco_train_12k.json").write_text(json.dumps(train_rows, indent=2), encoding="utf-8")
    (PROCESSED / "coco_dev_1k.json").write_text(json.dumps(dev_rows, indent=2), encoding="utf-8")

    # Pre-register 500 untouched COCO val2017 confirmation IDs (metadata ONLY, ZERO pixel decoding!)
    val_ann_path = Path("datasets/downloads/migration_annotations/coco_instances_val2017.json")
    val_bytes = val_ann_path.read_bytes()
    val_data = json.loads(val_bytes)
    val_photos = {img["id"]: img for img in val_data["images"]}
    val_boxes = defaultdict(list)
    val_by_cls = defaultdict(set)
    for ann in val_data["annotations"]:
        cid = ann["category_id"]
        if cid not in COCO_SIX_MAP:
            continue
        img_id = ann["image_id"]
        ph = val_photos[img_id]
        x, y, w, h = ann["bbox"]
        x1, y1 = max(0.0, float(x)), max(0.0, float(y))
        x2, y2 = min(float(ph["width"]), float(x + w)), min(float(ph["height"]), float(y + h))
        if x2 <= x1 + 1.0 or y2 <= y1 + 1.0:
            continue
        cls_name = COCO_SIX_MAP[cid]
        val_boxes[img_id].append({
            "xyxy": [x1, y1, x2, y2],
            "class": cls_name,
            "crowd": bool(ann["iscrowd"]),
            "area": float(ann["area"]),
        })
        if not ann["iscrowd"]:
            val_by_cls[cls_name].add(img_id)

    rng_c = random.Random(2026)
    confirm_set = set()
    for c in sorted(val_by_cls.keys(), key=lambda k: len(val_by_cls[k])):
        pool = sorted(val_by_cls[c] - exclusions - confirm_set)
        k = min(85, len(pool), confirm_target - len(confirm_set) - 40)
        if k > 0:
            confirm_set.update(rng_c.sample(pool, k))
    val_neg_pool = sorted((set(val_photos.keys()) - set(val_boxes.keys())) - exclusions - confirm_set)
    confirm_set.update(rng_c.sample(val_neg_pool, min(40, len(val_neg_pool))))
    rem = confirm_target - len(confirm_set)
    if rem > 0:
        pos_pool = sorted(set(val_boxes.keys()) - exclusions - confirm_set)
        confirm_set.update(rng_c.sample(pos_pool, min(rem, len(pos_pool))))

    confirm_meta = []
    for i in sorted(confirm_set):
        ph = val_photos[i]
        confirm_meta.append({
            "id": i,
            "source": "coco_val2017",
            "group": i,
            "file_name": ph["file_name"],
            "width": ph["width"],
            "height": ph["height"],
            "license_id": ph["license"],
            "annotated_classes": list(GENERAL_SIX),
            "boxes": val_boxes.get(i, []),
        })
    (PROCESSED / "coco_confirm_plan.json").write_text(json.dumps(confirm_meta, indent=2), encoding="utf-8")

    return {
        "annotations_zip_sha256": sha256(ann_zip),
        "instances_train2017_sha256": hashlib.sha256(train_json_bytes).hexdigest(),
        "instances_val2017_sha256": hashlib.sha256(val_bytes).hexdigest(),
        "train_images": len(train_rows),
        "train_failed_downloads": failed,
        "train_class_boxes": dict(Counter(b["class"] for r in train_rows for b in r["boxes"] if not b["crowd"])),
        "dev_images": len(dev_rows),
        "dev_class_boxes": dict(Counter(b["class"] for r in dev_rows for b in r["boxes"] if not b["crowd"])),
        "excluded_val2017_ids": len(exclusions),
        "confirm_images": len(confirm_meta),
        "confirm_class_boxes": dict(Counter(b["class"] for r in confirm_meta for b in r["boxes"] if not b["crowd"])),
        "confirm_pixels_decoded": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sources", nargs="+", default=["gtsdb", "bosch", "coco"], choices=["gtsdb", "bosch", "coco"])
    args = parser.parse_args()

    DOWNLOADS.mkdir(parents=True, exist_ok=True)
    PROCESSED.mkdir(parents=True, exist_ok=True)
    RESULTS.mkdir(parents=True, exist_ok=True)

    exclusions = load_exclusions()
    audit_path = RESULTS / "h1_dataset_audit.json"
    audit = json.loads(audit_path.read_text(encoding="utf-8")) if audit_path.exists() else {}
    audit["timestamp_utc"] = datetime.now(timezone.utc).isoformat()
    audit["bdd100k"] = {
        "status": "BLOCKED_DNS_UNRESOLVED",
        "url_probed": "https://dl.cv.ethz.ch/bdd100k/data/",
        "error": "curl: (6) Could not resolve host: dl.cv.ethz.ch",
        "fallback_activated": "COCO train2017 stratified 6-class road/traffic subset (12k train, 1k dev) + full GTSDB (480/120) + full Bosch train (~3.5k/850)",
    }

    if "gtsdb" in args.sources:
        audit["gtsdb"] = build_gtsdb(exclusions["gtsdb_test"])
        audit_path.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    if "bosch" in args.sources:
        audit["bosch"] = build_bosch(exclusions["bosch_test"])
        audit_path.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    if "coco" in args.sources:
        audit["coco"] = build_coco(exclusions["coco_val2017"])
        audit_path.write_text(json.dumps(audit, indent=2), encoding="utf-8")

    # Also write public confirmation pre-registration summary (IDs, counts, hashes, NO test pixels)
    prereg = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "selection_seed": 2026,
        "pixels_decoded": False,
        "exclusion_source": "_handoff/DATASET_ACCESS_IDS.json",
        "gtsdb": audit.get("gtsdb", {}),
        "bosch": audit.get("bosch", {}),
        "coco": audit.get("coco", {}),
    }
    (RESULTS / "h1_confirmation_preregistration.json").write_text(json.dumps(prereg, indent=2), encoding="utf-8")
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
