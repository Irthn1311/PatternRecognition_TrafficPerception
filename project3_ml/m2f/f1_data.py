"""F1 Dataset Expansion: Expand COCO train2017 12k -> 30k over HTTPS & pre-register fresh 600-image confirmation."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import random
import subprocess
import urllib.request
from zipfile import ZipFile

from PIL import Image

from project3_ml.gtsrb import sha256
from project3_ml.tpnet.config import GENERAL_SIX
from project3_ml.tpnet.h1_data import COCO_SIX_MAP, load_exclusions

PROCESSED_H = Path("datasets/processed/m2h")
PROCESSED_F = Path("datasets/processed/m2f")
DOWNLOADS_H = Path("datasets/downloads/m2h")
RESULTS = Path("results/m2f")

COCO_TRAIN_HTTPS = "https://s3.amazonaws.com/images.cocodataset.org/train2017/"


def _download_https(file_name: str, out_dir: Path) -> tuple[str, bool]:
    dest = out_dir / file_name
    if dest.exists() and dest.stat().st_size > 1000:
        return file_name, True
    url = COCO_TRAIN_HTTPS + file_name
    for _ in range(3):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "TrafficPerception-F1/1.0"})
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


def _probe_url(url: str) -> dict:
    try:
        out = subprocess.run(["curl", "-sIL", "--max-time", "10", url], capture_output=True, text=True)
        first = out.stdout.splitlines()[0] if out.stdout else ""
        return {"url": url, "returncode": out.returncode, "status_line": first, "stderr": out.stderr.strip()[:200]}
    except Exception as exc:
        return {"url": url, "error": str(exc)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--target-train", type=int, default=30000)
    parser.add_argument("--confirm-target", type=int, default=600)
    args = parser.parse_args()

    PROCESSED_F.mkdir(parents=True, exist_ok=True)
    RESULTS.mkdir(parents=True, exist_ok=True)

    # 1. Bounded check of BDD100K & Zenodo Bosch test (no bypassing, no stalling)
    bdd_probe = _probe_url("https://dl.cv.ethz.ch/bdd100k/data/")
    zenodo_probe = _probe_url("https://zenodo.org/records/12706046/files/dataset_test_rgb.zip?download=1")

    # 2. Load existing 12k COCO train and untouched 1k COCO dev
    old_train = json.loads((PROCESSED_H / "coco_train_12k.json").read_text(encoding="utf-8"))
    dev_1k = json.loads((PROCESSED_H / "coco_dev_1k.json").read_text(encoding="utf-8"))
    old_train_ids = {int(r["id"]) for r in old_train}
    dev_ids = {int(r["id"]) for r in dev_1k}
    assert old_train_ids.isdisjoint(dev_ids), "Train/dev ID overlap detected!"

    # 3. Read instances_train2017.json to select 18k additional diverse/rare-class/small/crowded/hard-neg images
    with ZipFile(DOWNLOADS_H / "annotations_trainval2017.zip") as zf:
        train_bytes = zf.read("annotations/instances_train2017.json")
        train_data = json.loads(train_bytes)

    photos = {img["id"]: img for img in train_data["images"]}
    boxes_by_img = defaultdict(list)
    imgs_by_cls = defaultdict(set)
    small_or_crowd_imgs = set()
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
            if min(x2 - x1, y2 - y1) < 32.0:
                small_or_crowd_imgs.add(img_id)
        else:
            small_or_crowd_imgs.add(img_id)

    rng = random.Random(202603)
    used = old_train_ids | dev_ids
    need_extra = max(0, args.target_train - len(old_train))
    chosen_extra = set()

    # Prioritize ALL remaining rare-class images (bicycle, motorcycle, bus, truck) first!
    for c in ("bicycle", "bus", "motorcycle", "truck"):
        pool = sorted(imgs_by_cls[c] - used - chosen_extra)
        take = min(len(pool), int(need_extra * 0.22))
        chosen_extra.update(rng.sample(pool, take))

    # Next prioritize small/crowded car & person scenes
    sc_pool = sorted((small_or_crowd_imgs & (imgs_by_cls["car"] | imgs_by_cls["person"])) - used - chosen_extra)
    take_sc = min(len(sc_pool), max(0, need_extra - len(chosen_extra) - int(need_extra * 0.10)))
    if take_sc > 0:
        chosen_extra.update(rng.sample(sc_pool, take_sc))

    # Add ~10% diverse hard-negative scenes (valid annotated images with 0 of the 6 classes)
    neg_pool = sorted((set(photos.keys()) - set(boxes_by_img.keys())) - used - chosen_extra)
    take_neg = min(len(neg_pool), int(need_extra * 0.10))
    if take_neg > 0:
        chosen_extra.update(rng.sample(neg_pool, take_neg))

    # Fill any remainder from remaining traffic-containing images
    rem = need_extra - len(chosen_extra)
    if rem > 0:
        pos_pool = sorted(set(boxes_by_img.keys()) - used - chosen_extra)
        chosen_extra.update(rng.sample(pos_pool, min(rem, len(pos_pool))))

    extra_ids = sorted(chosen_extra)
    img_dir = PROCESSED_H / "coco_train2017_imgs"
    img_dir.mkdir(parents=True, exist_ok=True)
    needed_files = [photos[i]["file_name"] for i in extra_ids]
    print(f"[F1] Downloading {len(needed_files)} additional COCO train2017 images over HTTPS (24 workers)...", flush=True)

    ok_files = set()
    failed = 0
    with ThreadPoolExecutor(max_workers=24) as pool:
        futs = [pool.submit(_download_https, fn, img_dir) for fn in needed_files]
        for idx, fut in enumerate(as_completed(futs), 1):
            fn, ok = fut.result()
            if ok:
                ok_files.add(fn)
            else:
                failed += 1
            if idx % 3000 == 0 or idx == len(needed_files):
                print(f"[F1] COCO progress: {idx}/{len(needed_files)} (ok={len(ok_files)}, failed={failed})", flush=True)

    extra_rows = []
    for i in extra_ids:
        ph = photos[i]
        if ph["file_name"] not in ok_files:
            continue
        extra_rows.append({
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

    full_train = old_train + extra_rows
    rng.shuffle(full_train)
    train_manifest = PROCESSED_F / "coco_train_30k.json"
    train_manifest.write_text(json.dumps(full_train, indent=2), encoding="utf-8")

    # 4. Pre-register FRESH 600-image COCO val2017 confirmation cohort
    # Strictly exclude ALL historical 1,214 IDs + ALL 500 M2-H confirmation IDs!
    exclusions = load_exclusions()["coco_val2017"]
    h_confirm = json.loads((PROCESSED_H / "coco_confirm_plan.json").read_text(encoding="utf-8"))
    h_confirm_ids = {int(r["id"]) for r in h_confirm}
    total_excluded = exclusions | h_confirm_ids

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

    rng_c = random.Random(20260309)
    confirm_set = set()
    for c in sorted(val_by_cls.keys(), key=lambda k: len(val_by_cls[k])):
        pool = sorted(val_by_cls[c] - total_excluded - confirm_set)
        k = min(100, len(pool), args.confirm_target - len(confirm_set) - 50)
        if k > 0:
            confirm_set.update(rng_c.sample(pool, k))
    val_neg = sorted((set(val_photos.keys()) - set(val_boxes.keys())) - total_excluded - confirm_set)
    confirm_set.update(rng_c.sample(val_neg, min(50, len(val_neg))))
    rem_c = args.confirm_target - len(confirm_set)
    if rem_c > 0:
        pos_pool = sorted(set(val_boxes.keys()) - total_excluded - confirm_set)
        confirm_set.update(rng_c.sample(pos_pool, min(rem_c, len(pos_pool))))

    assert confirm_set.isdisjoint(total_excluded), "Confirmation overlaps excluded val2017 IDs!"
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
    confirm_plan_path = PROCESSED_F / "coco_confirm_f_plan.json"
    confirm_plan_path.write_text(json.dumps(confirm_meta, indent=2), encoding="utf-8")

    audit = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "bdd100k_probe": bdd_probe,
        "bosch_zenodo_test_probe": zenodo_probe,
        "coco_train_30k": {
            "manifest": train_manifest.as_posix(),
            "manifest_sha256": sha256(train_manifest),
            "total_images": len(full_train),
            "retained_from_m2h": len(old_train),
            "added_in_m2f": len(extra_rows),
            "failed_downloads": failed,
            "class_boxes": dict(Counter(b["class"] for r in full_train for b in r["boxes"] if not b["crowd"])),
            "empty_negative_images": sum(1 for r in full_train if not r["boxes"]),
        },
        "coco_dev_1k_unchanged": {
            "manifest": (PROCESSED_H / "coco_dev_1k.json").as_posix(),
            "manifest_sha256": sha256(PROCESSED_H / "coco_dev_1k.json"),
            "images": len(dev_1k),
        },
        "coco_confirm_f_preregistration": {
            "plan_path": confirm_plan_path.as_posix(),
            "plan_sha256": sha256(confirm_plan_path),
            "instances_val2017_sha256": hashlib.sha256(val_bytes).hexdigest(),
            "excluded_total_val2017_ids": len(total_excluded),
            "excluded_historical": len(exclusions),
            "excluded_m2h_confirm": len(h_confirm_ids),
            "confirm_images": len(confirm_meta),
            "confirm_class_boxes": dict(Counter(b["class"] for r in confirm_meta for b in r["boxes"] if not b["crowd"])),
            "confirm_pixels_decoded": False,
        },
        "bosch_retained": {
            "train_manifest": (PROCESSED_H / "bosch_train.json").as_posix(),
            "dev_manifest": (PROCESSED_H / "bosch_dev.json").as_posix(),
            "note": "Reusing verified 2,070 Bosch train (7,060 boxes) + 732 Bosch dev (1,537 boxes) + CARLA train.",
        },
    }
    (RESULTS / "f1_dataset_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
