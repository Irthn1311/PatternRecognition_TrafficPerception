"""Verify the frozen release and retrieve the exact GTSDB TRAIN notebook example."""

import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

from project1_api.final_model import FREEZE, FREEZE_SHA256, ROOT, read_approved_freeze

EXPECTED_GTSDB = "df36f79d891f76f6c80d356de555f7f9bc8adfdf66d12fe032be1f6000cf1771"
GTSDB_MEMBER = "FullIJCNN2013/00000.ppm"
GTSDB_SAMPLE = ROOT / "team_samples/gtsdb-train-00000.ppm"
GTSDB_MANIFEST = "project3_ml/notebooks/team_gtsdb_example.json"
TRAIN_RECEIPTS = ("runs/m2f/f2_general/receipt.json",
                  "runs/m2f/f3_light/tpnet_light_f3/receipt.json")


def sha(data):
    return hashlib.sha256(data).hexdigest()


def require_file(relative, expected):
    file = ROOT / relative
    if not file.is_file() or sha(file.read_bytes()) != expected:
        raise ValueError(f"Missing or differing file: {relative}")
    return file


def verify():
    require_file(FREEZE, FREEZE_SHA256)
    freeze = read_approved_freeze()
    for name, expected in freeze["frozen_code_sha256"].items():
        require_file(name, expected)
    for row in freeze["models"].values():
        require_file(row["path"], row["sha256"])
    files = {row["path"]: row["sha256"] for row in
             json.loads((ROOT / "results/m3i/bundle_restore.json").read_bytes())["files"]}
    for path in TRAIN_RECEIPTS:
        require_file(path, files[path])
    from project1_api.product_catalog import catalog

    samples = catalog()
    if samples:
        for row in samples.values():
            require_file("demo_gallery/" + row["file"], row["sha256"])
            if row.get("thumbnail"):
                require_file("demo_gallery/" + row["thumbnail"], row["thumbnail_sha256"])
    else:
        samples = json.loads((ROOT / "team_samples/provenance.json").read_bytes())["files"]
        for path, row in samples.items():
            if Path(path).name != path:
                raise ValueError(f"Unexpected sample name: {path}")
            require_file(f"team_samples/{path}", row["sha256"])
    return {"verified_weights": len(freeze["models"]), "verified_frozen_sources": len(freeze["frozen_code_sha256"]),
            "verified_samples": len(samples), "training_receipts": len(TRAIN_RECEIPTS),
            "gtsdb_acquired": GTSDB_SAMPLE.is_file() and sha(GTSDB_SAMPLE.read_bytes()) == EXPECTED_GTSDB}


def acquire_gtsdb(archive=None):
    if GTSDB_SAMPLE.exists():
        return require_file(GTSDB_SAMPLE, EXPECTED_GTSDB)
    if archive:
        with ZipFile(archive) as source:
            data = source.read(GTSDB_MEMBER)
    else:
        from project3_ml.m2.acquire import RemoteArchive

        with RemoteArchive("gtsdb") as source:
            data = source.read(GTSDB_MEMBER)
    if sha(data) != EXPECTED_GTSDB:
        raise ValueError("GTSDB member differs from the exact historical TRAIN image")
    GTSDB_SAMPLE.parent.mkdir(parents=True, exist_ok=True)
    with GTSDB_SAMPLE.open("xb") as output:
        output.write(data)
    return GTSDB_SAMPLE


def training_example():
    row = json.loads((ROOT / GTSDB_MANIFEST).read_bytes())
    try:
        require_file(row["file"], row["sha256"])
    except ValueError as exc:
        raise ValueError("Obtain the exact TRAIN sample with python -m project3_ml.team_handoff fetch-train") from exc
    return row


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("verify", "fetch-train"))
    parser.add_argument("--archive", type=Path, help="Optional official FullIJCNN2013.zip supplied by the recipient")
    args = parser.parse_args()
    if args.command == "fetch-train":
        print(acquire_gtsdb(args.archive).relative_to(ROOT))
    else:
        print(json.dumps(verify(), indent=2))
