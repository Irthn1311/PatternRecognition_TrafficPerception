"""Publish only the fixed, attributed demo library committed to this branch."""

import json
import re
from pathlib import Path

DIRECTORY = Path(__file__).resolve().parents[1] / "demo_gallery"
KINDS = {"image", "sign", "light", "video"}
FILENAME = re.compile(r"[a-z0-9-]+\.(?:jpg|png|mp4)")


def catalog(directory=DIRECTORY):
    manifest = directory / "manifest.json"
    if not manifest.is_file():
        return {}
    entries = json.loads(manifest.read_bytes())
    indexed = {}
    for row in entries:
        key, name = row["id"], row["file"]
        if (key in indexed or not re.fullmatch(r"[a-z0-9-]{1,64}", key) or not FILENAME.fullmatch(name) or
                row["kind"] not in KINDS or not re.fullmatch(r"[a-f0-9]{64}", row["sha256"]) or
                not all(row.get(field) for field in ("name", "tags", "source", "split", "license", "attribution"))):
            raise ValueError(f"Invalid demo catalog item {key}")
        thumb = row.get("thumbnail")
        if thumb and (not FILENAME.fullmatch(thumb) or not re.fullmatch(r"[a-f0-9]{64}", row["thumbnail_sha256"])):
            raise ValueError(f"Invalid demo thumbnail {key}")
        for filename in (name, thumb):
            if filename and (not (directory / filename).resolve().is_relative_to(directory.resolve()) or
                             not (directory / filename).is_file()):
                raise ValueError(f"Demo source missing: {filename}")
        indexed[key] = row
    return indexed
