"""Validate every M2-H transfer member, then install only the approved payload."""
import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import shutil
import stat
import subprocess
import tempfile
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
PARENT = "fdd44559fad6aad14dafdb5ef43f11e1fecfedef"
FREEZE = "results/m2h/freeze.json"
SUMMARY = "results/m2h/summary.json"
MANIFEST = "M2H_BUNDLE_MANIFEST.json"
SUPPORT = {"requirements-windows-m2h-inference.txt", "WINDOWS_M2H_INFERENCE_GUIDE.md"}
EXPECTED_FREEZE = "b0b890f28fc20e33ab9a94231d4725fbac61f56c3cf2782ab76d42d176a897cb"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def validate_members(archive, expected):
    names = set()
    for item in archive.infolist():
        name = item.filename
        path = PurePosixPath(name)
        if (path.is_absolute() or path.as_posix() != name or "\\" in name or
                any(part in {".", ".."} or ":" in part for part in path.parts) or
                name.casefold() in names or item.is_dir() or item.flag_bits & 1 or
                stat.S_ISLNK(item.external_attr >> 16) or item.file_size > 32 * 1024**2):
            raise ValueError(f"Unsafe member: {name}")
        names.add(name.casefold())
    if sum(item.file_size for item in archive.infolist()) > 100 * 1024**2:
        raise ValueError("Unexpected uncompressed bundle size")
    if expected is not None and names != {name.casefold() for name in expected}:
        raise ValueError("Archive and manifest membership differ")


def parsed_manifest(archive):
    names = set(archive.namelist())
    manifest = json.loads(archive.read(MANIFEST))
    if manifest["profile"] != "m2h" or manifest["compatible_commit"] != PARENT:
        raise ValueError("Unexpected bundle provenance")
    items = {row["path"]: row for row in manifest["files"]}
    if len(items) != len(manifest["files"]):
        raise ValueError("Duplicate manifest path")
    if names != set(items) | {MANIFEST, "SHA256SUMS.txt"}:
        raise ValueError("Unlisted bundle members")
    checksums = dict(line.split(None, 1)[::-1] for line in archive.read("SHA256SUMS.txt").decode().splitlines())
    if checksums != {name: row["sha256"] for name, row in items.items()}:
        raise ValueError("Bundled SHA-256 sidecar differs from manifest")
    return manifest, items


def restore(bundle):
    frozen_bytes = subprocess.check_output(["git", "show", f"{PARENT}:{FREEZE}"], cwd=ROOT)
    frozen = json.loads(frozen_bytes)
    if sha(frozen_bytes) != EXPECTED_FREEZE or (ROOT / FREEZE).read_bytes().replace(b"\r\n", b"\n") != frozen_bytes:
        raise ValueError("Working freeze differs from published M2-H bytes")
    model_paths = {row["path"] for row in frozen["models"].values()}
    with tempfile.TemporaryDirectory(prefix="traffic-m3-", dir=ROOT.parent) as staging, ZipFile(bundle) as archive:
        validate_members(archive, None)
        manifest, items = parsed_manifest(archive)
        if manifest["models"] != frozen["models"]:
            raise ValueError("Bundle model registry differs from freeze")
        allowed_samples = {f"samples/m2h_api_smoke/{family}_dev_{i}.{ext}"
                           for family, ext in (("coco", "jpg"), ("gtsdb", "png"), ("bosch", "png"))
                           for i in range(2)}
        if set(items) != model_paths | allowed_samples | SUPPORT | {FREEZE, SUMMARY}:
            raise ValueError("Bundle contains unexpected paths")
        if (bad := archive.testzip()) is not None:
            raise ValueError(f"CRC mismatch: {bad}")
        receipt, installations = [], []
        for name, row in items.items():
            data = archive.read(name)
            checksum = sha(data)
            if (len(data), checksum) != (row["bytes"], row["sha256"]):
                raise ValueError(f"Invalid digest or size: {name}")
            if name in model_paths:
                expected = next(model["sha256"] for model in frozen["models"].values() if model["path"] == name)
                if checksum != expected:
                    raise ValueError(f"Checkpoint differs from freeze: {name}")
            destination = ROOT / (f"runs/m3/{name}" if name in allowed_samples else name)
            if name in SUPPORT:
                status = "verified_in_zip"
            elif not destination.resolve().is_relative_to(ROOT):
                raise ValueError(f"Destination escapes project: {name}")
            elif destination.exists():
                current = destination.read_bytes()
                if name in {FREEZE, SUMMARY} and current.replace(b"\r\n", b"\n") == data:
                    status = "tracked_matches_git_lf"
                elif sha(current) != checksum:
                    raise FileExistsError(f"Conflicting local file: {name}")
                else:
                    status = "existing_identical"
            elif name in {FREEZE, SUMMARY}:
                raise FileNotFoundError(f"Missing tracked receipt: {name}")
            else:
                path = Path(staging) / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(data)
                installations.append((path, destination))
                status = "restored"
            receipt.append({"member": name, "path": destination.relative_to(ROOT).as_posix() if name not in SUPPORT else None,
                            "bytes": len(data), "sha256": checksum, "status": status})
        for path, destination in installations:
            destination.parent.mkdir(parents=True, exist_ok=True)
            with path.open("rb") as source, destination.open("xb") as target:
                shutil.copyfileobj(source, target)
    report = {"status": "PASS", "archive": bundle.name, "archive_sha256": sha(bundle.read_bytes()),
              "archive_bytes": bundle.stat().st_size, "crc": "PASS", "parent": PARENT,
              "freeze_sha256": EXPECTED_FREEZE, "models": len(model_paths), "files": receipt}
    out = ROOT / "results/m3/model_restore.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"Verified {len(receipt)} hashed payload members and {len(model_paths)} models")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    restore(parser.parse_args().bundle)
