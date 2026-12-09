"""Verify both approved bundle inventories before installing any file."""
import argparse
import json
from pathlib import Path, PurePosixPath
import re
import shutil
import subprocess
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from project1_api.final_model import FREEZE, FREEZE_COMMIT, FREEZE_SHA256, MODEL_SOURCE, ROOT, read_approved_freeze
from project1_api.restore_m2h import sha, validate_members

BUNDLES = (
    ("TrafficPerception_M2F_Model_Bundle.zip", 63108342,
     "52b8a9de3a124d38210a956a23994e0eba8d195d3f9e2aaea4c95c760cdbb374", "M2F_BUNDLE_MANIFEST.json", 16),
    ("TrafficPerception_M2F_Training_Receipts_Bundle.zip", 156344,
     "ee362ad5eaaa9943e17182ee695377e85c0d8ed243047fa84ef7427713cded38", "RECEIPTS_BUNDLE_MANIFEST.json", 33),
)
SUPPORT = {"restore_bundle.py", "WINDOWS_M2F_INFERENCE_GUIDE.md", "requirements-windows-m2f-inference.txt"}
SAMPLES = {f"samples/m2f_api_smoke/{family}_dev_{i}.{ext}"
           for family, ext in (("coco", "jpg"), ("gtsdb", "png"), ("bosch", "png")) for i in range(2)}
RUN_RECEIPTS = {"runs/m2f/m2f_final_model.executed.ipynb",
                "runs/m2f/f2_general/curves.csv", "runs/m2f/f2_general/receipt.json",
                "runs/m2f/f3_light/tpnet_light_f3/curves.csv", "runs/m2f/f3_light/tpnet_light_f3/receipt.json"}


def blob(revision, name):
    return subprocess.check_output(["git", "show", f"{revision}:{name}"], cwd=ROOT)


def locked_sources():
    freeze = read_approved_freeze()
    files = freeze["frozen_code_sha256"] | {FREEZE: FREEZE_SHA256}
    for name, expected in files.items():
        reference = blob(FREEZE_COMMIT, name)
        if (sha(reference) != expected or blob(MODEL_SOURCE, name) != reference or
                (ROOT / name).read_bytes() != reference):
            raise ValueError(f"Frozen bytes differ: {name}")
    summary = json.loads(blob(MODEL_SOURCE, "results/m2f/summary.json"))
    return freeze, files, summary


def validate_archive(path, spec, freeze):
    name, size, expected, manifest_file, count = spec
    if path.stat().st_size != size or sha(path.read_bytes()) != expected:
        raise ValueError(f"Unexpected archive SHA-256 or byte length: {name}")
    with ZipFile(path) as archive:
        validate_members(archive, None)
        if archive.testzip() is not None:
            raise ValueError(f"CRC failure: {name}")
        manifest = json.loads(archive.read(manifest_file))
        if (manifest["bundle_name"] != name or manifest.get("compatible_commit", manifest.get("commit")) != MODEL_SOURCE or
                manifest["freeze_commit"] != FREEZE_COMMIT):
            raise ValueError(f"Wrong archive lineage: {name}")
        if "M2F_BUNDLE" in manifest_file and any(manifest[key] != freeze[key]
                                                 for key in ("profile", "models", "model_versions", "thresholds")):
            raise ValueError("Bundle registry differs from approved freeze")
        files = {row["path"]: row for row in manifest["files"]}
        checksums = [line.split(None, 1)[::-1] for line in archive.read("SHA256SUMS.txt").decode().splitlines()]
        if (len(files) != len(manifest["files"]) or len(files) != count or
                len(checksums) != count or len(dict(checksums)) != count or
                dict(checksums) != {key: row["sha256"] for key, row in files.items()}):
            raise ValueError(f"Inconsistent manifest: {name}")
        validate_members(archive, set(files) | {manifest_file, "SHA256SUMS.txt"})
        payload = {}
        for member, row in files.items():
            for part in PurePosixPath(member).parts:
                if (part.endswith((".", " ")) or re.search(r'[<>:"|?*\x00-\x1f]', part) or
                        re.fullmatch(r"(CON|PRN|AUX|NUL|COM[1-9¹²³]|LPT[1-9¹²³])(\..*)?", part, re.I)):
                    raise ValueError(f"Ambiguous Windows name: {member}")
            data = archive.read(member)
            if (len(data), sha(data)) != (row["bytes"], row["sha256"]):
                raise ValueError(f"Invalid payload: {member}")
            payload[member] = data
    return payload, {"archive": name, "bytes": size, "sha256": expected, "crc": "PASS",
                     "manifest_sha256": sha_manifest(path, manifest_file), "payloads": count}


def sha_manifest(path, manifest):
    with ZipFile(path) as archive:
        return sha(archive.read(manifest))


def restore(directory, receipt_path=None):
    path = ROOT / "results/m3i/bundle_restore.json" if receipt_path is None else ROOT / receipt_path
    if not path.resolve().is_relative_to(ROOT):
        raise ValueError("Restore receipt must be inside the repository")
    if receipt_path is not None and path.exists():
        raise FileExistsError(f"Restore receipt already exists: {receipt_path}")
    freeze, sources, _ = locked_sources()
    models = {row["path"]: row["sha256"] for row in freeze["models"].values()}
    payloads, bundles = zip(*(validate_archive(directory / spec[0], spec, freeze) for spec in BUNDLES))
    if set(payloads[0]) != set(models) | SAMPLES | SUPPORT | {FREEZE, "results/m2f/summary.json"}:
        raise ValueError("Unexpected model bundle inventory")
    if set(payloads[1]) - RUN_RECEIPTS - {"docs/handoffs/M2_F_HANDOFF.md"} - {
            name for name in payloads[1] if re.fullmatch(r"results/m2[fh]/[a-zA-Z0-9_.-]+\.(json|csv)", name)}:
        raise ValueError("Unexpected training bundle inventory")

    installs, receipt = {}, []
    for payload, archive in zip(payloads, bundles):
        for name, data in payload.items():
            checksum = sha(data)
            relative = "runs/m3i/" + name if name in SAMPLES else name
            target = ROOT / relative
            status = "verified_in_zip"
            if name in SUPPORT:
                relative = None
            elif not target.resolve().is_relative_to(ROOT) or target.is_symlink():
                raise ValueError(f"Destination escapes project: {name}")
            elif name in models or name in SAMPLES or name in RUN_RECEIPTS:
                if name in models and models[name] != checksum:
                    raise ValueError(f"Checkpoint SHA differs from freeze: {name}")
                if target.exists():
                    if sha(target.read_bytes()) != checksum:
                        raise FileExistsError(f"Existing file differs: {relative}")
                    status = "existing_identical"
                else:
                    if target in installs:
                        raise ValueError(f"Repeated destination: {relative}")
                    installs[target] = data
                    status = "restored"
            else:
                current = target.read_bytes()
                if blob(MODEL_SOURCE, name) != data or (current != data and current.replace(b"\r\n", b"\n") != data):
                    raise ValueError(f"Receipt differs from approved Git: {name}")
                status = "tracked_matches_git"
            receipt.append({"archive": archive["archive"], "member": name, "path": relative, "bytes": len(data),
                            "sha256": checksum, "status": status})
    with TemporaryDirectory(prefix="traffic-m3i-", dir=ROOT.parent) as tmp:
        paths = []
        for index, (target, data) in enumerate(installs.items()):
            source = Path(tmp) / str(index)
            source.write_bytes(data)
            paths.append((source, target))
        for source, target in paths:
            target.parent.mkdir(parents=True, exist_ok=True)
            if not target.resolve().is_relative_to(ROOT):
                raise ValueError(f"Destination changed: {target.name}")
            with source.open("rb") as saved, target.open("xb") as new:
                shutil.copyfileobj(saved, new)
    report = {"status": "PASS", "bundles": bundles, "model_source": MODEL_SOURCE, "freeze_commit": FREEZE_COMMIT,
              "models": models, "verified_frozen_sources": sources, "files": receipt}
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w" if receipt_path is None else "x", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(report, indent=2) + "\n")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--receipt", type=Path, help="Write a new receipt inside the repository")
    args = parser.parse_args()
    report = restore(args.directory, args.receipt)
    print(f"Verified {len(report['files'])} payloads and {len(report['models'])} checkpoints.")
