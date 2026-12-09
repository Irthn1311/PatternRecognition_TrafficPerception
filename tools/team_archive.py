"""Build and verify the one private team ZIP, using only a curated staging tree."""

import argparse
import hashlib
import json
import re
import stat
from pathlib import Path, PurePosixPath
from zipfile import ZIP_DEFLATED, ZipFile

METADATA = {"MANIFEST.json", "SHA256SUMS.txt"}
SECRETS = re.compile(rb"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----|github_pat_[A-Za-z0-9_]{25,}|gh[pousr]_[A-Za-z0-9]{25,}")


def entry_name(name):
    path = PurePosixPath(name)
    if (not path.parts or path.is_absolute() or path.as_posix() != name or "\\" in name
            or any(part in {".", "..", ".git", "node_modules", "__pycache__", ".env", "raw", "downloads"}
                   or part.startswith(".venv") or part.endswith((" ", "."))
                   or re.search(r'[<>:"|?*\x00-\x1f]', part)
                   or re.fullmatch(r"(CON|PRN|AUX|NUL|COM[1-9]|LPT[1-9])(\..*)?", part, re.I)
                   for part in path.parts)):
        raise ValueError(f"Unsafe package member: {name}")
    return path


def row(data, name):
    role = "evidence" if name.startswith("evidence/") else "source"
    if name.startswith("project/checkpoints/") and name.endswith(".pt"):
        role = "frozen_checkpoint"
    elif name.startswith("project/team_samples/"):
        role = "portable_sample"
    elif name.startswith("project/runs/"):
        role = "runtime_receipt"
    elif not name.startswith("project/") and role != "evidence":
        role = "recipient_guide"
    return {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest(), "role": role}


def sums(files):
    return "".join(f"{item['sha256']}  {name}\n" for name, item in sorted(files.items())).encode()


def scan_tree(root):
    seen, files = set(), {}
    for path in sorted(root.rglob("*")):
        if path.is_symlink() or (hasattr(path, "is_junction") and path.is_junction()):
            raise ValueError(f"Symlink or junction in package: {path}")
        name = path.relative_to(root).as_posix()
        entry_name(name)
        folded = name.casefold()
        if folded in seen:
            raise ValueError(f"Case collision: {name}")
        seen.add(folded)
        if path.is_file():
            if path.suffix in (".whl", ".dll", ".exe", ".pem", ".key"):
                raise ValueError(f"Unexpected executable or key: {name}")
            contents = path.read_bytes()
            if path.suffix in {".md", ".log", ".json", ".csv", ".jsonl", ".txt", ".py", ".ps1", ".ts", ".tsx", ".ipynb"} and SECRETS.search(contents):
                raise ValueError(f"Secret pattern in package: {name}")
            files[name] = row(contents, name)
    return files


def build(root, target, revision):
    files = scan_tree(root)
    if files.keys() & METADATA or not {"00_START_HERE.md", "TEAM_REPORT_SOURCE.md", "project/README.md"} <= files.keys():
        raise ValueError("Missing guides or staging includes generated metadata")
    if not re.fullmatch("[a-f0-9]{40}", revision):
        raise ValueError("Provide a full tested Git revision")
    manifest = {"version": 1, "tested_commit": revision, "rule": "Exclude MANIFEST.json and SHA256SUMS.txt from payload index",
                "payload_files": len(files), "payload_bytes": sum(r["bytes"] for r in files.values()), "files": files}
    with ZipFile(target, "x", compression=ZIP_DEFLATED, compresslevel=5) as archive:
        for name in files:
            archive.write(root / name, name)
        archive.writestr("MANIFEST.json", json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
        archive.writestr("SHA256SUMS.txt", sums(files))
    return verify(target)


def verify(archive_path, output=None):
    with ZipFile(archive_path) as archive:
        names = set()
        for member in archive.infolist():
            entry_name(member.filename)
            if member.is_dir() or stat.S_ISLNK(member.external_attr >> 16) or member.filename.casefold() in names:
                raise ValueError(f"Invalid or repeated ZIP member: {member.filename}")
            names.add(member.filename.casefold())
        manifest = json.loads(archive.read("MANIFEST.json"))
        files = manifest["files"]
        if (set(archive.namelist()) != set(files) | METADATA or len(files) != manifest["payload_files"] or
                sum(item["bytes"] for item in files.values()) != manifest["payload_bytes"] or
                archive.read("SHA256SUMS.txt") != sums(files) or archive.testzip() is not None):
            raise ValueError("Archive inventory, checksum index or ZIP CRC differs")
        for name, expected in files.items():
            if row(archive.read(name), name) != expected:
                raise ValueError(f"Payload differs: {name}")
        if output is not None:
            output.mkdir(parents=True, exist_ok=False)
            archive.extractall(output)
            extracted = scan_tree(output)
            if set(extracted) != set(files) | METADATA or any(extracted[name] != item for name, item in files.items()):
                raise ValueError("Extracted payload differs from manifest")
    return {"status": "PASS", "bytes": archive_path.stat().st_size,
            "sha256": hashlib.sha256(archive_path.read_bytes()).hexdigest(),
            "payload_files": len(files), "payload_bytes": manifest["payload_bytes"],
            "tested_commit": manifest["tested_commit"], "crc": "PASS", "extracted_verified": output is not None}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    b = sub.add_parser("build")
    b.add_argument("stage", type=Path)
    b.add_argument("zip", type=Path)
    b.add_argument("tested_commit")
    v = sub.add_parser("verify")
    v.add_argument("zip", type=Path)
    v.add_argument("--extract", type=Path)
    args = parser.parse_args()
    result = build(args.stage, args.zip, args.tested_commit) if args.command == "build" else verify(args.zip, args.extract)
    print(json.dumps(result, indent=2))
