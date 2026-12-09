"""CPU-only Model & Training Receipts Bundle Packager for Windows (safe no-overwrite restore)."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import zipfile

from project3_ml.gtsrb import sha256

SAFE_RESTORE_SCRIPT = '''"""Safe bundle restorer: verifies ZIP SHA-256 and refuses to overwrite any existing file with a different hash."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import zipfile


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("bundle_zip", type=Path)
    parser.add_argument("--restore-to", type=Path, default=Path("."))
    args = parser.parse_args()

    with zipfile.ZipFile(args.bundle_zip, "r") as zf:
        if zf.testzip() is not None:
            sys.exit("ERROR: ZIP CRC check failed")
        manifest_name = next(n for n in zf.namelist() if n.endswith("_MANIFEST.json"))
        manifest = json.loads(zf.read(manifest_name).decode("utf-8"))

        # Pass 1: conflict check BEFORE writing any file
        conflicts = []
        for entry in manifest["files"]:
            rel = entry["path"]
            if rel in {manifest_name, "SHA256SUMS.txt", "restore_bundle.py"}:
                continue
            dst = args.restore_to / rel
            if dst.exists():
                existing_sha = hashlib.sha256(dst.read_bytes()).hexdigest()
                if existing_sha != entry["sha256"]:
                    conflicts.append((rel, existing_sha, entry["sha256"]))
        if conflicts:
            for rel, got, exp in conflicts:
                print(f"CONFLICT (refusing overwrite): {rel} existing={got} bundle={exp}", file=sys.stderr)
            sys.exit(2)

        # Pass 2: verify member SHA-256 and extract safely
        written = 0
        identical = 0
        for entry in manifest["files"]:
            rel = entry["path"]
            data = zf.read(rel)
            if len(data) != entry["bytes"] or hashlib.sha256(data).hexdigest() != entry["sha256"]:
                sys.exit(f"ERROR: Bundle payload hash mismatch on {rel}")
            dst = args.restore_to / rel
            if dst.exists():
                identical += 1
                continue
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes(data)
            written += 1

    print(json.dumps({"status": "PASS", "written": written, "existing_identical": identical}, indent=2))


if __name__ == "__main__":
    main()
'''


def _git_head() -> str:
    return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()


def build_model_bundle(profile: str) -> dict:
    assert profile in ("m2h", "m2f")
    res_dir = Path(f"results/{profile}")
    freeze = json.loads((res_dir / "freeze.json").read_text(encoding="utf-8"))
    summary_p = res_dir / "summary.json"
    summary = json.loads(summary_p.read_text(encoding="utf-8")) if summary_p.exists() else {}

    out_name = f"TrafficPerception_{profile.upper()}_Model_Bundle.zip"
    out_zip = Path("_handoff") / out_name
    out_zip.parent.mkdir(parents=True, exist_ok=True)

    sample_specs = []
    for src_name, mf in (
        ("coco_dev", "datasets/processed/m2h/coco_dev_1k.json"),
        ("gtsdb_dev", "datasets/processed/m2h/gtsdb_dev.json"),
        ("bosch_dev", "datasets/processed/m2h/bosch_dev.json"),
    ):
        rows = [r for r in json.loads(Path(mf).read_text(encoding="utf-8")) if r.get("boxes")][:2]
        for idx, r in enumerate(rows):
            p = Path(r["file"])
            sample_specs.append((p, f"samples/{profile}_api_smoke/{src_name}_{idx}{p.suffix}"))

    payload_files: list[tuple[Path, str]] = []
    for key, meta in freeze["models"].items():
        p = Path(meta["path"])
        actual = sha256(p)
        if actual != meta["sha256"]:
            raise ValueError(f"Hash mismatch for {key}: {actual} != {meta['sha256']}")
        payload_files.append((p, meta["path"]))

    payload_files.append((res_dir / "freeze.json", f"results/{profile}/freeze.json"))
    if summary_p.exists():
        payload_files.append((summary_p, f"results/{profile}/summary.json"))
    payload_files.extend(sample_specs)

    win_reqs = (
        f"# Windows RTX 3050 Ti 4 GB inference dependencies for TrafficPerception profile={profile}\n"
        "# Install PyTorch CUDA wheel separately:\n"
        "#   pip install --index-url https://download.pytorch.org/whl/cu128 torch==2.9.1 torchvision==0.24.1\n"
        "fastapi==0.135.1\n"
        "uvicorn==0.42.0\n"
        "pydantic==2.14.4\n"
        "python-multipart==0.0.22\n"
        "pillow==12.2.0\n"
        "numpy==1.26.4\n"
        "scipy==1.15.3\n"
        "httpx==0.28.1\n"
        "pyyaml==6.0.3\n"
    )

    branch = "feat/m2-h-tpnet" if profile == "m2h" else "feat/m2-f-final-model"
    compat_commit = "fdd44559fad6aad14dafdb5ef43f11e1fecfedef" if profile == "m2h" else _git_head()
    freeze_commit = (
        "74099a89f663e21699dda6e7548d4e141a080e6b"
        if profile == "m2h"
        else summary.get("freeze_commit", "3c3c8a819400a2b34b91437be7f6dc9c26ca5562")
    )

    guide_name = f"WINDOWS_{profile.upper()}_INFERENCE_GUIDE.md"
    manifest_name = f"{profile.upper()}_BUNDLE_MANIFEST.json"
    req_name = f"requirements-windows-{profile}-inference.txt"

    win_guide = f"""# TrafficPerception — Hướng dẫn khôi phục an toàn & chạy API profile `{profile}` trên Windows (RTX 3050 Ti 4 GB)

## 1. Thông tin phiên bản tương thích
- **Profile API**: `{profile}` (đã bao gồm runtime `{profile}` trong repository)
- **Nhánh Git tương thích**: `{branch}`
- **Commit tương thích**: `{compat_commit}`
- **Commit Freeze bất biến**: `{freeze_commit}`
- **Nguồn gốc trọng số**: 100% mô hình tự huấn luyện từ random initialization (`external_pretrained: false`), không có pretrained fallback.
- **VRAM inference CUDA**: ~1,7 GiB device-wide (hoàn toàn vừa vặn trên RTX 3050 Ti 4 GB VRAM).

## 2. Khôi phục an toàn vào gốc repository (KHÔNG dùng `Expand-Archive -Force`)
Không giải nén ghi đè cưỡng bức. Rút `restore_bundle.py` từ ZIP và chạy để kiểm tra SHA-256 trước khi ghi — script sẽ **từ chối ghi đè** nếu bất kỳ file đích nào đã tồn tại với hash khác:

```powershell
git fetch origin {branch}
git checkout {compat_commit}

# Giải nén riêng restore_bundle.py và khôi phục an toàn vào gốc repo
python -c "import zipfile; zipfile.ZipFile('{out_name}').extract('restore_bundle.py', '.')"
python restore_bundle.py {out_name} --restore-to .
```

## 3. Khởi chạy REST API với profile `{profile}`

```powershell
$env:TRAFFIC_PERCEPTION_PROFILE = "{profile}"
$env:TRAFFIC_M2_DEVICE = "cuda"   # hoặc "cpu"
.venv-ml\\Scripts\\python.exe -m uvicorn project1_api.app:app --host 127.0.0.1 --port 8000
```

## 4. Kiểm thử nhanh API bằng ảnh mẫu DEV đi kèm

```powershell
curl.exe -fsS http://127.0.0.1:8000/health
curl.exe -fsS http://127.0.0.1:8000/models
curl.exe -fsS -X POST http://127.0.0.1:8000/analyze/image -F "file=@samples/{profile}_api_smoke/gtsdb_dev_0.png"
curl.exe -fsS -X POST http://127.0.0.1:8000/analyze/image -F "file=@samples/{profile}_api_smoke/bosch_dev_0.png"
curl.exe -fsS -X POST http://127.0.0.1:8000/analyze/image -F "file=@samples/{profile}_api_smoke/coco_dev_0.jpg"
```
"""

    manifest_files = []
    sha_lines = []
    for src_p, arc_name in payload_files:
        h = sha256(src_p)
        sz = src_p.stat().st_size
        manifest_files.append({"path": arc_name, "bytes": sz, "sha256": h})
        sha_lines.append(f"{h}  {arc_name}")

    for name, text in ((req_name, win_reqs), (guide_name, win_guide), ("restore_bundle.py", SAFE_RESTORE_SCRIPT)):
        b = text.encode("utf-8")
        h = hashlib.sha256(b).hexdigest()
        manifest_files.append({"path": name, "bytes": len(b), "sha256": h})
        sha_lines.append(f"{h}  {name}")

    manifest = {
        "bundle_name": out_name,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "profile": profile,
        "compatible_branch": branch,
        "compatible_commit": compat_commit,
        "freeze_commit": freeze_commit,
        "target_runtime": "Windows RTX 3050 Ti 4 GB / CPU inference",
        "models": freeze["models"],
        "model_versions": freeze.get("model_versions"),
        "thresholds": freeze["thresholds"],
        "files": manifest_files,
    }
    manifest_bytes = json.dumps(manifest, indent=2).encode("utf-8")
    sha_bytes = ("\n".join(sha_lines) + "\n").encode("utf-8")

    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for src_p, arc_name in payload_files:
            zf.write(src_p, arcname=arc_name)
        zf.writestr(req_name, win_reqs.encode("utf-8"))
        zf.writestr(guide_name, win_guide.encode("utf-8"))
        zf.writestr("restore_bundle.py", SAFE_RESTORE_SCRIPT.encode("utf-8"))
        zf.writestr(manifest_name, manifest_bytes)
        zf.writestr("SHA256SUMS.txt", sha_bytes)

    expected_map = {f["path"]: (f["bytes"], f["sha256"]) for f in manifest_files}
    with zipfile.ZipFile(out_zip, "r") as zf:
        if zf.testzip() is not None:
            raise RuntimeError("ZIP CRC failure")
        verified = 0
        for name, (exp_sz, exp_sha) in expected_map.items():
            data = zf.read(name)
            if len(data) != exp_sz or hashlib.sha256(data).hexdigest() != exp_sha:
                raise RuntimeError(f"Integrity mismatch on {name}")
            verified += 1
        total_members = len(zf.namelist())

    result = {
        "status": "PASS",
        "profile": profile,
        "compatible_commit": compat_commit,
        "freeze_commit": freeze_commit,
        "absolute_path": str(out_zip.resolve()),
        "size_bytes": out_zip.stat().st_size,
        "size_mib": round(out_zip.stat().st_size / (1024 ** 2), 2),
        "zip_sha256": sha256(out_zip),
        "total_members": total_members,
        "verified_payload_files": verified,
        "crc_testzip": "PASS",
    }
    print(json.dumps(result, indent=2))
    return result


def build_receipts_bundle() -> dict:
    """Small ZIP with F2/F3 learning curves, training receipts, configs & executed notebook (NO datasets/optimizer/checkpoints)."""
    out_name = "TrafficPerception_M2F_Training_Receipts_Bundle.zip"
    out_zip = Path("_handoff") / out_name
    out_zip.parent.mkdir(parents=True, exist_ok=True)

    candidates = [
        Path("runs/m2f/f2_general/curves.csv"),
        Path("runs/m2f/f2_general/receipt.json"),
        Path("runs/m2f/f3_light/tpnet_light_f3/curves.csv"),
        Path("runs/m2f/f3_light/tpnet_light_f3/receipt.json"),
        Path("runs/m2f/m2f_final_model.executed.ipynb"),
        Path("docs/handoffs/M2_F_HANDOFF.md"),
    ]
    candidates.extend(sorted(p for p in Path("results/m2f").glob("*") if p.is_file()))
    candidates.extend(sorted(p for p in Path("results/m2h").glob("*.json") if p.is_file()))

    payload = []
    seen = set()
    for p in candidates:
        if p.exists() and p.as_posix() not in seen:
            seen.add(p.as_posix())
            payload.append((p, p.as_posix()))

    manifest_files = []
    sha_lines = []
    for p, rel in payload:
        h = sha256(p)
        sz = p.stat().st_size
        manifest_files.append({"path": rel, "bytes": sz, "sha256": h})
        sha_lines.append(f"{h}  {rel}")

    manifest = {
        "bundle_name": out_name,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "branch": "feat/m2-f-final-model",
        "commit": _git_head(),
        "freeze_commit": "3c3c8a819400a2b34b91437be7f6dc9c26ca5562",
        "contains_datasets_or_optimizer_states": False,
        "files": manifest_files,
    }
    manifest_bytes = json.dumps(manifest, indent=2).encode("utf-8")
    sha_bytes = ("\n".join(sha_lines) + "\n").encode("utf-8")

    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for p, rel in payload:
            zf.write(p, arcname=rel)
        zf.writestr("RECEIPTS_BUNDLE_MANIFEST.json", manifest_bytes)
        zf.writestr("SHA256SUMS.txt", sha_bytes)

    with zipfile.ZipFile(out_zip, "r") as zf:
        if zf.testzip() is not None:
            raise RuntimeError("ZIP CRC failure")
        for f in manifest_files:
            data = zf.read(f["path"])
            if len(data) != f["bytes"] or hashlib.sha256(data).hexdigest() != f["sha256"]:
                raise RuntimeError(f"Hash mismatch on {f['path']}")
        total_members = len(zf.namelist())

    result = {
        "status": "PASS",
        "profile": "receipts",
        "commit": manifest["commit"],
        "absolute_path": str(out_zip.resolve()),
        "size_bytes": out_zip.stat().st_size,
        "size_mib": round(out_zip.stat().st_size / (1024 ** 2), 2),
        "zip_sha256": sha256(out_zip),
        "total_members": total_members,
        "verified_payload_files": len(manifest_files),
        "crc_testzip": "PASS",
    }
    print(json.dumps(result, indent=2))
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--profile", choices=["m2h", "m2f", "receipts"], required=True)
    args = parser.parse_args()
    if args.profile == "receipts":
        build_receipts_bundle()
    else:
        build_model_bundle(args.profile)


if __name__ == "__main__":
    main()
