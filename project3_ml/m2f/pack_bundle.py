"""CPU-only Model Bundle Packager for Windows RTX 3050 Ti 4 GB inference (m2h / m2f)."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import zipfile

from project3_ml.gtsrb import sha256


def build_bundle(profile: str) -> dict:
    assert profile in ("m2h", "m2f")
    res_dir = Path(f"results/{profile}")
    freeze = json.loads((res_dir / "freeze.json").read_text(encoding="utf-8"))
    summary_p = res_dir / "summary.json"
    summary = json.loads(summary_p.read_text(encoding="utf-8")) if summary_p.exists() else {}

    out_name = f"TrafficPerception_{profile.upper()}_Model_Bundle.zip"
    out_zip = Path("_handoff") / out_name
    out_zip.parent.mkdir(parents=True, exist_ok=True)

    # 6 valid DEV sample images (2 COCO dev, 2 GTSDB dev, 2 Bosch dev; never test)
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
        expected = meta["sha256"]
        if actual != expected:
            raise ValueError(f"Hash mismatch for {key}: {actual} != {expected}")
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
    compat_commit = (
        "fdd44559fad6aad14dafdb5ef43f11e1fecfedef"
        if profile == "m2h"
        else summary.get("final_commit", freeze.get("pre_freeze_git_head", "HEAD"))
    )
    freeze_commit = (
        "74099a89f663e21699dda6e7548d4e141a080e6b"
        if profile == "m2h"
        else summary.get("freeze_commit", freeze.get("pre_freeze_git_head", "HEAD"))
    )

    guide_name = f"WINDOWS_{profile.upper()}_INFERENCE_GUIDE.md"
    manifest_name = f"{profile.upper()}_BUNDLE_MANIFEST.json"
    req_name = f"requirements-windows-{profile}-inference.txt"

    win_guide = f"""# TrafficPerception — Hướng dẫn khôi phục & chạy API profile `{profile}` trên Windows (RTX 3050 Ti 4 GB)

## 1. Thông tin phiên bản tương thích
- **Profile API**: `{profile}`
- **Nhánh Git tương thích**: `{branch}`
- **Commit tương thích**: `{compat_commit}`
- **Commit Freeze**: `{freeze_commit}`
- **Nguồn gốc trọng số**: 100% mô hình tự huấn luyện từ random initialization (`external_pretrained: false`), không có pretrained fallback.
- **VRAM inference CUDA**: ~870–950 MiB reserved (hoàn toàn vừa vặn trên laptop RTX 3050 Ti 4 GB VRAM).

## 2. Khôi phục vào gốc repository
Giải nén trực tiếp `{out_name}` vào thư mục gốc repository trên Windows (giữ nguyên đường dẫn tương đối `checkpoints/...`, `results/{profile}/...`, `samples/{profile}_api_smoke/...`):

```powershell
git fetch origin {branch}
git checkout {branch}
Expand-Archive -Path {out_name} -DestinationPath . -Force
```

Kiểm tra SHA-256 toàn bộ file trong gói sau khi giải nén:

```powershell
python -c "import hashlib, json; m=json.load(open('{manifest_name}')); bad=[f['path'] for f in m['files'] if hashlib.sha256(open(f['path'],'rb').read()).hexdigest()!=f['sha256']]; print('ALL OK' if not bad else bad)"
```

## 3. Khởi chạy REST API với profile `{profile}`

```powershell
$env:TRAFFIC_PERCEPTION_PROFILE = "{profile}"
$env:TRAFFIC_M2_DEVICE = "cuda"   # hoặc "cpu"
.venv-ml\\Scripts\\python.exe -m uvicorn project1_api.app:app --host 127.0.0.1 --port 8000
```

## 4. Kiểm thử nhanh API bằng ảnh mẫu đi kèm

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

    for name, text in ((req_name, win_reqs), (guide_name, win_guide)):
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
        zf.writestr(manifest_name, manifest_bytes)
        zf.writestr("SHA256SUMS.txt", sha_bytes)

    # Read back every member and verify CRC-32 + byte length + SHA-256
    expected_map = {f["path"]: (f["bytes"], f["sha256"]) for f in manifest_files}
    with zipfile.ZipFile(out_zip, "r") as zf:
        bad_crc = zf.testzip()
        if bad_crc is not None:
            raise RuntimeError(f"ZIP CRC failure on {bad_crc}")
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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--profile", choices=["m2h", "m2f"], required=True)
    args = parser.parse_args()
    build_bundle(args.profile)


if __name__ == "__main__":
    main()
