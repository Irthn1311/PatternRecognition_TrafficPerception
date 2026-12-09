"""Package and verify local browser evidence without publishing sample images."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
BASELINE = "f3b9e04d7efdc41c21b43f7e15de5e023d6d09e0"


def package(destination, revision, baseline_only=False):
    records, payload = [], {}
    phases = {"before": BASELINE} if baseline_only else {"before": BASELINE, "after": revision}
    for phase, commit in phases.items():
        sources = sorted((ROOT / "runs/m3r/screenshots" / phase).glob("*.png"))
        if not sources:
            raise FileNotFoundError(phase)
        for path in sources:
            content = path.read_bytes()
            with Image.open(path) as image:
                width, height = image.size
                image.verify()
            dpr = 2 if "dpr2" in path.name else 1
            viewport = [width // dpr, 1080 if dpr == 2 else 768]
            name = f"{phase}/{path.name}"
            records.append({"path": name, "sha256": sha256(content).hexdigest(), "bytes": len(content),
                            "viewport_wh": viewport, "dpr": dpr, "png_wh": [width, height],
                            "scenario": path.stem, "profile": "m2h", "commit": commit})
            payload[name] = content
    audit = (ROOT / "results/m3r/visual_audit.md").read_bytes()
    payload["VISUAL_AUDIT.md"] = audit
    records.append({"path": "VISUAL_AUDIT.md", "sha256": sha256(audit).hexdigest(), "bytes": len(audit)})
    manifest = json.dumps({"browser": "Microsoft Edge", "platform": "Windows", "members": records},
                          ensure_ascii=False, indent=2).encode("utf-8")
    with ZipFile(destination, "x", ZIP_DEFLATED) as archive:
        for name, content in payload.items():
            archive.writestr(name, content)
        archive.writestr("SHA256_MANIFEST.json", manifest)
    with ZipFile(destination) as archive:
        if archive.testzip() is not None or set(archive.namelist()) != {*payload, "SHA256_MANIFEST.json"}:
            raise ValueError("ZIP CRC or member inventory failed")
        for row in json.loads(archive.read("SHA256_MANIFEST.json"))["members"]:
            content = archive.read(row["path"])
            if len(content) != row["bytes"] or sha256(content).hexdigest() != row["sha256"]:
                raise ValueError("Artifact mismatch", row["path"])
    return {"status": "PASS", "bytes": destination.stat().st_size, "sha256": sha256(destination.read_bytes()).hexdigest(),
            "archive": destination.name, "pngs": len(payload) - 1, "member_count": len(payload) + 1,
            "crc": "PASS", "member_sha256": "PASS", "manifest_sha256": sha256(manifest).hexdigest()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("revision")
    parser.add_argument("--baseline-only", action="store_true")
    options = parser.parse_args()
    suffix = "_Baseline" if options.baseline_only else "_Review"
    output = ROOT.parent / f"TrafficPerception_M3R_Visual{suffix}.zip"
    print(json.dumps(package(output, options.revision, options.baseline_only), indent=2))
