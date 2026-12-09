"""Export the tested source and allowlisted evidence from the maintainer checkout."""

import argparse
import io
import json
import shutil
import subprocess
from pathlib import Path
from zipfile import ZipFile

from PIL import Image

from project1_api.restore_m2f import BUNDLES, RUN_RECEIPTS, locked_sources, validate_archive
from project3_ml.team_handoff import sha
from tools.team_archive import entry_name

ROOT = Path(__file__).resolve().parents[1]
M4_SHA = "fd454baef2aa4b268586b657722ec9dfa24e62d947afd0fc9a80a0132ce179a9"


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        stream.write(data)


def read(path):
    return json.loads(path.read_bytes())


def curate_samples(stage):
    files = {}
    destination = stage / "project/team_samples"
    evidence = ROOT / "runs/m4/soak"
    candidates = sorted(evidence.glob("S03-live-*.json"))[:18]
    match = next((path, row, obj) for path in candidates for row in [read(path)]
                 for obj in row["response"]["detections"]
                 if obj["coarse_class"] == "traffic_sign" and obj["classifier_label"] == "Stop")
    path, response, sign = match
    mixed = path.with_suffix(".jpg").read_bytes()
    assert sha(mixed) == response["frame"]["sha256"]
    green_path = ROOT / "runs/m4/vision-paired-actor/paired-green.png"
    green = green_path.read_bytes()
    assert sha(green) == read(ROOT / "results/m4/vision_only_paired_actor.json")["images"]["green"]
    recorded = ROOT / "runs/m3/demo/simulator.mp4"

    def add(name, data, source, details):
        save(destination / name, data)
        files[name] = {"sha256": sha(data), "bytes": len(data), "source": source, **details}

    def crop(data, box):
        with Image.open(io.BytesIO(data)) as pic, io.BytesIO() as output:
            pic.crop(box).save(output, format="PNG")
            return output.getvalue()

    origin = path.with_suffix(".jpg").relative_to(ROOT).as_posix()
    add("mixed.jpg", mixed, origin, {"scope": "MetaDrive development RGB", "packet": response["frame"]["packet_id"]})
    box = sign["bbox_xyxy_px"]
    add("stop-roi.png", crop(mixed, box), origin, {"scope": "MetaDrive development ROI", "box": box,
                                                 "original_image_sha256": sha(mixed)})
    with Image.open(io.BytesIO(green)).convert("RGB") as im:
        points = [(x, y) for x in range(300, 420) for y in range(70, 155)
                  if (lambda rgb: rgb[1] > 100 and rgb[1] >= rgb[0] * 1.6 and rgb[1] >= rgb[2] * 1.6)(im.getpixel((x, y)))]
    x, y = zip(*points)
    box = [max(0, min(x) - 10), max(0, min(y) - 35), min(640, max(x) + 11), min(360, max(y) + 5)]
    add("light-roi.png", crop(green, box), green_path.relative_to(ROOT).as_posix(),
        {"scope": "MetaDrive development green fixture ROI", "box": box, "original_image_sha256": sha(green)})
    add("recorded-rgb.mp4", recorded.read_bytes(), recorded.relative_to(ROOT).as_posix(),
        {"scope": "historical MetaDrive development camera RGB recording"})
    save(destination / "provenance.json", (json.dumps({"files": files}, indent=2) + "\n").encode())


def stage(output, revision, acceptance=None, docs_revision=None):
    output.mkdir(parents=True, exist_ok=False)
    tracked = subprocess.check_output(["git", "archive", "--format=zip", "--prefix=project/", revision], cwd=ROOT)
    with ZipFile(io.BytesIO(tracked)) as archive:
        for item in archive.infolist():
            if item.is_dir():
                continue
            entry_name(item.filename)
            save(output / item.filename, archive.read(item))
    def copy(source, dest):
        save(output / dest, source.read_bytes())

    if docs_revision:
        for prefix in ("docs/handoffs/M4_FINAL_TEAM_HANDOFF.md", "results/m4handoff"):
            tracked = subprocess.check_output(["git", "archive", "--format=zip", docs_revision, prefix], cwd=ROOT)
            with ZipFile(io.BytesIO(tracked)) as archive:
                for item in archive.infolist():
                    if not item.is_dir():
                        entry_name(item.filename)
                        if item.filename in {f"results/m4handoff/{name}" for name in
                                             ("summary.json", "release_archive.json", "SHA256SUMS.txt")}:
                            continue  # These Git receipts refer to the outer ZIP.
                        save(output / "project" / item.filename, archive.read(item))
    guide = output / "project/docs/TEAM_START_HERE.md"
    starter = guide.read_text("utf-8").replace("@TESTED_COMMIT@", revision)
    guide.write_bytes(starter.encode())
    save(output / "00_START_HERE.md", starter.replace("(handoffs/M4_FINAL_TEAM_HANDOFF.md)",
                                                          "(project/docs/handoffs/M4_FINAL_TEAM_HANDOFF.md)").encode())
    copy(output / "project/docs/TEAM_REPORT_SOURCE.md", "TEAM_REPORT_SOURCE.md")

    freeze, _, _ = locked_sources()
    models, model_receipt = validate_archive(ROOT.parent / BUNDLES[0][0], BUNDLES[0], freeze)
    training, training_receipt = validate_archive(ROOT.parent / BUNDLES[1][0], BUNDLES[1], freeze)
    for model in freeze["models"].values():
        data = models[model["path"]]
        assert sha(data) == model["sha256"] == sha((ROOT / model["path"]).read_bytes())
        save(output / "project" / model["path"], data)
    for name in sorted(RUN_RECEIPTS):
        if name.endswith(".ipynb"):
            notebook = json.loads(training[name])
            if any(output.get("data", {}).get("image/png") for cell in notebook["cells"] for output in cell.get("outputs", [])):
                continue
        save(output / "project" / name, training[name])
    for name in ("M2F_BUNDLE_MANIFEST.json", "RECEIPTS_BUNDLE_MANIFEST.json"):
        spec = BUNDLES[0] if name.startswith("M2F") else BUNDLES[1]
        with ZipFile(ROOT.parent / spec[0]) as bundle:
            save(output / "evidence/upstream_manifests" / name, bundle.read(name))
    save(output / "evidence/upstream_manifests/bundle_audit.json",
         (json.dumps([model_receipt, training_receipt], indent=2) + "\n").encode())
    curate_samples(output)

    visual = ROOT.parent / "TrafficPerception_M4_Visual_Review.zip"
    assert sha(visual.read_bytes()) == M4_SHA
    with ZipFile(visual) as archive:
        assert archive.testzip() is None
        manifest = json.loads(archive.read("M4_VISUAL_MANIFEST.json"))
        assert set(archive.namelist()) == manifest["files"].keys() | {"M4_VISUAL_MANIFEST.json"}
        for name, row in manifest["files"].items():
            data = archive.read(name)
            assert sha(data) == row["sha256"] and len(data) == row["bytes"]
        for name in archive.namelist():
            if name == "M4_VISUAL_MANIFEST.json" or "screenshots/M4-" in name or name.endswith("m4-analyzed-replay.mp4"):
                save(output / "evidence/m4_visual" / entry_name(name).name, archive.read(name))
    original_receipt = read(ROOT / "results/m3i/notebook.json")
    curves = original_receipt["figures"][0]
    file = ROOT / curves["path"]
    assert sha(file.read_bytes()) == curves["sha256"]
    copy(file, "evidence/m3i/training-curves.png")
    copy(visual, "evidence/originals/TrafficPerception_M4_Visual_Review.zip")
    for folder, names in {
        "evaluation": ("*.jpg", "ground_truth.json", "manifest.json", "predictions.jsonl"),
        "concurrency": ("first-frame.json", "match-4.jpg"),
    }.items():
        for pattern in names:
            for path in (ROOT / "runs/m4" / folder).glob(pattern):
                copy(path, "evidence/m4/" + folder + "/" + path.name)
    if acceptance:
        for relative in ("notebook/team_handoff_recognition.executed.ipynb", "notebook/receipt.json",
                         "notebook/figure-1.png", "notebook/figure-2.png",
                         "api-cuda.json", "api-cpu.json", "restart/restart.json", "timing.json", "fresh_browser.json",
                         "legacy-pytest.xml", "legacy-edge/browser_raw.json", "cpu-browser/browser_raw.json",
                         "live-browser/browser_raw.json"):
            path = acceptance / relative
            if path.is_file():
                copy(path, "evidence/recipient/" + relative)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("tested_commit")
    parser.add_argument("--acceptance", type=Path)
    parser.add_argument("--docs-revision")
    args = parser.parse_args()
    stage(args.output, args.tested_commit, args.acceptance, args.docs_revision)
