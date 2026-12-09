"""Execute the portable default notebook and record exact inputs and outputs."""

import argparse
import json
import os
import sys
from pathlib import Path
from time import perf_counter

import nbformat
from nbclient import NotebookClient

from project3_ml.team_handoff import ROOT, TRAIN_RECEIPTS, sha, training_example, verify


def main(product=False):
    if Path.cwd() != ROOT:
        raise SystemExit("Run from project root with the project's ML interpreter.")
    verified = verify()
    example = training_example()
    name = "final_product_recognition" if product else "team_handoff_recognition"
    source = Path("project3_ml/notebooks") / f"{name}.ipynb"
    destination = Path("runs/product_demo/notebook" if product else "runs/m4handoff/notebook")
    samples = ("demo_gallery/light-green-0.jpg", "demo_gallery/scene-s03-026.jpg") if product else (
        "team_samples/light-roi.png", "team_samples/mixed.jpg")
    destination.mkdir(parents=True, exist_ok=False)
    notebook = nbformat.read(source, as_version=4)
    os.environ.pop("TRAFFIC_FINAL_COURSE_TRAIN", None)
    os.environ["TRAFFIC_NOTEBOOK_DEVICE"] = "cpu"
    os.environ["MPLBACKEND"] = "module://matplotlib_inline.backend_inline"
    start = perf_counter()
    NotebookClient(notebook, kernel_name="python3", timeout=180,
                   resources={"metadata": {"path": str(ROOT)}}).execute()
    executed = destination / f"{name}.executed.ipynb"
    nbformat.write(notebook, executed)
    cells = [cell for cell in notebook.cells if cell.cell_type == "code"]
    streams = [line for cell in cells for output in cell.outputs if output.output_type == "stream"
               for line in output.text.splitlines()]
    inference_line, = [line for line in streams if line.startswith("COURSE_INFERENCE ")]
    assert "TRAINING_NOT_RUN" in streams and all(cell.execution_count is not None for cell in cells)
    figures = []
    import base64

    for cell in cells:
        for output in cell.outputs:
            png = output.get("data", {}).get("image/png")
            if png:
                path = destination / f"figure-{len(figures) + 1}.png"
                path.write_bytes(base64.b64decode(png))
                figures.append({"path": path.as_posix(), "sha256": sha(path.read_bytes())})
    receipt = {"status": "PASS", "device": "cpu", "training": "NOT_RUN", "code_cells": len(cells),
               "elapsed_s": perf_counter() - start, "python": sys.version.split()[0], "verification": verified,
               "source": source.as_posix(), "source_sha256": sha(source.read_bytes()),
               "executed": executed.as_posix(), "executed_sha256": sha(executed.read_bytes()),
               "inputs": {path: sha(Path(path).read_bytes()) for path in
                          (example["file"], *samples, *TRAIN_RECEIPTS)},
               "train_id": example["id"], "inference": json.loads(inference_line.split(" ", 1)[1]), "figures": figures}
    (destination / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--product", action="store_true")
    main(parser.parse_args().product)
