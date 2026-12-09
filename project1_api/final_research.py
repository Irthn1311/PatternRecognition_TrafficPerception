"""Read the approved M2-F evidence and project it into the studio's research view."""
import csv
import hashlib
import io
import json
from pathlib import Path
from statistics import mean

from project1_api.final_model import FREEZE_COMMIT, MODEL_SOURCE, ROOT

SUMMARY = "results/m2f/summary.json"
SUMMARY_SHA256 = "6c3e2897f66c638f5df7db23713fec18d4c72794eec2ef388b4cba57a9c7bb1e"


def anchored_bytes(path, expected):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected:
        data = data.replace(b"\r\n", b"\n")
        if hashlib.sha256(data).hexdigest() != expected:
            raise ValueError(f"Published M2-F receipt digest differs: {path.name}")
    return data


def approved_summary():
    return json.loads(anchored_bytes(ROOT / SUMMARY, SUMMARY_SHA256))


def curves(data):
    return [{name: (float(row[name]) if row[name] else None)
             for name in ("train_loss", "val_macro_ap50_b05", "epoch_sec", "samples_per_sec")} |
            {"epoch": int(row["epoch"]) + 1, "global_step": int(row["global_step"])}
            for row in csv.DictReader(io.StringIO(data.decode("utf-8")))]


def research_final():
    summary = approved_summary()
    provenance = {"summary.json": {"path": SUMMARY, "sha256": SUMMARY_SHA256}}
    records = {}
    for name, metadata in summary["published_receipts"].items():
        if Path(name).name != name:
            raise ValueError("Unexpected receipt path")
        relative = f"results/m2f/{name}"
        raw = anchored_bytes(ROOT / relative, metadata["sha256"])
        if len(raw) != metadata["bytes"]:
            raise ValueError(f"Unexpected receipt size: {name}")
        records[name] = curves(raw) if name.endswith(".csv") else json.loads(raw)
        provenance[name] = {"path": relative, "sha256": metadata["sha256"]}
    confirmation = records["confirmation.json"]
    grouped = confirmation["details"]["coco"]
    paired = confirmation["summary_comparison"]
    comparison = {}
    per_class = {}
    for profile, metrics_key in (("m2h", "m2h_baseline"), ("m2f", "m2f_final")):
        per_class[profile] = {}
        for name, row in grouped[profile]["operating"].items():
            precision, recall = row["precision"], row["recall"]
            ap = grouped[profile]["ap"][name]
            per_class[profile][name] = {"support": row["gt"], "precision": precision, "recall": recall,
                                        "ap50": ap["ap50"], "f1": 2 * precision * recall / (precision + recall)
                                        if precision + recall else 0.0}
        comparison[profile] = paired["coco_6class_fresh"][metrics_key] | {
            "macro_f1": mean(item["f1"] for item in per_class[profile].values())}
    sources = records["f1_dataset_audit.json"]
    general, light = records["f2_general_curves.csv"], records["f3_light_curves.csv"]
    runtime = ROOT / "results/m3i/runtime.json"
    laptop = json.loads(runtime.read_bytes()) if runtime.is_file() else None
    if laptop is not None and laptop.get("status") != "PASS":
        laptop = None
    return {"source_commit": MODEL_SOURCE, "freeze_commit": FREEZE_COMMIT, "provenance": provenance,
            "dataset": {"train": sources["coco_train_30k"]["total_images"],
                        "h_subset": sources["coco_train_30k"]["retained_from_m2h"],
                        "dev": sources["coco_dev_1k_unchanged"]["images"],
                        "confirmation": sources["coco_confirm_f_preregistration"]["confirm_images"],
                        "confirmation_source": sources["coco_confirm_f_preregistration"]["source"]},
            "cohorts": confirmation["cohorts"], "comparison": comparison, "per_class": per_class,
            "bosch": paired["bosch_light_diagnostic_dev"], "sign": paired["sign_golden_dev_parity"],
            "training": {
                "general": {"curve": general, "best_epoch": records["f2_general_results.json"]["best_epoch"] + 1,
                            "optimizer_steps": general[-1]["global_step"], "epoch_seconds": sum(r["epoch_sec"] for r in general),
                            "elapsed_seconds": records["f2_general_results.json"]["elapsed_sec"]},
                "light": {"curve": light, "best_epoch": records["f3_light_results.json"]["detector"]["best_epoch"] + 1,
                          "optimizer_steps": light[-1]["global_step"], "epoch_seconds": sum(r["epoch_sec"] for r in light),
                          "train_tiles": records["f3_light_results.json"]["detector"]["train_tiles"]},
                "light_classifier": records["f3_light_results.json"]["lightcnn_f3"]},
            "hardware": summary["hardware_speedup"] | {"final_mean_epoch_img_s": mean(r["samples_per_sec"] for r in general),
                                                      "final_last_epoch_img_s": general[-1]["samples_per_sec"]},
            "desktop_tcp": records["runtime.json"]["benchmarks"],
            "laptop_tcp": laptop["runs"] if laptop else None}
