"""Read-only, fixed-path recognition application samples and research receipts."""
import hashlib
import json
import os
from pathlib import Path

from fastapi import HTTPException
from fastapi.responses import FileResponse

from project1_api.final_model import FREEZE, FREEZE_COMMIT, FREEZE_SHA256, MODEL_SOURCE
from project1_api.final_research import SUMMARY, SUMMARY_SHA256, approved_summary, research_final
from project1_api.product_catalog import DIRECTORY, catalog as product_catalog

ROOT = Path(__file__).resolve().parents[1]
RUN = "runs/m3"
LOCAL_BUNDLE = f"{RUN}/samples/m2h_api_smoke"
SAMPLES = {
    "street": (f"{LOCAL_BUNDLE}/coco_dev_0.jpg", "Cảnh đường phố", "image", "COCO development · bản mẫu local"),
    "signs": (f"{LOCAL_BUNDLE}/gtsdb_dev_0.png", "Biển báo ven đường", "image", "GTSDB development · bản mẫu local"),
    "signals": (f"{LOCAL_BUNDLE}/bosch_dev_0.png", "Giao lộ và đèn", "image", "Bosch development · nghiên cứu phi thương mại"),
    "sign-crop": (f"{RUN}/demo/sign-crop.png", "Biển STOP", "sign", "GTSRB validation · crop 64×64"),
    "light-crop": (f"{RUN}/demo/light-crop.png", "Đèn giao thông", "light", "Bosch development · crop ROI"),
    "drawn-sign": ("project1_api/samples/stop.png", "Biển STOP minh họa", "sign", "Hình vẽ gốc của dự án"),
    "simulation": (f"{RUN}/demo/simulator.mp4", "Một đoạn đường MetaDrive", "video", "RGB thu từ camera MetaDrive · phát lại"),
}
TEAM = "team_samples"
TEAM_SAMPLES = {
    "team-scene": (f"{TEAM}/mixed.jpg", "Giao thông hỗn hợp", "image", "MetaDrive · camera RGB phát triển"),
    "team-sign": (f"{TEAM}/stop-roi.png", "Biển STOP", "sign", "MetaDrive · ROI từ camera RGB"),
    "team-light": (f"{TEAM}/light-roi.png", "Đèn tín hiệu", "light", "MetaDrive · ROI từ camera RGB"),
    "team-recording": (f"{TEAM}/recorded-rgb.mp4", "Camera MetaDrive", "video", "MetaDrive · bản ghi RGB"),
}
RECEIPTS = {
    "m1": "results/m1/summary.json",
    "h": "results/m2h/summary.json",
    "ablation": "results/m2h/h3_ablation.json",
    "scaling": "results/m2h/h4_results.json",
    "data": "results/m2h/h1_dataset_audit.json",
}
H_COMMIT = "fdd44559fad6aad14dafdb5ef43f11e1fecfedef"
PROFILE_RECEIPTS = {
    "m2h": ("results/m2h/freeze.json", "b0b890f28fc20e33ab9a94231d4725fbac61f56c3cf2782ab76d42d176a897cb",
            H_COMMIT, "results/m2h/summary.json"),
    "m2f": (FREEZE, FREEZE_SHA256, MODEL_SOURCE, SUMMARY),
}


def active_profile_receipt(runtime):
    profile = runtime.get("profile")
    descriptor = PROFILE_RECEIPTS.get(profile)
    if runtime.get("status") != "ready" or descriptor is None:
        return None
    freeze, expected, revision, research = descriptor
    raw = (ROOT / freeze).read_bytes().replace(b"\r\n", b"\n")
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError("Unverified profile freeze")
    frozen = json.loads(raw)
    if frozen["models"] != runtime.get("models") or frozen["model_versions"] != runtime.get("model_versions"):
        raise ValueError("Live model registry differs from approved profile")
    receipt = {"profile": profile, "commit": revision, "freeze": {"path": freeze, "sha256": expected},
            "models": {key: value["sha256"] for key, value in frozen["models"].items()},
            "model_versions": frozen["model_versions"], "device": runtime.get("device"),
            "research": {"scope": "historical", "summary_path": research}}
    if profile == "m2f":
        approved_summary()
        receipt["freeze"]["commit"] = FREEZE_COMMIT
        receipt["research"].update(scope="approved_final", sha256=SUMMARY_SHA256)
    return receipt


def research():
    records, provenance = {}, {}
    for key, relative in RECEIPTS.items():
        data = (ROOT / relative).read_bytes().replace(b"\r\n", b"\n")
        records[key] = json.loads(data)
        provenance[key] = {"path": relative, "sha256": hashlib.sha256(data).hexdigest()}
    historical = records["h"]["published_receipts"]
    for key in ("ablation", "scaling", "data"):
        item = provenance[key]
        if historical[Path(item["path"]).name]["sha256"] != item["sha256"]:
            raise ValueError("Historical M2-H receipt digest differs")
    runtime_path = ROOT / "results/m3/runtime.json"
    laptop = None
    if runtime_path.is_file():
        data = runtime_path.read_bytes()
        laptop = json.loads(data)
        provenance["laptop_runtime"] = {
            "path": "results/m3/runtime.json", "sha256": hashlib.sha256(data).hexdigest(),
        }
    m1, h, ablation, scaling, data = (records[key] for key in RECEIPTS)
    try:
        final = research_final()
    except (OSError, KeyError, ValueError, TypeError):
        final = None
    return {
        "source_commit": H_COMMIT, "provenance": provenance,
        "classification": {
            "e0": m1["supplemental_e0"],
            "runs": {key: {"validation": row, "test": m1["official_test"][key]}
                     for key, row in m1["validation"].items()},
            "selected": m1["selection"]["run"],
        },
        "ablation": {
            "dataset": {key: ablation["dataset"][key] for key in ("train_images", "val_images")},
            "protocol": ablation["protocol"], "selected": ablation["selected_best_variant"],
            "screening": {key: {name: row[name] for name in ("seed", "params", "metrics", "best_epoch")}
                          for key, row in ablation["screening_seed42"].items()},
            "multiseed": ablation["multiseed_summary"],
        },
        "scaling": {key: {name: row[name] for name in ("best_val_macro_ap50", "params", "peak_reserved_mib")}
                    for key, row in scaling["general_scaling"].items()},
        "confirmation": h["h5_summary_comparison"],
        "cohorts": {source: {key: count for key, count in data[source].items()
                             if isinstance(count, int) and not isinstance(count, bool) and
                             key in {"train_images", "dev_images", "confirm_images", "train_frames", "dev_frames",
                                     "train_supervised_frames", "confirm_untouched_frames", "confirm_frames"}}
                    for source in ("coco", "gtsdb", "bosch")},
        "desktop_runtime": h["h6_runtime_cuda"],
        "laptop_runtime": laptop,
        "final": final,
        "final_receipts_status": "verified" if final is not None else "unavailable",
        "journey": journey_research(),
    }


def journey_research():
    path = ROOT / "results/product_demo/journey-metrics.json"
    if not path.is_file():
        return []
    data = json.loads(path.read_bytes())
    if data.get("status") != "PASS":
        return []
    return [{key: row[key] for key in ("id", "mode", "outcome", "travelled_m", "wall_per_sim", "reasons")}
            for row in data["attempts"]]


def register_demo(app):
    public = {} if os.environ.get("TRAFFIC_LEGACY_DEMO") == "1" else product_catalog()

    def catalog():
        if (ROOT / TEAM / "provenance.json").is_file():
            return TEAM_SAMPLES
        if app.state.traffic_status["full_frame"]["profile"] != "m2f":
            return SAMPLES
        local = "runs/m3i/samples/m2f_api_smoke"
        return SAMPLES | {key: (f"{local}/{name}", *SAMPLES[key][1:])
                          for key, name in (("street", "coco_dev_0.jpg"), ("signs", "gtsdb_dev_0.png"),
                                            ("signals", "bosch_dev_0.png"))}

    @app.get("/demo/samples", tags=["Application"])
    def samples():
        if public:
            return [{field: row[field] for field in ("id", "name", "kind", "source", "license", "split",
                                                      "attribution", "tags", "sha256")}
                    | ({"source_url": row["source_url"]} if "source_url" in row else {})
                    | {"url": f"/demo/samples/{key}",
                       "thumbnail": f"/demo/samples/{key}/thumbnail" if row.get("thumbnail") else f"/demo/samples/{key}"}
                    for key, row in public.items()]
        return [{"id": key, "name": title, "kind": kind, "source": source, "url": f"/demo/samples/{key}"}
                for key, (relative, title, kind, source) in catalog().items() if (ROOT / relative).is_file()]

    @app.get("/demo/samples/{sample_id}/thumbnail", tags=["Application"])
    def thumbnail(sample_id: str):
        row = public.get(sample_id)
        if row is None or not row.get("thumbnail"):
            raise HTTPException(404, "Thumbnail unavailable")
        return FileResponse(DIRECTORY / row["thumbnail"])

    @app.get("/demo/samples/{sample_id}", tags=["Application"])
    def sample(sample_id: str):
        if sample_id in public:
            return FileResponse(DIRECTORY / public[sample_id]["file"])
        if public:
            raise HTTPException(404, "Sample unavailable")
        item = catalog().get(sample_id)
        if item is None or not (path := ROOT / item[0]).is_file():
            raise HTTPException(404, "Local sample unavailable")
        return FileResponse(path)

    @app.get("/demo/research", tags=["Application"])
    def research_receipts():
        try:
            return research()
        except (OSError, KeyError, ValueError) as exc:
            raise HTTPException(503, "Research receipts unavailable or invalid") from exc

    @app.get("/demo/profile-receipt", tags=["Application"])
    def profile_receipt():
        try:
            return active_profile_receipt(app.state.traffic_status["full_frame"])
        except (OSError, KeyError, ValueError) as exc:
            raise HTTPException(503, "Active profile receipt unavailable or invalid") from exc
