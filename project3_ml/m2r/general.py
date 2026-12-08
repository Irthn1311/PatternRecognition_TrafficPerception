"""Compare exact M2 D0, stronger pretrained R-CNN, and a bounded SSD runtime variant."""
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from perception_core.detectors import COCO_CLASSES, CocoDetector, D0_PATH
from perception_core.refinement_models import FRCNN_PATH, FasterDetector, faster_mode, profile_ssd
from project3_ml.gtsrb import sha256
from project3_ml.m1.data import read_json, write_json
from project3_ml.m1.train import resources
from project3_ml.m2.det_metrics import coco_ap, compact, match, tune_thresholds
from project3_ml.m2.detection_data import read_frame
from project3_ml.m2r.data import PLAN, RESULTS, RUNS, rows

BASE = Path("results/m2/freeze.json")
GENERAL_CLASSES=[label for label in COCO_CLASSES.values() if label not in {"stop_sign","traffic_light"}]
ALL_CLASSES=list(COCO_CLASSES.values())


def safe_baseline():
    freeze=read_json(BASE)
    for spec in list(freeze["models"].values())+list(freeze["manifests"].values()):
        if sha256(Path(spec["path"])) != spec["sha256"]:
            raise ValueError(f"M2 artifact mismatch: {spec['path']}")
    return freeze


def measure(values):
    return {"n":len(values),"p50_ms":float(np.quantile(values,.5)),"p95_ms":float(np.quantile(values,.95))}


def summary(operating,n):
    return {"macro_recall":float(np.mean([operating[name]["recall"] for name in GENERAL_CLASSES])),
            "macro_fp_per_frame":float(np.mean([operating[name]["fp"]/n for name in GENERAL_CLASSES])),
            "person_recall":operating["person"]["recall"],"motorcycle_recall":operating["motorcycle"]["recall"]}


def evaluate_candidate(name, detector, development, frozen_thresholds, device):
    prediction, elapsed, timing = {},[],defaultdict(list)
    if device=="cuda":
        torch.cuda.reset_peak_memory_stats()
    for row in development[:5]:
        detector.detect(read_frame(row))
    for row in development:
        image=read_frame(row)
        start=time.perf_counter()
        if name=="ssd_optimized":
            data, stages = profile_ssd(detector,image,True)
        elif name=="ssd_exact":
            data, stages=profile_ssd(detector,image)
        else:
            data,stages=detector.detect(image),{}
        if device=="cuda":
            torch.cuda.synchronize()
        elapsed.append((time.perf_counter()-start)*1000)
        prediction[row["id"]]=data
        for key,v in stages.items():
            timing[key].append(v)
    thresholds=frozen_thresholds
    if thresholds is None:
        thresholds={label: record["threshold"] for label,record in tune_thresholds(
            development,prediction,ALL_CLASSES).items()}
        if name=="ssd_optimized":
            thresholds={label:max(.08,limit) for label,limit in thresholds.items()}
        if name=="faster_runtime":
            thresholds={label:max(.12,limit) for label,limit in thresholds.items()}
    operating=match(development,prediction,ALL_CLASSES,thresholds)
    RUNS.mkdir(parents=True,exist_ok=True)
    p=RUNS/f"{name}_dev_predictions.json"
    write_json(p,prediction)
    return {"thresholds":thresholds,"ap":coco_ap(development,prediction,ALL_CLASSES),
            "ranked_protocol":name not in {"ssd_optimized","faster_runtime"},
            "operating":compact(operating),"n":len(development),"latency":measure(elapsed),
            "stages":{k:measure(v) for k,v in timing.items()},"prediction_file":p.as_posix(),
            "prediction_sha256":sha256(p),**summary(operating,len(development)),**resources(device)}


def run(device="cuda"):
    torch.set_num_threads(2)
    freeze=safe_baseline()
    development=rows("coco_dev")
    old_ids=set(read_json(Path("results/m2r/cohorts.json"))["sources"]["coco"]["excluded_old"])
    assert not {row["id"] for row in development}&old_ids
    approved=read_json(PLAN)["objectives"]["general"]
    ssd=CocoDetector(D0_PATH,device)
    a=ssd.detect(read_frame(development[0]))
    b,_=profile_ssd(ssd,read_frame(development[0]))
    assert a==b
    legacy_ids={row["id"] for row in read_json(Path("datasets/processed/m2/coco_manifest.json")) if row["split"]=="val"}
    frozen_dev=[r for r in development if r["id"] in legacy_ids]
    results={}
    results["ssd_exact"]=evaluate_candidate("ssd_exact",ssd,development,freeze["thresholds"],device)
    results["ssd_optimized"]=evaluate_candidate("ssd_optimized",ssd,development,None,device)
    del ssd
    if device=="cuda":
        torch.cuda.empty_cache()
    if not sha256(FRCNN_PATH).startswith("fb6a3cc7"):
        raise ValueError("Faster R-CNN weight SHA prefix differs from the publisher")
    try:
        faster=FasterDetector(FRCNN_PATH,device)
        pil=read_frame(max(development,key=lambda row:row["width"]*row["height"]))
        trial=time.perf_counter()
        faster.detect(pil)
        results["faster_pilot"]={"wall_ms":(time.perf_counter()-trial)*1000,"frame":list(pil.size),**resources(device)}
        results["faster_ranked"]=evaluate_candidate("faster_ranked",faster,development,None,device)
        # One explicit faster runtime candidate; compare operating quality and timing.
        faster_mode(faster,True)
        results["faster_runtime"]=evaluate_candidate("faster_runtime",faster,development,None,device)
    except torch.cuda.OutOfMemoryError:
        results["faster_pilot"]={"status":"FAIL","reason":"CUDA OOM at native high resolution, batch 1"}
    base=results["ssd_exact"]
    accepted=[]
    for key, record in results.items():
        if key in ("ssd_exact","faster_pilot"):
            continue
        allowed=all(record[k]>=base[k]-approved["max_person_motorcycle_recall_drop"]
                    for k in ("person_recall","motorcycle_recall")) and (
            record["macro_fp_per_frame"] <= base["macro_fp_per_frame"] + approved["max_macro_fp_per_frame_increase"])
        record["passes_guards"]=allowed
        if allowed:
            accepted.append(key)
    with_gain=[name for name in accepted if results[name]["macro_recall"]>=base["macro_recall"]+.005]
    selected=max(with_gain,key=lambda name:(results[name]["macro_recall"],
                                             -results[name]["latency"]["p95_ms"])) if with_gain else "ssd_exact"
    predictions=read_json(Path(base["prediction_file"]))
    legacy_prediction={r["id"]:predictions[str(r["id"])] for r in frozen_dev}
    replay=coco_ap(frozen_dev,legacy_prediction,ALL_CLASSES)
    prior=read_json(Path("results/m2/d0_validation.json"))["ap"]
    delta=max(abs(prior[label]["ap50"]-replay[label]["ap50"]) for label in ALL_CLASSES)
    write_json(RESULTS/"general.json",{"status":"PASS","device":device,"precision":"FP32","results":results,
                                       "original_D0_dev_reproduced_n":len(frozen_dev),
                                       "original_D0_dev_ap50_max_delta":delta,
                                       "selected":selected,"selection_guard":approved,"faster_weight_sha256":sha256(FRCNN_PATH),
                                       "method":"Expand dev; AP ranked for exact SSD/Faster, runtime metrics separately. "
                                                "Candidates must meet person, motorcycle and FP guard; prefer recall then p95."})
    print(selected,{name:{"recall":rec.get("macro_recall"),"latency":rec.get("latency")}
                    for name,rec in results.items()},flush=True)


if __name__=="__main__":
    run()
