"""Select on locked development and run a separate paired confirmation pass."""
import argparse
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch

from perception_core.contracts import FrameIdentity
from perception_core.detectors import D0_ID, D0_PATH, CocoDetector
from perception_core.refinement import build_refined
from perception_core.refinement_models import FRCNN_ID, FRCNN_PATH, faster_mode
from perception_core.sign_m1 import MODEL_VERSION
from perception_core.light import LightModel
from perception_core.tracking import Tracker
from project3_ml.gtsrb import sha256
from project3_ml.m1.data import SIZE as M1_CROP_SIZE, read_json, write_json
from project3_ml.m1.train import resources
from project3_ml.m2.det_metrics import coco_ap, match
from project3_ml.m2.detection_data import read_frame
from project3_ml.m2.evaluate import bboxes, loaded_engine, sign_label, bosch_label, track_metrics
from project3_ml.m2.integration import overlay
from project3_ml.m2.lights import probabilities
from project3_ml.m2r.data import ACQUISITION, CACHE, CONFIRM_KEYS, PLAN, RESULTS, RUNS, rows, selected_rows, verify_published
from project3_ml.m2r.general import ALL_CLASSES, safe_baseline
from project3_ml.m2r.metrics import fine_report, paired_recall_interval, ranked_report
from project3_ml.m2r.train_light import action_stats, raw_in_domain, real_crops

FREEZE=RESULTS/"freeze.json"
M2_FREEZE=Path("results/m2/freeze.json")


def file_reference(path):
    return {"path":Path(path).as_posix(),"sha256":sha256(Path(path))}


def detection_predictions(detector,records):
    return {row["id"]:detector.detect(read_frame(row)) for row in records}


def source_scale(name):
    def scale(row,w,h):
        if name=="ssd":
            return w*320/row["width"],h*320/row["height"]
        if name=="faster":
            factor=min(800/min(row["width"],row["height"]),1333/max(row["width"],row["height"]))
        elif name=="light":
            factor=min(704/round(row["width"]*.56),704/row["height"])
        else:
            ww,hh=(960,576) if name=="r2b" else (640,384)
            factor=min(ww/row["width"],hh/row["height"])
        return w*factor,h*factor
    return scale


def freeze():
    if FREEZE.exists():
        raise ValueError("M2-R model bundle already frozen")
    torch.set_num_threads(2)
    baseline=safe_baseline()
    selection=read_json(RESULTS/"general.json")
    a,b=(read_json(RESULTS/f"{stage}.json") for stage in ("r2a","r2b"))
    light_det=read_json(RESULTS/"r3a.json")
    adaptation=read_json(RESULTS/"light_adaptation.json")
    chosen_general=selection["selected"]
    record=selection["results"][chosen_general]
    # Baseline and candidate on the same expanded development set.
    gt=rows("gtsdb_dev")
    bg=rows("bosch_dev")
    base=loaded_engine(baseline,"cuda")
    sign_base_pred=detection_predictions(base.d1,gt)
    light_base_pred=detection_predictions(base.d0,bg)
    sign_base=ranked_report(gt,sign_base_pred,["traffic_sign"],baseline["thresholds"],source_scale("r2a"))
    light_base=ranked_report(bg,light_base_pred,["traffic_light"],baseline["thresholds"],source_scale("ssd"))
    ca=max((a,b),key=lambda v:(v["best_ap50"],v["best_ap50_95"],v["name"]=="r2a"))
    sign_base_ap=sign_base["ap"]["traffic_sign"]["ap50"]
    sign_choice=ca["name"] if ca["best_ap50"]>sign_base_ap else "m2_d1"
    light_use=light_det["best_ap50"]>light_base["ap"]["traffic_light"]["ap50"]
    light_cand=next(row for row in adaptation["candidates"] if row["seed"]==adaptation["selected_seed"])
    l0=adaptation["baseline_validation"]["raw_compatible"]["compatible_3class_macro_f1"]
    l1=light_cand["validation"]["raw_compatible"]["compatible_3class_macro_f1"]
    adapted=light_cand["passes_reject_gate"] and l1>l0
    models={"sign":baseline["models"]["sign"],
            "general":file_reference(FRCNN_PATH if chosen_general.startswith("faster") else D0_PATH),
            "sign_detector":file_reference(ca["checkpoint"]) if sign_choice!="m2_d1" else baseline["models"]["d1"],
            "light":file_reference(adaptation["selected"]) if adapted else baseline["models"]["light"]}
    if light_use:
        models["light_detector"]=file_reference(light_det["checkpoint"])
    sign_size = ca["wh"] if sign_choice != "m2_d1" else [640, 384]
    faster = chosen_general.startswith("faster")
    transforms = {
        "general": {"short_side_px": 800, "long_side_limit_px": 1333, "resize": "torchvision", "rank_floor": .005,
                    "runtime_floor": .12 if chosen_general == "faster_runtime" else .005} if faster else
                   {"input_wh": [320, 320], "resize": "torchvision SSD stretch"},
        "sign_detector": {"input_wh": sign_size, "resize": "centered RGB letterbox"},
        "light_detector": {"input_wh": [704, 704], "width_fraction": .56, "overlap_fraction": .12,
                           "resize": "centered RGB letterbox", "classwise_nms_iou": .45} if light_use else None,
        "sign_classifier": {"crop_wh": [M1_CROP_SIZE, M1_CROP_SIZE], "preprocess": "unchanged frozen M1"},
        "light_classifier": {"crop_wh": [32, 64], "preprocess": "frozen CARLA RGB stats"},
    }
    thresholds=baseline["thresholds"]|record["thresholds"]|{
        "traffic_sign":ca["threshold"] if sign_choice!="m2_d1" else baseline["thresholds"]["traffic_sign"],
        "traffic_light":light_det["threshold"] if light_use else record["thresholds"]["traffic_light"],
        "fine_sign":baseline["thresholds"]["fine_sign"]}
    config={"profile":"m2r","precision":"FP32","state":"FROZEN_BEFORE_CONFIRMATION",
            "data_plan_sha256":sha256(PLAN),"acquisition_sha256":sha256(ACQUISITION),
            "baseline":file_reference(M2_FREEZE),"models":models,
            "general":chosen_general,"sign_detector":sign_choice,
            "model_versions":[FRCNN_ID if chosen_general.startswith("faster") else D0_ID,
                              ca["model_id"] if sign_choice!="m2_d1" else "mobilenet-v3-small-center-sign-m2-v1",
                              light_det["model_id"] if light_use else "general-light",
                              MODEL_VERSION,"lightcnn-bosch-r3b" if adapted else "carla-lightcnn-m2-v1"],
            "thresholds":thresholds,"transforms":transforms,"full_frame_categories":baseline["full_frame_categories"],
            "development_manifests":{key:file_reference(CACHE/f"{key}.json") for key in
                                     ("gtsdb_train","gtsdb_dev","coco_dev","bosch_train","bosch_dev")},
            "light_adaptation_diagnostic":file_reference(adaptation["selected"]),
            "development_decisions":{"general":chosen_general,"sign":sign_choice,"light_detector":light_use,
                                     "lightcnn_adapted":adapted,"sign_baseline_ap":sign_base_ap,
                                     "sign_candidate_ap":ca["best_ap50"],"light_baseline_ap":light_base["ap"]["traffic_light"],
                                     "light_candidate_ap":light_det["best_ap50"],"lightcnn_baseline_f1":l0,
                                     "lightcnn_candidate_f1":l1,"lightcnn_dev_gate":light_cand["passes_reject_gate"]},
            "confirmation_plan":"Paired exact M2 / selected M2R on the same new origin IDs with FP32.",
            "roi_caps":{"traffic_light":16,"traffic_sign":16},"temporal":{"max_observed_gap_s":.35,
                      "green_votes":3,"red_votes":1,"yellow_votes":2}}
    RUNS.mkdir(parents=True,exist_ok=True)
    receipts={}
    for name,obj in (("sign",sign_base_pred),("light",light_base_pred)):
        path=RUNS/f"m2_exact_{name}_dev.json"
        write_json(path,obj)
        receipts[name]=file_reference(path)
    write_json(RESULTS/"baseline_development.json",{"gtsdb":sign_base,"bosch":light_base,"predictions":receipts})
    refined = build_refined(config, "cuda")
    dev_evidence = {}
    for profile, engine in (("R0", base), ("refined", refined)):
        dev_evidence[profile] = {}
        for domain, cohort, family, mapper, policy in (
            ("gtsdb", gt, "traffic_sign", sign_label, sign_choice if profile == "refined" else "r2a"),
            ("bosch", bg, "traffic_light", bosch_label,
             ("light" if light_use else "faster" if faster else "ssd") if profile == "refined" else "ssd"),
        ):
            boxes = {}
            showcase = {cohort[len(cohort)//3]["id"], cohort[2*len(cohort)//3]["id"]}
            previews = []
            for row in cohort:
                image = read_frame(row)
                result = engine.analyze(image, time_identity(row))
                boxes[row["id"]] = bboxes(result)
                if row["id"] in showcase:
                    preview = RUNS/f"{profile}_{domain}_dev_frame_{row['id']}.png"
                    overlay(image, result.model_dump(mode="json")["detections"], preview)
                    previews.append(file_reference(preview))
            output = RUNS/f"{profile}_{domain}_development_full_frame.json"
            write_json(output, boxes)
            dev_evidence[profile][domain] = {"fine": fine_report(cohort, boxes, family, mapper, source_scale(policy)),
                                             "predictions": file_reference(output), "previews": previews}
    write_json(RESULTS/"fine_development.json", dev_evidence)
    write_json(FREEZE,config)
    print(config["development_decisions"],flush=True)


@torch.inference_mode()
def classify_bosch(engine,records,model=None):
    images,labels,_=real_crops(records)
    light = engine.light if model is None else model
    p=probabilities(light.model,images,light.stats,engine.device)
    return raw_in_domain(p,labels)|{"operating":action_stats(p,labels,light.threshold)}


def time_identity(row, frame_id=0, timestamp=None):
    return FrameIdentity(episode_id=str(row.get("group","benchmark")),source=row["source"],frame_id=frame_id,
                         captured_monotonic_s=time.monotonic() if timestamp is None else timestamp)


def temporal_records(frames, values, refined):
    grouped={}
    for row in frames:
        grouped.setdefault(row["group"],[]).append(row)
    out={}
    for key,group in grouped.items():
        tracker=Tracker(allow_id_gaps=refined)
        series=[]
        for i,row in enumerate(group[::2]):
            response=values[row["id"]]
            dets,state=tracker.update(time_identity(row,row["id"],row["id"]/15),response.detections)
            filtered={item["track_id"]:item["label"] for item in state}
            series.append({"index":row["id"],"gt":[{"xyxy":x["xyxy"],"label":x["label"]}
                                                  for x in row["boxes"] if bosch_label(x)],
                           "detections":[{"id":d.track_id,"class":d.coarse_class,"bbox":list(d.bbox_xyxy_px),
                                          "raw":d.classifier_label,"filtered":filtered.get(d.track_id)} for d in dets]})
        metrics = track_metrics(series)
        metrics["missed_or_censored"] = {
            event: {profile: total - len(delays) for profile, delays in
                    metrics["direct_transition_observed_delays_ms"][event].items()}
            for event, total in metrics["direct_transition_gt_counts_iou_proxy"].items()}
        out[key]=metrics|{"source_rate_hz":15,"sampled_rate_hz":7.5}
    return out


def recall_intervals(bench, operating):
    results = {}
    for domain, records in bench.items():
        if domain == "coco":
            classes = [label for label in ALL_CLASSES if label != "traffic_light"]
        else:
            classes = ["traffic_sign" if domain == "gtsdb" else "traffic_light"]
        values = defaultdict(lambda: np.zeros((len(classes), 3), dtype=np.int64))
        for row in records:
            for profile, (predictions, thresholds) in enumerate(operating[domain]):
                detected = match([row], predictions, classes, thresholds)
                for i, category in enumerate(classes):
                    values[row["group"]][i][profile] += detected[category]["tp"]
                    if profile == 0:
                        values[row["group"]][i][2] += detected[category]["gt"]
        results[domain] = paired_recall_interval(values) | {"classes": classes}
    return results


def confirmation(commit):
    if (RESULTS/"confirmation.json").exists():
        raise ValueError("Confirmation output already exists")
    verify_published(FREEZE,commit)
    config=read_json(FREEZE)
    if sha256(PLAN)!=config["data_plan_sha256"]:
        raise ValueError("Confirmation plan drifts")
    torch.set_num_threads(2)
    bench={name.removesuffix("_confirmation"):rows(name) for name in CONFIRM_KEYS}
    if sha256(ACQUISITION)!=config["acquisition_sha256"]:
        raise ValueError("Bounded acquisition plan drifts")
    for name,records in bench.items():
        assert [row["id"] for row in records]==[row["id"] for row in selected_rows(name+"_confirmation")]
    baseline=safe_baseline()
    start=time.perf_counter()
    all_results={}
    operating = defaultdict(list)
    general_scale="faster" if config["general"].startswith("faster") else "ssd"
    for label,refined in (("R0",False),("refined",True)):
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        engine=build_refined(config,"cuda") if refined else loaded_engine(baseline,"cuda")
        candidate_cfg=config if refined else baseline
        limits=candidate_cfg["thresholds"]
        payload={}
        for domain in ("coco","gtsdb","bosch"):
            cohort=bench[domain]
            if domain=="coco":
                detector,classes=engine.d0,ALL_CLASSES
                resize=general_scale if refined else "ssd"
            elif domain=="gtsdb":
                detector,classes=engine.d1,["traffic_sign"]
                resize=config["sign_detector"] if refined else "r2a"
            elif refined and engine.lights is not None:
                detector,classes=engine.lights,["traffic_light"]
                resize="light"
            else:
                detector,classes=engine.d0,["traffic_light"]
                resize=general_scale if refined else "ssd"
            ranked=detection_predictions(detector,cohort)
            operating[domain].append((ranked, limits))
            report=ranked_report(cohort,ranked,classes,limits,source_scale(resize))
            if domain=="coco" and refined and config["general"] in {"faster_runtime","ssd_optimized"}:
                report["operating_floor_ap"]=report["ap"]
                if config["general"] == "faster_runtime":
                    faster_mode(detector, False)
                    try:
                        ap_preds = detection_predictions(detector, cohort)
                    finally:
                        faster_mode(detector, True)
                else:
                    ap_preds = detection_predictions(CocoDetector(D0_PATH, "cuda"), cohort)
                report["ap"]=coco_ap(cohort,ap_preds,classes)
                write_json(RUNS/f"{label}_{domain}_ranked_predictions.json",ap_preds)
            predictions={"detection":ranked}
            if domain in {"gtsdb","bosch"}:
                responses={row["id"]:engine.analyze(read_frame(row),time_identity(row)) for row in cohort}
                boxes={i:bboxes(response) for i,response in responses.items()}
                predictions["full_frame"]=boxes
                family="traffic_sign" if domain=="gtsdb" else "traffic_light"
                mapper=sign_label if domain=="gtsdb" else bosch_label
                report["end_to_end"]=fine_report(cohort,boxes,family,mapper,source_scale(resize))
                if domain=="bosch":
                    report["oracle"]=classify_bosch(engine,cohort)
                    if refined and not config["development_decisions"]["lightcnn_adapted"]:
                        diagnostic=config["light_adaptation_diagnostic"]
                        path=Path(diagnostic["path"])
                        if sha256(path)!=diagnostic["sha256"]:
                            raise ValueError("Adaptation diagnostic checkpoint mismatch")
                        report["unselected_adaptation_oracle"]=classify_bosch(
                            engine,cohort,LightModel(path,"cuda"))
                    report["temporal"]=temporal_records(cohort,responses,refined)
                else:
                    accepted=correct=total=0
                    for row in cohort:
                        image=read_frame(row)
                        gt=row["boxes"]
                        if not gt:
                            continue
                        rois=engine.sign_classifications([image.crop(box["xyxy"]) for box in gt])
                        total+=len(gt)
                        accepted+=sum(item["label"] is not None for item in rois)
                        correct+=sum(item["label"]==sign_label(box) for item,box in zip(rois,gt))
                    report["oracle"]={"total":total,"accepted":accepted,"correct":correct}
            destination=RUNS/f"{label}_{domain}_confirmation_predictions.json"
            write_json(destination,predictions)
            report["predictions"]=file_reference(destination)
            report["manifest"]=file_reference(CACHE/f"{domain}_confirmation.json")
            payload[domain]=report
            print(label,domain,report["ap"],flush=True)
        all_results[label]=payload|{"resources":resources("cuda")}
        del engine
        torch.cuda.empty_cache()
    write_json(RESULTS/"confirmation.json",{"freeze_commit":commit,"freeze_sha256":sha256(FREEZE),
        "precision":"FP32","device":torch.cuda.get_device_name(),"elapsed_s":time.perf_counter()-start,
        "cohort_counts":{name:len(manifest) for name,manifest in bench.items()},"paired":all_results,
        "recall_intervals": recall_intervals(bench, operating)})


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--freeze",action="store_true")
    parser.add_argument("--confirmation")
    opts=parser.parse_args()
    freeze() if opts.freeze else confirmation(opts.confirmation)
