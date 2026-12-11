"""Run the retrospective EDA from the repository root."""

import argparse
from collections import Counter, defaultdict
from contextlib import ExitStack
import csv
import json
from pathlib import Path

import torch

from .analysis import class_rows, mapped_bosch, measure_geometry, measure_pixels
from .sources import Sources, LIGHTS, LABELS, digest


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = dict.fromkeys(key for row in rows for key in row)
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=2)+"\n", encoding="utf-8")


def historical(source, tables):
    def put(table, dataset, stage, split, rows):
        tables[table].extend(dict(dataset=dataset, stage=stage, split=split,
                                  status="HISTORICAL_AUDIT", **r) for r in rows)
    f = source.receipt("m2f/f1_dataset_audit")
    h = source.receipt("m2h/h1_dataset_audit")
    final = f["coco_train_30k"]
    for split, frames, counts, negatives in (
        ("train",final["total_images"], final["class_boxes"],final["empty_negative_images"]),
        ("dev",h["coco"]["dev_images"],h["coco"]["dev_class_boxes"],None),
        ("confirmation",f["coco_confirm_f_preregistration"]["confirm_images"],
         f["coco_confirm_f_preregistration"]["confirm_class_boxes"],
         f["coco_confirm_f_preregistration"]["confirm_empty_negatives"]),
    ):
        put("class_balance","COCO","locked_receipt",split,class_rows(Counter(counts),tuple(counts),"box"))
        put("receipt_cohorts","COCO","locked_receipt",split,[dict(frames=frames,boxes=sum(counts.values()),
                                                                 negatives=negatives)])
    # The retained 12k is nested in the 29.4k, never add it to that total.
    old = Counter(h["coco"]["train_class_boxes"])
    extra = Counter(final["class_boxes"]) - old
    for stage, frames, counts in (("retained_12k",12000,old),("added_17400",17400,extra)):
        put("class_balance","COCO",stage,"train",class_rows(counts,tuple(final["class_boxes"]),"box"))
        put("receipt_cohorts","COCO",stage,"train",[dict(frames=frames,boxes=sum(counts.values()))])
    bosch = h["bosch"]
    for split, frames in (("train",bosch["train_supervised_frames"]),("dev",bosch["dev_frames"])):
        counts = Counter(bosch[f"{split}_state_counts"])
        put("class_balance","Bosch","locked_receipt",split,class_rows(counts,tuple(sorted(counts)),"box"))
        mapped = Counter()
        for label,n in counts.items():
            mapped[mapped_bosch(label)] += n
        put("bosch_mapping","Bosch","locked_receipt",split,class_rows(mapped,tuple(mapped),"box"))
        put("receipt_cohorts","Bosch","locked_receipt",split,[dict(frames=frames,boxes=sum(counts.values()))])
    light = source.receipt("m2f/f3_light_results")["lightcnn_f3"]
    put("receipt_cohorts","LightCNN","locked_receipt","train",[
        dict(metric="train_entries", count=light["total_train_crops"]),
        dict(metric="matched_detector_roi_entries_before_repeat",
             count=sum(light["detector_matched_train_rois"].values())),
        dict(metric="yellow_matched_entries_before_repeat",count=light["detector_matched_train_rois"]["1"]),
        dict(metric="hard_negative_entries",count=light["detector_hard_negatives"]),
    ])
    for metric,count in source.receipt("m2/carla_data")["exclusions"].items():
        put("receipt_cohorts","CARLA","deduplicated","all",[dict(metric=metric,count=count)])
    sign = source.receipt("m1/test")
    put("receipt_cohorts","GTSRB","locked_receipt","test",[dict(metric="official_test_roi",count=sign["count"])])
    for dataset,stage,key in (("GTSRB","locked","m1/data"),("CARLA","deduplicated","m2/carla_data")):
        receipt = source.receipt(key)
        for split, counts in receipt.get("class_counts",receipt.get("support",{})).items():
            observed = [r for r in tables["class_balance"] if
                        (r["dataset"],r["stage"],r["split"]) == (dataset,stage,split)]
            if observed and [r["count"] for r in observed] != (counts if isinstance(counts,list)
                                                               else [counts[r["label"]] for r in observed]):
                raise ValueError(f"{dataset} {split} class counts disagree with historical receipt")


def run(repo, roots, migration, out, local_run, pixel_train, pixel_other, assign):
    for target in (out,local_run):
        target.mkdir(parents=True,exist_ok=True)
    tables = defaultdict(list)
    inventory, evidence, checks = [], [], []
    registered = {}
    with ExitStack() as stack, (local_run/"pixel_sample.csv").open("w",encoding="utf-8",newline="") as sample:
        writer = csv.writer(sample)
        writer.writerow(("dataset","stage","split","id","label","decode"))
        source = Sources(repo, roots, migration, stack)
        cohorts = [*source.gtsrb(), *source.carla(), *source.gtsdb(), *source.detectors()]
        for cohort in cohorts:
            key = cohort.dataset, cohort.stage, cohort.split
            print("EDA", *key, len(cohort.rows), flush=True)
            registered[key] = cohort
            context = dict(zip(("dataset","stage","split"),key))
            initial = {t:len(v) for t,v in tables.items()}
            def add(table, rows):
                tables[table].extend({**context,**r} for r in rows)
            ids = [(r.get("source",cohort.dataset),r["id"]) for r in cohort.rows]
            if len(set(ids)) != len(ids):
                raise ValueError(f"{key}: duplicate sample ID within split")
            group_count = len({r.get("group") for r in cohort.rows if r.get("group") is not None})
            if cohort.image_unit == "ROI":
                counter = Counter(r["label"] for r in cohort.rows)
                if set(counter)-set(cohort.labels):
                    raise ValueError(f"{key}: unexpected class")
                add("class_balance", class_rows(counter,cohort.labels,"ROI"))
                add("collection_counts",[dict(group=g,label=l,count=n) for (g,l),n in sorted(
                    Counter((r["group"],r["label"]) for r in cohort.rows if r.get("group") is not None).items())])
                if cohort.dataset == "GTSRB":
                    from .analysis import describe
                    wh = [(r["roi"][2]-r["roi"][0],r["roi"][3]-r["roi"][1]) for r in cohort.rows]
                    for metric, vals in (("width_px",[w for w,h in wh]),("height_px",[h for w,h in wh]),
                                         ("aspect",[w/h for w,h in wh])):
                        add("geometry",[dict(space="roi_annotation",label="all",metric=metric,**describe(vals))])
                if cohort.dataset == "CARLA" and cohort.stage == "deduplicated":
                    counts = Counter(r["recorded_hash"] for r in cohort.rows)
                    add("quality",[dict(check="recorded_exact_duplicate_members",
                                        count=sum(n for n in counts.values() if n>1))])
                boxes = None
            else:
                boxes = measure_geometry(cohort,add,assign)
            if cohort.stage == "raw":
                available = sampled = read = 0
                pixel_status = "NOT_APPLICABLE"
            else:
                available,sampled,read = measure_pixels(
                    cohort,add,pixel_train if cohort.split=="train" else pixel_other,writer)
                pixel_status = ("BLOCKED" if not read else "PARTIAL" if available < len(cohort.rows) or read < sampled
                                else "FULL_PIXEL" if read == len(cohort.rows) else "SAMPLED_PIXEL")
            inventory.append(dict(**context, unit=cohort.image_unit, expected=len(cohort.rows),
                                  annotation_rows=len(cohort.rows), annotation_status="FULL_ANNOTATION",
                                  valid_boxes=boxes, groups=group_count or None,
                                  pixel_found=available,pixel_sampled=sampled,pixel_read=read,pixel_status=pixel_status,
                                  pixel_coverage=read/len(cohort.rows) if cohort.rows else None,
                                  source=cohort.source,sha256=cohort.sha))
            for table,rows in tables.items():
                nrows=len(rows)-initial.get(table,0)
                if nrows:
                    evidence.append(dict(**context,metric=table,source=cohort.source,unit=cohort.image_unit,
                                         aggregate_rows=nrows, cohort_n=len(cohort.rows),
                                         measured_n=read if table in {"pixels","pixel_rgb"} else len(cohort.rows),
                                         method="seed 42; local candidates" if table in {"pixels","pixel_rgb"} else "annotation",
                                         status=pixel_status if table in {"pixels","pixel_rgb"} else "FULL_ANNOTATION"))

        for (dataset,stage,split), current in registered.items():
            for (other_dataset,other_stage,other_split), other in registered.items():
                if (dataset,stage)!=(other_dataset,other_stage) or split >= other_split:
                    continue
                for key in ("id","group","recorded_hash"):
                    a = {(r.get("source",dataset),r[key]) for r in current.rows if r.get(key) is not None}
                    b = {(r.get("source",dataset),r[key]) for r in other.rows if r.get(key) is not None}
                    checks.append(dict(dataset=dataset,stage=stage,left=split,right=other_split,key=key,
                                       left_count=len(a),right_count=len(b),intersection=len(a&b) if a and b else None))
        historical(source,tables)
        import yaml
        bosch_receipt = source.receipt("m2h/h1_dataset_audit")["bosch"]
        name = "datasets/downloads/migration_annotations/bosch_train.yaml"
        raw = source.data(name,bosch_receipt["train_yaml_sha256"],"Dataset")
        if raw:
            publisher = yaml.safe_load(raw)
            counts = Counter(b["label"].casefold() for r in publisher for b in r["boxes"])
            scope = dict(dataset="Bosch",stage="publisher_annotations",split="archive_train_backbone")
            tables["class_balance"].extend({**scope,**r} for r in class_rows(counts,tuple(sorted(counts)),"box"))
            inventory.append(dict(**scope,unit="frame",expected=len(publisher),annotation_rows=len(publisher),
                                  annotation_status="FULL_ANNOTATION",raw_boxes=sum(counts.values()),
                                  pixel_found=None,pixel_sampled=0,pixel_read=0,pixel_status="NOT_APPLICABLE",
                                  source=name,sha256=bosch_receipt["train_yaml_sha256"]))
            evidence.append(dict(**scope,metric="class_balance",source=name,unit="box",
                                 aggregate_rows=len(counts),cohort_n=len(publisher),measured_n=sum(counts.values()),
                                 method="publisher raw labels; not the final selected cohort",
                                 status="FULL_ANNOTATION"))
        rep = source.receipt("m2f/freeze")
        weights = {}
        for name,model in rep["models"].items():
            path = source.locate(model["path"])
            status = "NOT_AVAILABLE" if not path else "PASS" if digest(path)==model["sha256"] else "FAIL"
            if status == "FAIL":
                raise ValueError(f"Frozen checkpoint bytes differ: {name}")
            weights[name] = status

    blockers = []
    for dataset,stage,split,expected,reason in (
        ("COCO","locked","train",29400,"Missing coco_train_30k.json and corresponding train2017 payload"),
        ("COCO","locked","dev",1000,"Missing coco_dev_1k.json and corresponding train2017 payload"),
        ("COCO","locked","confirmation",600,"Missing coco_confirm_f_plan.json and corresponding train2017 payload"),
        ("Bosch","locked","train",2070,"Missing bosch_train.json membership after 310 historical retrieval failures"),
        ("Bosch","locked","dev",732,"Missing bosch_dev.json membership after historical retrieval"),
        ("Bosch","locked","independent_test",None,"Historical test archive HTTP 403"),
        ("LightCNN","locked","train",23019,"Exact ROI provenance manifest unavailable; receipt entries only"),
    ):
        if (dataset,stage,split) not in registered:
            blockers.append(dict(dataset=dataset,stage=stage,split=split,metric="cohort_membership",
                                 expected=expected,observed=0,status="BLOCKED",reason=reason))
    for r in inventory:
        if r["pixel_status"] in {"BLOCKED","PARTIAL"}:
            blockers.append(dict(dataset=r["dataset"],stage=r["stage"],split=r["split"],metric="local_pixel_availability",
                                 expected=r["expected"],observed=r["pixel_found"],status=r["pixel_status"],
                                 reason="Only matching source images from searched local roots are eligible"))
    hist = defaultdict(int)
    for table,rows in tables.items():
        for r in rows:
            if r.get("status") == "HISTORICAL_AUDIT":
                hist[table,r["dataset"],r["stage"],r["split"]] += 1
    for (table,dataset,stage,split),n in sorted(hist.items()):
        evidence.append(dict(dataset=dataset,stage=stage,split=split,metric=table,source=
                             {"COCO":"results/m2f/f1_dataset_audit.json; results/m2h/h1_dataset_audit.json",
                              "Bosch":"results/m2h/h1_dataset_audit.json",
                              "GTSRB":"results/m1/test.json",
                              "CARLA":"results/m2/carla_data.json",
                              "LightCNN":"results/m2f/f3_light_results.json"}[dataset],
                             aggregate_rows=n,method="historical receipt; no rerun",status="HISTORICAL_AUDIT"))
    for file, rows in sorted(tables.items()):
        write_csv(out/"statistics"/(file+".csv"),rows)
    write_csv(out/"preflight"/"inventory.csv",inventory)
    write_csv(out/"preflight"/"discrepancy.csv",blockers)
    write_csv(out/"preflight"/"blockers.csv",blockers)
    write_csv(out/"statistics"/"split_overlap.csv",checks)
    write_csv(out/"evidence_map.csv",evidence)
    write_json(out/"summary.json",dict(status="EDA_PARTIAL" if blockers else "EDA_COMPLETE",
               training="NOT_RUN",inference="NOT_RUN",device="cpu",seed=42,
               pixel_budgets={"train":pixel_train,"other":pixel_other},assignment_budget=assign,
               checkpoints=weights,inventory=inventory,blockers=blockers,
               evidence_status_counts=dict(Counter(r["status"] for r in evidence)),
               statistics={name:len(rows) for name,rows in sorted(tables.items())}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,action="append",help="Repository-shaped read-only data root")
    parser.add_argument("--migration",type=Path,help="Directory containing the original Core/Dataset migration ZIPs")
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--local-run",type=Path,default=Path("runs/eda"))
    parser.add_argument("--pixel-train",type=int,default=2000)
    parser.add_argument("--pixel-other",type=int,default=500)
    parser.add_argument("--assignment-budget",type=int,default=700)
    parser.add_argument("--plots-only",action="store_true")
    args=parser.parse_args()
    if min(args.pixel_train,args.pixel_other,args.assignment_budget)<0:
        parser.error("Budgets must be nonnegative")
    torch.set_num_threads(1)
    repo=Path(__file__).resolve().parents[2]
    if not args.plots_only:
        run(repo,args.root or [repo],args.migration,args.output,args.local_run,
            args.pixel_train,args.pixel_other,args.assignment_budget)
    from .figures import render
    render(args.output)


if __name__ == "__main__":
    main()
