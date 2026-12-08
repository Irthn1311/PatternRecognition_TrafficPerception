"""Inventory split support and verify frozen baseline development provenance."""
from collections import Counter

from project3_ml.gtsrb import sha256
from project3_ml.m1.data import read_json, write_json
from project3_ml.m2r.data import CACHE, LOCAL_PLAN, PLAN, RESULTS, box_size, selected_rows
from project3_ml.m2r.metrics import width_bin


def audit():
    raw=read_json(LOCAL_PLAN)
    plan=read_json(PLAN)
    assert sha256(LOCAL_PLAN)==plan["local_annotations_sha256"]
    cohorts={}
    for key,reserved in raw.items():
        assert [row["id"] for row in reserved]==plan["cohorts"][key]
        rows = selected_rows(key, raw)
        boxes=[box for row in rows for box in row["boxes"]]
        materialized=(CACHE/f"{key}.json")
        receipt={"frames":len(rows),"plan_frames":len(reserved),"groups":len({row["group"] for row in rows}),
                 "no_box_frames":sum(not row["boxes"] for row in rows),
                 "classes":dict(Counter(box["class"] for box in boxes)),
                 "states":dict(Counter(box["label"] for box in boxes if "label" in box)),
                 "width_bins":dict(Counter(width_bin(box_size(box)[0]) for box in boxes)),
                 "occluded":sum(box.get("occluded",False) for box in boxes),
                 "crowd":sum(box.get("crowd",False) for box in boxes)}
        if materialized.exists():
            acquired=read_json(materialized)
            assert [r["id"] for r in acquired]==[r["id"] for r in rows]
            receipt.update(local_sha256=sha256(materialized),pixel_duplicate_members=len(acquired)-len(
                {r["sha256"] for r in acquired}),materialized_frames=len(acquired))
        cohorts[key]=receipt
    write_json(RESULTS/"data_audit.json",{"cohorts":cohorts,"cohort_sha256":sha256(PLAN),
        "source_scope":{"GTSDB":"Official public benchmark; cite Houben et al.",
                        "Bosch":"Noncommercial research only; source images and annotations remain local",
                        "COCO":"CC BY 4.0 annotations; original per-image license preserved, bytes local"},
        "limits":["Disjoint IDs and contiguous blocks; no proof of independent capture on COCO/GTSDB.",
                  "Bosch test adjacency buffer creates a confirmation sample without yellow.",
                  "Pixel non-access applies to confirmation model selection; annotation-only cohort construction.",
                  "Bosch train empty frames excluded from supervised dedicated detector training."],
        "older_M2_holdout":"Archived diagnostic only, all used IDs excluded from new confirmation."})


if __name__=="__main__":
    audit()
