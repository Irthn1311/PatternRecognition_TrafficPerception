"""Inventory split support and verify frozen baseline development provenance."""
from collections import Counter
from itertools import combinations

from project3_ml.gtsrb import sha256
from project3_ml.m1.data import read_json, write_json
from project3_ml.m2r.data import CACHE, LOCAL_PLAN, M2_CACHE, PLAN, RESULTS, box_size, selected_rows
from project3_ml.m2r.metrics import width_bin


def audit():
    raw=read_json(LOCAL_PLAN)
    plan=read_json(PLAN)
    assert sha256(LOCAL_PLAN)==plan["local_annotations_sha256"]
    cohorts={}
    selected = {key: selected_rows(key, raw) for key in raw}
    verified = {}
    for key,reserved in raw.items():
        assert [row["id"] for row in reserved]==plan["cohorts"][key]
        rows = selected[key]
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
            verified[key] = {r["sha256"] for r in acquired}
            receipt.update(local_sha256=sha256(materialized),pixel_duplicate_members=len(acquired)-len(
                {r["sha256"] for r in acquired}),materialized_frames=len(acquired))
        cohorts[key]=receipt
    checks = {}
    for source in ("gtsdb", "coco", "bosch"):
        source_rows = {key: values for key, values in selected.items() if key.startswith(source+"_")}
        held_out = source_rows[source+"_confirmation"]
        former = set(plan["sources"][source]["excluded_old"])
        assert not former & {r["id"] for r in held_out}
        row_checks = {"previously_used_excluded": len(former), "cross_split_exact_sha256_matches": {}}
        confirmation_key = source+"_confirmation"
        if confirmation_key in verified:
            old_rows = read_json(M2_CACHE/f"{source}_manifest.json")
            if source == "bosch":
                old_hashes = {row["sha256"] for row in old_rows["images"] if row["index"] in former}
            else:
                old_hashes = {row["sha256"] for row in old_rows if row["id"] in former}
            overlaps = old_hashes & verified[confirmation_key]
            if overlaps:
                raise ValueError(f"{source} confirmation duplicates an archived M2 image byte for byte")
            row_checks["confirmation_exact_sha256_overlap_with_M2"] = len(overlaps)
        for a, b in combinations(source_rows, 2):
            ids_a = {(r["source"], r["id"]) for r in source_rows[a]}
            ids_b = {(r["source"], r["id"]) for r in source_rows[b]}
            assert not ids_a & ids_b
            if a in verified and b in verified:
                row_checks["cross_split_exact_sha256_matches"][a+"__"+b] = len(verified[a] & verified[b])
        if source == "bosch":
            bound = plan["sources"][source]["adjacency_buffer_frames"]
            closest = min(abs(r["id"]-old) for r in held_out for old in former)
            assert closest > bound
            row_checks["closest_confirmation_to_m2_id"] = closest
        checks[source] = row_checks
    write_json(RESULTS/"data_audit.json",{"cohorts":cohorts,"cohort_sha256":sha256(PLAN),"checks":checks,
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
