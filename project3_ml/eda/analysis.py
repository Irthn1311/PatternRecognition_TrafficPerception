"""Aggregate geometry, assignment statistics and sampled pixel measurements."""

from collections import Counter, defaultdict
from hashlib import sha256
import io
from itertools import combinations_with_replacement
import math

import numpy as np
from PIL import Image
import torch

from project3_ml.tpnet.assign import AssignmentStats, assign_image_targets, select_level
from project3_ml.tpnet.config import CLASS_TO_ID, LEVEL_NAMES, STRIDES
from project3_ml.tpnet.geometry import forward_boxes, letterbox_info_only

THRESHOLDS = (0, .1, .5)
CDF_EDGES = np.geomspace(.125, 2048, 81)
LUMA = np.array([.2126, .7152, .0722])


def describe(values):
    values = np.asarray(values, dtype=float)
    if not values.size:
        return {"n": 0, **dict.fromkeys(("min", "p05", "q1", "median", "q3", "p95", "max", "mean", "sd"))}
    names = ("min", "p05", "q1", "median", "q3", "p95", "max")
    return {"n": len(values), **dict(zip(names, np.quantile(values, [0,.05,.25,.5,.75,.95,1]).tolist())),
            "mean": float(values.mean()), "sd": float(values.std())}


def box_metrics(x, width, height):
    a, b, c, d = x.T
    w, h = c-a, d-b
    return {"width_px": w, "height_px": h, "short_px": np.minimum(w,h), "long_px": np.maximum(w,h),
            "area_px2": w*h, "sqrt_area_px": np.sqrt(w*h), "aspect": w/h,
            "area_relative": w*h/(width*height), "center_x": (a+c)/(2*width), "center_y": (b+d)/(2*height)}


def max_neighbor_iou(boxes, batch=128):
    """Chunk each per-image calculation, excluding each box's diagonal."""
    maxima = np.zeros(len(boxes))
    side = boxes[:, 2:] - boxes[:, :2]
    areas = side.prod(axis=1)
    for lo in range(0, len(boxes), batch):
        hi = min(len(boxes), lo + batch)
        left = np.maximum(boxes[lo:hi, None, :2], boxes[None, :, :2])
        right = np.minimum(boxes[lo:hi, None, 2:], boxes[None, :, 2:])
        inter = np.maximum(0, right-left).prod(axis=2)
        iou = inter / (areas[lo:hi, None] + areas - inter)
        iou[np.arange(hi-lo), np.arange(lo,hi)] = 0
        maxima[lo:hi] = iou.max(axis=1)
    return maxima


def valid_boxes(row, dataset, labels):
    skip = Counter()
    kept = []
    target_seen = False
    for box in row["boxes"]:
        cls = box.get("fine_id") if dataset == "GTSDB" else box.get("label" if dataset == "Bosch" else "class")
        if cls not in labels:
            skip["outside_ontology"] += 1
            continue
        target_seen = True
        try:
            x1, y1, x2, y2 = map(float, box["xyxy"])
        except (TypeError, ValueError, KeyError):
            skip["unparseable"] += 1
            continue
        if not all(map(math.isfinite, (x1,y1,x2,y2))) or x2 <= x1 or y2 <= y1:
            skip["invalid"] += 1
        elif not (0 <= x1 < x2 <= row["width"] and 0 <= y1 < y2 <= row["height"]):
            skip["out_of_bounds"] += 1
        elif box.get("crowd") or box.get("ignore"):
            skip["crowd" if box.get("crowd") else "ignored"] += 1
        else:
            kept.append((cls, (x1,y1,x2,y2), CLASS_TO_ID[box["class"]]))
            skip["occluded_kept"] += int(bool(box.get("occluded")))
    return kept, skip, target_seen


def rank_sample(rows, budget, stratify=None, seed=42):
    """Proportional allocation by largest remainder, hash ranks within strata."""
    if len(rows) <= budget:
        return list(rows)
    if budget <= 0:
        return []
    groups = defaultdict(list)
    for row in rows:
        groups[str(row.get(stratify, ""))].append(row)
    exact = {key: len(group)*budget/len(rows) for key, group in groups.items()}
    quota = {key: int(value) for key, value in exact.items()}
    for key in sorted(exact, key=lambda k: (quota[k]-exact[k], k))[:budget-sum(quota.values())]:
        quota[key] += 1
    return [row for key in sorted(groups) for row in sorted(
        groups[key], key=lambda r: sha256(f"{seed}:{key}:{r['id']}".encode()).digest())[:quota[key]]]


def mapped_bosch(label):
    return label if label in {"red", "yellow", "green"} else "unknown"


def class_rows(counts, labels, unit, image_counts=None):
    total = sum(counts.values())
    return [dict(label=label, name=(label if not isinstance(label, int) else None),
                 count=counts[label], total=total, share=counts[label]/total if total else None,
                 images_with_class=image_counts[label] if image_counts is not None else None,
                 unit=unit) for label in labels]


def transform(boxes, orig, resolution):
    info = letterbox_info_only(orig, resolution)
    return forward_boxes(boxes, info), info


def measure_geometry(cohort, add, assignment_budget):
    valid_count, frames_by_class, mapped, skipped, density = (Counter() for _ in range(5))
    cooccur, overlap, levels, thresholds = (Counter() for _ in range(4))
    measures = defaultdict(list)
    prepared = {}
    center = np.zeros((16,16), dtype=int)
    excluded_only = 0
    for row in cohort.rows:
        wh = row["width"], row["height"]
        for name, value in zip(("width_px", "height_px", "aspect"), (*wh, wh[0]/wh[1])):
            measures["frame", "all", name].append(value)
        valid, errors, target_seen = valid_boxes(row, cohort.dataset, cohort.labels)
        skipped.update(errors)
        excluded_only += bool(not valid and target_seen)
        labels = [v[0] for v in valid]
        valid_count.update(labels)
        frames_by_class.update(set(labels))
        cooccur.update(combinations_with_replacement(sorted(set(labels)), 2))
        density[len(valid)] += 1
        if not valid:
            continue
        if cohort.dataset == "Bosch":
            mapped.update(map(mapped_bosch, labels))
        coords = np.asarray([v[1] for v in valid], dtype=float)
        lb, info = transform(coords, wh, cohort.resolution)
        prepared[row["id"]] = lb, info, torch.tensor([v[2] for v in valid], dtype=torch.int64)
        after = lb.numpy()
        original = box_metrics(coords, *wh)
        heat, _, _ = np.histogram2d(original["center_y"], original["center_x"], bins=16, range=((0,1),(0,1)))
        center += heat.astype(int)
        for stage, summary in (("original", original), ("letterbox", box_metrics(after, *cohort.resolution))):
            for metric, values in summary.items():
                measures[stage, "all", metric].extend(values.tolist())
                for label, value in zip(labels, values):
                    measures[stage, str(label), metric].append(float(value))
            for limit in (4,8,16):
                thresholds[stage,limit] += int((summary["short_px"] < limit).sum())
        for w,h in zip(after[:,2]-after[:,0], after[:,3]-after[:,1]):
            for v in ("T1","T2"):
                lvl, unresolvable = select_level(float(w), float(h), v)
                levels[v,LEVEL_NAMES[lvl]] += 1
                levels[v,"short_below_2_strides"] += int(unresolvable)
        maxima = max_neighbor_iou(coords)
        measures["original", "all", "max_neighbor_iou"].extend(maxima.tolist())
        for t in THRESHOLDS:
            matched = maxima > 0 if t == 0 else maxima >= t
            overlap[t,"box"] += int(matched.sum())
            overlap[t,"frame"] += int(matched.any())

    measured = sum(valid_count.values())
    add("class_balance", class_rows(valid_count, cohort.labels, "box", frames_by_class))
    if mapped:
        add("bosch_mapping", class_rows(mapped, ("red","yellow","green","unknown"), "box"))
    add("density", [dict(boxes=k, frames=v) for k,v in sorted(density.items())])
    add("cooccurrence", [dict(first=a, second=b, frames=n, total_frames=len(cohort.rows))
                         for (a,b),n in sorted(cooccur.items())])
    add("overlap", [dict(threshold=t, comparison=">" if t == 0 else ">=", unit=u,
                         count=overlap[t,u], denominator=measured if u == "box" else len(cohort.rows))
                    for t in THRESHOLDS for u in ("box","frame")])
    add("geometry", [dict(space=s, label=l, metric=m, **describe(v))
                     for (s,l,m),v in sorted(measures.items())])
    add("short_thresholds", [dict(space=s, threshold=k, count=n, denominator=measured)
                             for (s,k),n in sorted(thresholds.items())])
    add("fpn", [dict(variant=v, level=l, count=n, denominator=measured)
                for (v,l),n in sorted(levels.items())])
    add("heatmap", [dict(y=i, x=j, count=int(center[i,j]), bins=16)
                    for i in range(16) for j in range(16)])
    for space in ("original","letterbox"):
        ordered = np.sort(measures[space,"all","short_px"])
        add("short_cdf", [dict(space=space, edge_px=float(edge), count=int(n), denominator=len(ordered))
                          for edge,n in zip(CDF_EDGES, np.searchsorted(ordered,CDF_EDGES,side="right"))])
    add("quality", [dict(check=k, count=v) for k,v in sorted({
        **dict.fromkeys(("outside_ontology","unparseable","invalid","out_of_bounds","ignored","crowd","occluded_kept"), 0),
        **skipped, "no_valid_box": density[0],
        "valid_negative": density[0]-excluded_only, "excluded_target_only": excluded_only}.items())])
    if cohort.split == "train" or (cohort.dataset == "COCO" and cohort.split == "dev"):
        sampled = rank_sample(cohort.rows, assignment_budget, seed=42)
        variants = {v: AssignmentStats() for v in ("T0","T1","T2","T3")}
        shapes = {i:(cohort.resolution[1]//s,cohort.resolution[0]//s) for i,s in enumerate(STRIDES)}
        for row in sampled:
            if row["id"] not in prepared:
                continue
            boxes, info, cls = prepared[row["id"]]
            # The final FastDetectionDataset rejects <=1 px before transformation.
            valid, _, _ = valid_boxes(row, cohort.dataset, cohort.labels)
            mask = [(p[2]-p[0] > 1 and p[3]-p[1] > 1) for _,p,_ in valid]
            for key, total in variants.items():
                _, stats = assign_image_targets(boxes[mask], cls[mask], info,
                                                {0: shapes[0]} if key == "T0" else shapes,
                                                variant=key, k_max=3, radius=1.75)
                total.merge(stats)
        comparison = []
        for key, total in variants.items():
            row = total.summary()
            by_gt = row.pop("per_level_gt")
            by_positive = row.pop("per_level_positives")
            add("assignment_levels", [dict(variant=key, level=LEVEL_NAMES[i], gt=by_gt[i],
                                            positives=by_positive[i]) for i in range(4)])
            if not total.total_gt:
                row["coverage_rate"] = row["collision_rate"] = None
            if not total.matched_gt:
                row["avg_positives_per_matched_gt"] = None
            comparison.append(dict(variant=key, frames=len(sampled), population_frames=len(cohort.rows), **row))
        add("assignment", comparison)
    if cohort.dataset == "Bosch":
        from project3_ml.m2f.f3_light import make_state_focused_tiles
        if cohort.split == "train":
            tiles = make_state_focused_tiles(cohort.rows, tile_size=640, overlap=.25)
            count = Counter({(str(t["id"]).split("_t")[0], tuple(t["tile_window"])):0 for t in tiles})
            for t in tiles:
                count[str(t["id"]).split("_t")[0],tuple(t["tile_window"])] += 1
            distinct = Counter()
            occurrences = []
            by_id = {str(r["id"]):r for r in cohort.rows}
            for row_id, window in count:
                x1,y1,x2,y2 = window
                for i,b in enumerate(by_id[row_id]["boxes"]):
                    a,c,d,e = b["xyxy"]
                    w,h = min(d,x2)-max(a,x1),min(e,y2)-max(c,y1)
                    if min(w,h) > 1 and w*h/((d-a)*(e-c)) >= .35:
                        distinct[row_id,i] += 1
                        occurrences.append(min(w,h))
            add("tiles", [dict(tile_rows=len(tiles), unique_windows=len(count), unique_objects=len(distinct),
                               box_window_occurrences=sum(distinct.values()),
                               objects_in_multiple_windows=sum(n>1 for n in distinct.values()),
                               policy="historical F3 rule on the stated annotation cohort")])
            add("geometry", [dict(space="tile_window_occurrence", label="all", metric="short_px",
                                  **describe(occurrences))])
    return measured


def open_pixels(locator):
    if isinstance(locator, tuple):
        archive, member = locator
        with Image.open(io.BytesIO(archive.read(member))) as im:
            return im.convert("RGB")
    with Image.open(locator) as im:
        return im.convert("RGB")


def pixel_values(image, size):
    rgb = np.asarray(image,dtype=np.float32)/255
    y = rgb[:,:,0]*LUMA[0] + rgb[:,:,1]*LUMA[1] + rgb[:,:,2]*LUMA[2]
    small = np.asarray(image.resize(size, Image.Resampling.BILINEAR), dtype=np.float32)/255
    norm = small[:,:,0]*LUMA[0] + small[:,:,1]*LUMA[1] + small[:,:,2]*LUMA[2]
    lap = norm[1:-1,:-2]+norm[1:-1,2:]+norm[:-2,1:-1]+norm[2:,1:-1]-4*norm[1:-1,1:-1]
    means = rgb.mean(axis=(0,1),dtype=np.float64)
    values = dict(width_px=image.width,height_px=image.height,aspect=image.width/image.height,
                  luma_mean=y.mean(), luma_median=np.median(y), luma_sd=y.std(),
                  dark_fraction=(y<.05).mean(), bright_fraction=(y>.95).mean(), blur_laplacian_var=lap.var(),
                  **{f"mean_{c}":v for c,v in zip("rgb",means)})
    return values, rgb.sum(axis=(0,1),dtype=np.float64), np.square(rgb).sum(axis=(0,1),dtype=np.float64), y.size


def measure_pixels(cohort, add, budget, sample_writer):
    available = [r for r in cohort.rows if r.get("pixels")]
    # Detection uses group-proportional sampling for Bosch, uniform elsewhere.
    stratify = "label" if cohort.image_unit == "ROI" else ("group" if cohort.dataset == "Bosch" else None)
    selected = rank_sample(available, budget, stratify=stratify)
    values = defaultdict(list)
    pixel_pools = defaultdict(lambda: [np.zeros(3), np.zeros(3), 0])
    counts, hashes = Counter(), Counter()
    def record(im, kind, label, size):
        stats, sums, squares, pixels = pixel_values(im,size)
        for metric, v in stats.items():
            for group in dict.fromkeys(("all",str(label))):
                values[kind,group,metric].append(v)
        pool = pixel_pools[kind]
        pool[0] += sums; pool[1] += squares; pool[2] += pixels
        counts["kind:" + kind] += 1

    for row in selected:
        try:
            im = open_pixels(row["pixels"])
            if row.get("width") and im.size != (row["width"],row["height"]):
                counts["dimension_mismatch"] += 1
                sample_writer.writerow([cohort.dataset,cohort.stage,cohort.split,row["id"],str(row.get("label","")),
                                        "dimension_mismatch"])
                continue
            if "roi" in row and not (0 <= row["roi"][0] < row["roi"][2] <= im.width and
                                     0 <= row["roi"][1] < row["roi"][3] <= im.height):
                counts["invalid_roi"] += 1
                sample_writer.writerow([cohort.dataset,cohort.stage,cohort.split,row["id"],str(row.get("label","")),
                                        "invalid_roi"])
                continue
            frame_hash = sha256(f"{im.width}x{im.height}:".encode() + im.tobytes()).hexdigest()
            hashes[frame_hash] += 1
            counts["decoded"] += 1
            if cohort.image_unit == "ROI":
                if "roi" in row:
                    im = im.crop(row["roi"])
                record(im,"roi",row["label"],(64,64) if cohort.dataset == "GTSRB" else (32,64))
            else:
                record(im,"frame","all",(160,90))
                if cohort.dataset in {"GTSDB","Bosch"}:
                    valid, _, _ = valid_boxes(row, cohort.dataset, cohort.labels)
                    for label,(x1,y1,x2,y2),_ in valid:
                        crop = im.crop((math.floor(x1),math.floor(y1),math.ceil(x2),math.ceil(y2)))
                        if cohort.dataset == "Bosch":
                            label = mapped_bosch(label)
                        record(crop,"gt_roi",label,(64,64) if cohort.dataset == "GTSDB" else (32,64))
        except (OSError,ValueError,KeyError) as error:
            counts["decode_error"] += 1
            sample_writer.writerow([cohort.dataset,cohort.stage,cohort.split,row["id"],str(row.get("label","")),
                                    type(error).__name__])
            continue
        finally:
            counts["attempted"] += 1
        sample_writer.writerow([cohort.dataset,cohort.stage,cohort.split,row["id"],str(row.get("label","")),"decoded"])
    add("pixels", [dict(kind=k,label=l,metric=m,**describe(v)) for (k,l,m),v in sorted(values.items())])
    for kind,(sums,squares,n) in sorted(pixel_pools.items()):
        for c,mean,sd in zip("rgb",sums/n,np.sqrt(np.maximum(0,squares/n-(sums/n)**2))):
            add("pixel_rgb", [dict(kind=kind,channel=c,n_pixels=n,mean=float(mean),sd=float(sd))])
    duplicates = [n for n in hashes.values() if n > 1]
    add("quality", [dict(check=k,count=v) for k,v in sorted({
        "sampled_duplicate_groups":len(duplicates), "sampled_duplicate_members":sum(duplicates),
        "sampled_duplicate_pairs":sum(math.comb(n,2) for n in duplicates),
        **dict.fromkeys(("dimension_mismatch","invalid_roi","decode_error"),0), **counts}.items())])
    return len(available), len(selected), counts["decoded"]
