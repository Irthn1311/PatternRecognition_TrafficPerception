"""TPNet Target Assignment Variants: T0, T1, T2, T2b, T3.

- T0: Nearest valid P2 center, single-positive, deterministic collision handling.
- T1: Scale-aware P2-P5 level selection (d=sqrt(w*h)), nearest valid center, single-positive.
- T2: Short-side-aware P2-P5 (step finer while min(w,h)/stride < 2), nearest valid center, single-positive.
- T2b: T2 level selection + coverage-first exact max-cardinality min-cost bipartite matching (k=1).
- T3: T2 level selection + coverage-first exact bipartite matching + greedy multi-positive expansion (k<=k_max).

No two distinct GT boxes are ever assigned to the same (level, y, x) location, even across different classes.
"""
from collections import defaultdict, deque
from dataclasses import dataclass, field
import math

import numpy as np
from scipy.optimize import linear_sum_assignment
import torch

from project3_ml.tpnet.config import STRIDES
from project3_ml.tpnet.geometry import LetterboxInfo, encode_boxes, valid_center_mask

VALID_VARIANTS = ("T0", "T1", "T2", "T2b", "T3")


@dataclass
class AssignmentStats:
    total_gt: int = 0
    matched_gt: int = 0
    unmatched_gt: int = 0
    collisions: int = 0
    unresolvable_short_side: int = 0
    total_positives: int = 0
    per_level_gt: dict[int, int] = field(default_factory=lambda: {0: 0, 1: 0, 2: 0, 3: 0})
    per_level_positives: dict[int, int] = field(default_factory=lambda: {0: 0, 1: 0, 2: 0, 3: 0})

    def merge(self, other: "AssignmentStats") -> None:
        self.total_gt += other.total_gt
        self.matched_gt += other.matched_gt
        self.unmatched_gt += other.unmatched_gt
        self.collisions += other.collisions
        self.unresolvable_short_side += other.unresolvable_short_side
        self.total_positives += other.total_positives
        for k in (0, 1, 2, 3):
            self.per_level_gt[k] += other.per_level_gt[k]
            self.per_level_positives[k] += other.per_level_positives[k]

    def summary(self) -> dict:
        return {
            "total_gt": self.total_gt,
            "matched_gt": self.matched_gt,
            "unmatched_gt": self.unmatched_gt,
            "coverage_rate": (self.matched_gt / self.total_gt) if self.total_gt else 1.0,
            "collision_rate": (self.collisions / self.total_gt) if self.total_gt else 0.0,
            "collisions": self.collisions,
            "unresolvable_short_side": self.unresolvable_short_side,
            "total_positives": self.total_positives,
            "avg_positives_per_matched_gt": (self.total_positives / self.matched_gt) if self.matched_gt else 0.0,
            "per_level_gt": dict(self.per_level_gt),
            "per_level_positives": dict(self.per_level_positives),
        }


@dataclass
class LevelTargets:
    """Sparse positive targets for one image on one pyramid level."""
    pos_y: torch.Tensor       # (P,) int64
    pos_x: torch.Tensor       # (P,) int64
    pos_cls: torch.Tensor     # (P,) int64
    pos_box: torch.Tensor     # (P, 4) float32 letterbox xyxy
    pos_delta: torch.Tensor   # (P, 4) float32 encoded (dx, dy, tw, th)
    pos_weight: torch.Tensor  # (P,) float32 = 1.0 / n_g
    pos_gt_idx: torch.Tensor  # (P,) int64


def select_level(w: float, h: float, variant: str) -> tuple[int, bool]:
    """Return (level_idx in {0,1,2,3}, unresolvable_short_side)."""
    if variant == "T0":
        return 0, (min(w, h) / STRIDES[0] < 2.0)
    d = math.sqrt(max(w * h, 1e-6))
    if d < 32.0:
        lvl = 0
    elif d < 64.0:
        lvl = 1
    elif d < 128.0:
        lvl = 2
    else:
        lvl = 3
    if variant == "T1":
        return lvl, (min(w, h) / STRIDES[lvl] < 2.0)
    # T2, T2b, T3: short-side-aware step finer
    short_side = min(w, h)
    while lvl > 0 and (short_side / STRIDES[lvl]) < 2.0:
        lvl -= 1
    unresolvable = (short_side / STRIDES[lvl]) < 2.0
    return lvl, unresolvable


def _nearest_valid_cell(cx: float, cy: float, stride: int, valid_np: np.ndarray) -> tuple[int, int, float] | None:
    """Find nearest valid grid center (y, x) to (cx, cy) and its normalized squared distance."""
    h, w = valid_np.shape
    j0 = int(round(cx / stride - 0.5))
    i0 = int(round(cy / stride - 0.5))
    j0 = max(0, min(w - 1, j0))
    i0 = max(0, min(h - 1, i0))
    if valid_np[i0, j0]:
        qx = (j0 + 0.5) * stride
        qy = (i0 + 0.5) * stride
        dist2 = ((cx - qx) / stride) ** 2 + ((cy - qy) / stride) ** 2
        return i0, j0, dist2
    # Fallback: search valid cells (only happens if box center is on padding border)
    ys, xs = np.nonzero(valid_np)
    if len(ys) == 0:
        return None
    qxs = (xs + 0.5) * stride
    qys = (ys + 0.5) * stride
    d2 = ((cx - qxs) / stride) ** 2 + ((cy - qys) / stride) ** 2
    best = int(np.argmin(d2))
    return int(ys[best]), int(xs[best]), float(d2[best])


def _candidate_cells(
    cx: float,
    cy: float,
    stride: int,
    valid_np: np.ndarray,
    radius: float = 1.75,
) -> list[tuple[int, int, float]]:
    """Generate valid 3x3 neighborhood cells within normalized radius (in grid units)."""
    h, w = valid_np.shape
    j0 = int(round(cx / stride - 0.5))
    i0 = int(round(cy / stride - 0.5))
    r2 = radius * radius
    cands = []
    for di in (-1, 0, 1):
        ii = i0 + di
        if ii < 0 or ii >= h:
            continue
        for dj in (-1, 0, 1):
            jj = j0 + dj
            if jj < 0 or jj >= w or not valid_np[ii, jj]:
                continue
            qx = (jj + 0.5) * stride
            qy = (ii + 0.5) * stride
            dist2 = ((cx - qx) / stride) ** 2 + ((cy - qy) / stride) ** 2
            if dist2 <= r2:
                cands.append((ii, jj, dist2))
    if not cands:
        nearest = _nearest_valid_cell(cx, cy, stride, valid_np)
        if nearest is not None:
            cands.append(nearest)
    cands.sort(key=lambda item: (item[2], item[0], item[1]))
    return cands


def _exact_coverage_matching(
    gt_indices: list[int],
    gt_candidates: dict[int, list[tuple[int, int, float]]],
) -> dict[int, tuple[int, int, float]]:
    """Component-wise exact max-cardinality, min-total-dist2 bipartite matching.

    Uses scipy.optimize.linear_sum_assignment with explicit dummy unmatched columns whose cost
    strictly dominates all possible valid cost sums, guaranteeing maximum cardinality first,
    then minimum total normalized squared center distance with deterministic tie-breaking.
    """
    if not gt_indices:
        return {}

    # Build adjacency between GTs and candidate locations
    loc_to_gts: dict[tuple[int, int], list[int]] = defaultdict(list)
    gt_to_locs: dict[int, dict[tuple[int, int], float]] = {}
    for g in gt_indices:
        loc_map = {}
        for y, x, d2 in gt_candidates[g]:
            loc_map[(y, x)] = d2
            loc_to_gts[(y, x)].append(g)
        gt_to_locs[g] = loc_map

    # Connected components over GTs
    visited_g = set()
    matched: dict[int, tuple[int, int, float]] = {}

    for start_g in gt_indices:
        if start_g in visited_g:
            continue
        comp_g = []
        comp_locs_set = set()
        q = deque([start_g])
        visited_g.add(start_g)
        while q:
            cur = q.popleft()
            comp_g.append(cur)
            for loc in gt_to_locs[cur]:
                if loc not in comp_locs_set:
                    comp_locs_set.add(loc)
                    for nb in loc_to_gts[loc]:
                        if nb not in visited_g:
                            visited_g.add(nb)
                            q.append(nb)

        comp_g.sort()
        comp_locs = sorted(comp_locs_set)
        n_g = len(comp_g)
        n_u = len(comp_locs)
        if n_u == 0:
            continue

        # Fast path for single GT in component
        if n_g == 1:
            g = comp_g[0]
            best_loc = min(gt_to_locs[g].items(), key=lambda kv: (kv[1], kv[0][0], kv[0][1]))
            matched[g] = (best_loc[0][0], best_loc[0][1], best_loc[1])
            continue

        # Cost matrix: n_g rows x (n_u real locations + n_g dummy unmatched slots)
        # Valid dist2 <= 10.0; dummy cost = 1e4 * (n_g + 1) strictly dominates any sum of valid costs.
        dummy_cost = 1e4 * (n_g + 1)
        invalid_cost = 1e8 * (n_g + 1)
        cost = np.full((n_g, n_u + n_g), invalid_cost, dtype=np.float64)
        loc_index = {loc: idx for idx, loc in enumerate(comp_locs)}
        for r, g in enumerate(comp_g):
            for loc, d2 in gt_to_locs[g].items():
                c = loc_index[loc]
                # Tiny deterministic tie-breaker preserving cost ordering
                cost[r, c] = d2 + r * 1e-9 + c * 1e-12
            # Dummy slot r for unmatched GT
            cost[r, n_u + r] = dummy_cost + r * 1e-9

        row_ind, col_ind = linear_sum_assignment(cost)
        for r, c in zip(row_ind, col_ind):
            if c < n_u:
                g = comp_g[r]
                loc = comp_locs[c]
                matched[g] = (loc[0], loc[1], gt_to_locs[g][loc])

    return matched


def assign_image_targets(
    boxes_lb: torch.Tensor,
    labels: torch.Tensor,
    info: LetterboxInfo,
    level_shapes: dict[int, tuple[int, int]],
    variant: str = "T3",
    k_max: int = 3,
    radius: float = 1.75,
) -> tuple[dict[int, LevelTargets], AssignmentStats]:
    """Assign GT boxes (letterbox xyxy) to pyramid grid locations for one image."""
    if variant not in VALID_VARIANTS:
        raise ValueError(f"Unknown assignment variant {variant}; expected one of {VALID_VARIANTS}")

    stats = AssignmentStats()
    boxes_np = boxes_lb.detach().cpu().numpy().astype(np.float64)
    labels_np = labels.detach().cpu().numpy().astype(np.int64)
    n_gt = len(boxes_np)
    stats.total_gt = n_gt

    # Precompute valid center masks per active level
    valid_masks = {
        lvl: valid_center_mask(h, w, STRIDES[lvl], info).numpy()
        for lvl, (h, w) in level_shapes.items()
    }

    # Group GTs by selected level
    level_gts: dict[int, list[int]] = defaultdict(list)
    for g in range(n_gt):
        x1, y1, x2, y2 = boxes_np[g]
        w = max(x2 - x1, 1e-4)
        h = max(y2 - y1, 1e-4)
        lvl, unresolvable = select_level(w, h, variant)
        if lvl not in level_shapes:
            lvl = min(level_shapes.keys())
        level_gts[lvl].append(g)
        stats.per_level_gt[lvl] += 1
        if unresolvable:
            stats.unresolvable_short_side += 1

    targets_by_level: dict[int, LevelTargets] = {}

    for lvl, (fh, fw) in level_shapes.items():
        stride = STRIDES[lvl]
        valid_np = valid_masks[lvl]
        gts = level_gts.get(lvl, [])
        # Mapping gt_idx -> list[(y, x)]
        gt_assigned: dict[int, list[tuple[int, int]]] = defaultdict(list)

        if variant in ("T0", "T1", "T2"):
            # Single-positive nearest center with deterministic collision resolution
            cell_owner: dict[tuple[int, int], tuple[float, float, int]] = {}
            for g in gts:
                x1, y1, x2, y2 = boxes_np[g]
                cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
                area = max((x2 - x1) * (y2 - y1), 1e-6)
                nearest = _nearest_valid_cell(cx, cy, stride, valid_np)
                if nearest is None:
                    stats.unmatched_gt += 1
                    continue
                y, x, d2 = nearest
                key = (d2, area, g)
                if (y, x) not in cell_owner:
                    cell_owner[(y, x)] = key
                else:
                    stats.collisions += 1
                    stats.unmatched_gt += 1
                    if key < cell_owner[(y, x)]:
                        cell_owner[(y, x)] = key
            for (y, x), (_, _, g) in cell_owner.items():
                gt_assigned[g].append((y, x))
        else:
            # T2b (k=1) or T3 (k<=k_max): coverage-first exact bipartite matching + optional multi-positive
            effective_k = 1 if variant == "T2b" else max(1, int(k_max))
            gt_cands: dict[int, list[tuple[int, int, float]]] = {}
            for g in gts:
                x1, y1, x2, y2 = boxes_np[g]
                cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
                gt_cands[g] = _candidate_cells(cx, cy, stride, valid_np, radius=radius)

            # Count naive nearest-cell collisions for diagnostic comparison
            naive_cells = set()
            for g in gts:
                if gt_cands[g]:
                    c0 = (gt_cands[g][0][0], gt_cands[g][0][1])
                    if c0 in naive_cells:
                        stats.collisions += 1
                    naive_cells.add(c0)

            phase1 = _exact_coverage_matching(gts, gt_cands)
            occupied: set[tuple[int, int]] = set()
            for g, (y, x, _) in phase1.items():
                gt_assigned[g].append((y, x))
                occupied.add((y, x))
            stats.unmatched_gt += (len(gts) - len(phase1))

            # Phase 2: greedy multi-positive expansion from remaining free candidates
            if effective_k > 1 and phase1:
                extra_pool = []
                for g in sorted(phase1.keys()):
                    for y, x, d2 in gt_cands[g]:
                        if (y, x) not in occupied:
                            extra_pool.append((d2, g, y, x))
                extra_pool.sort(key=lambda item: (item[0], item[1], item[2], item[3]))
                for _, g, y, x in extra_pool:
                    if (y, x) in occupied:
                        continue
                    if len(gt_assigned[g]) >= effective_k:
                        continue
                    gt_assigned[g].append((y, x))
                    occupied.add((y, x))

        # Pack level targets
        pos_y, pos_x, pos_cls, pos_box, pos_weight, pos_gt_idx = [], [], [], [], [], []
        for g in sorted(gt_assigned.keys()):
            locs = gt_assigned[g]
            if not locs:
                continue
            stats.matched_gt += 1
            n_pos = len(locs)
            w_g = 1.0 / float(n_pos)
            stats.total_positives += n_pos
            stats.per_level_positives[lvl] += n_pos
            for y, x in locs:
                pos_y.append(y)
                pos_x.append(x)
                pos_cls.append(int(labels_np[g]))
                pos_box.append(boxes_np[g])
                pos_weight.append(w_g)
                pos_gt_idx.append(g)

        if pos_y:
            py_t = torch.tensor(pos_y, dtype=torch.int64)
            px_t = torch.tensor(pos_x, dtype=torch.int64)
            pbox_t = torch.tensor(np.asarray(pos_box, dtype=np.float32), dtype=torch.float32)
            qx = (px_t.float() + 0.5) * float(stride)
            qy = (py_t.float() + 0.5) * float(stride)
            pdelta_t = encode_boxes(pbox_t, qx, qy, stride)
            targets_by_level[lvl] = LevelTargets(
                pos_y=py_t,
                pos_x=px_t,
                pos_cls=torch.tensor(pos_cls, dtype=torch.int64),
                pos_box=pbox_t,
                pos_delta=pdelta_t,
                pos_weight=torch.tensor(pos_weight, dtype=torch.float32),
                pos_gt_idx=torch.tensor(pos_gt_idx, dtype=torch.int64),
            )
        else:
            targets_by_level[lvl] = LevelTargets(
                pos_y=torch.zeros((0,), dtype=torch.int64),
                pos_x=torch.zeros((0,), dtype=torch.int64),
                pos_cls=torch.zeros((0,), dtype=torch.int64),
                pos_box=torch.zeros((0, 4), dtype=torch.float32),
                pos_delta=torch.zeros((0, 4), dtype=torch.float32),
                pos_weight=torch.zeros((0,), dtype=torch.float32),
                pos_gt_idx=torch.zeros((0,), dtype=torch.int64),
            )

    return targets_by_level, stats
