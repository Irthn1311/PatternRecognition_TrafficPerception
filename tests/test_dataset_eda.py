from collections import Counter

import numpy as np
import pytest
import torch

from project3_ml.eda.analysis import (
    class_rows, describe, mapped_bosch, max_neighbor_iou, rank_sample, transform, valid_boxes,
)
from project3_ml.tpnet.assign import assign_image_targets
from project3_ml.tpnet.config import STRIDES
from project3_ml.tpnet.geometry import inverse_boxes


def test_half_open_iou_and_per_image_denominators():
    boxes = np.array([[0,0,2,2],[2,0,4,2],[0,0,1,2]], dtype=float)
    np.testing.assert_array_equal(max_neighbor_iou(boxes, batch=1), [.5,0,.5])
    assert max_neighbor_iou(boxes[:0]).size == 0
    assert max_neighbor_iou(boxes[:1]).tolist() == [0.]
    rows = class_rows(Counter({"bus": 2}), ("bus","car"), "box",Counter({"bus": 1}))
    assert rows[0]["share"] == 1 and rows[0]["images_with_class"] == 1
    assert rows[1]["count"] == 0 and rows[1]["total"] == 2
    assert class_rows(Counter(), ("car",), "box")[0]["share"] is None


def test_letterbox_padding_and_direct_assignment():
    original = np.array([[10,10,12,16],[10,10,12,16]],dtype=float)
    lb, info = transform(original,(60,30),(96,96))
    assert (info.pad_left,info.pad_top,info.scale_x,info.scale_y)==(0,24,1.6,1.6)
    torch.testing.assert_close(inverse_boxes(lb,info),torch.tensor(original,dtype=torch.float32))
    classes = torch.tensor([0,2])
    levels = {i:(96//s,96//s) for i,s in enumerate(STRIDES)}
    _, nearest = assign_image_targets(lb,classes,info,levels,variant="T2")
    targets, matching = assign_image_targets(lb,classes,info,levels,variant="T3",k_max=3,radius=1.75)
    assert (nearest.total_gt,nearest.collisions,nearest.matched_gt)==(2,1,1)
    assert matching.matched_gt==2 and matching.total_positives==6
    assert sum(t.pos_weight.sum().item() for t in targets.values()) == pytest.approx(2)


def test_quality_and_bosch_mapping():
    def sample(coords, **extra):
        return {"xyxy":coords,"class":"traffic_light","label":"redleft",**extra}
    r = {"width":20,"height":10,"boxes":[sample([0,0,20,10]),sample([0,0,2,2],crowd=True),
         sample([0,0,21,10]),sample([0,0,0,2]),sample([0,0,float("inf"),2]),sample(None)]}
    kept, issues, seen = valid_boxes(r,"Bosch",("redleft",))
    assert seen and len(kept)==1
    assert (issues["crowd"],issues["out_of_bounds"],issues["invalid"],issues["unparseable"])==(1,1,2,1)
    assert mapped_bosch("redleft") == mapped_bosch("off") == "unknown"
    assert mapped_bosch("green") == "green"
    assert not valid_boxes({**r,"boxes":[]},"Bosch",("redleft",))[2]


def test_summary_and_deterministic_strata():
    assert describe([])["median"] is None
    result = describe([1,2,3,4])
    assert (result["n"],result["q1"],result["median"],result["q3"])==(4,1.75,2.5,3.25)
    rows = [dict(id=i, label=i%3) for i in range(30)]
    sample = rank_sample(rows, 12, "label")
    assert sample == rank_sample(list(reversed(rows)), 12, "label")
    assert Counter(r["label"] for r in sample) == {0:4,1:4,2:4}
    assert rank_sample(rows,0) == []
