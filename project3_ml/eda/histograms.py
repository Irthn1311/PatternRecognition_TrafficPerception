"""Export fixed-bin image and box shape histograms from frozen annotations."""

import argparse
from collections import defaultdict
from contextlib import ExitStack
from pathlib import Path

import numpy as np

from .__main__ import write_csv
from .analysis import box_metrics, valid_boxes
from .sources import Sources


def save(repo, roots, migration, output):
    edges_px=[0,4,8,16,32,64,128,256,512,1024,2048,4096,np.inf]
    edges_aspect=[0,.25,.5,.75,1,1.25,1.5,2,3,4,np.inf]
    rows=[]
    with ExitStack() as stack:
        source=Sources(repo,roots,migration,stack)
        for cohort in [*source.gtsrb(),*source.gtsdb(),*source.detectors()]:
            hist=defaultdict(list)
            for row in cohort.rows:
                if "roi" in row:
                    x1,y1,x2,y2=row["roi"]
                    w,h=x2-x1,y2-y1
                    space="annotated_roi"
                else:
                    w,h=row["width"],row["height"]
                    space="original_frame"
                    boxes,_,_=valid_boxes(row,cohort.dataset,cohort.labels)
                    if boxes:
                        metrics=box_metrics(np.asarray([b[1] for b in boxes]),w,h)
                        for name in ("short_px","long_px","width_px","height_px","aspect","sqrt_area_px"):
                            hist["original_box",name].extend(metrics[name].tolist())
                hist[space,"width_px"].append(w)
                hist[space,"height_px"].append(h)
                hist[space,"aspect"].append(w/h)
            for (space,metric),values in sorted(hist.items()):
                edges=edges_aspect if metric=="aspect" else edges_px
                for idx,count in enumerate(np.histogram(values,bins=edges)[0]):
                    rows.append(dict(dataset=cohort.dataset,stage=cohort.stage,split=cohort.split,
                                     space=space,metric=metric,lower=edges[idx],
                                     upper=edges[idx+1] if idx<len(edges)-2 else None,
                                     count=int(count),denominator=len(values)))
    write_csv(output/"statistics"/"geometry_histograms.csv",rows)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,action="append")
    parser.add_argument("--migration",type=Path)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    repo=Path(__file__).resolve().parents[2]
    save(repo,args.root or [repo],args.migration,args.output)
