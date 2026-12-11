"""Verify published EDA table conservation, output media and bundle checksums."""

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

from PIL import Image

from .sources import LABELS, digest
from .__main__ import write_csv


def table(path):
    with path.open(encoding="utf-8",newline="") as file:
        return list(csv.DictReader(file))


def group(rows,*columns):
    grouped=defaultdict(list)
    for r in rows:
        grouped[tuple(r[key] for key in columns)].append(r)
    return grouped


def verify(path):
    summary=json.loads((path/"summary.json").read_text(encoding="utf-8"))
    assert summary["training"] == summary["inference"] == "NOT_RUN"
    stats={name:table(path/"statistics"/(name+".csv")) for name in summary["statistics"]}
    assert {name:len(rows) for name,rows in stats.items()}==summary["statistics"]
    inv=table(path/"preflight"/"inventory.csv")
    evidence=table(path/"evidence_map.csv")
    keys=("dataset","stage","split")
    index={tuple(r[k] for k in keys):r for r in inv}
    for a,b in zip(inv,summary["inventory"],strict=True):
        assert a["sha256"]==b["sha256"]
        assert int(a["annotation_rows"])==b["annotation_rows"]
        assert int(a["pixel_read"])==b["pixel_read"]
        assert int(a["pixel_read"])<=int(a["pixel_sampled"])<=int(a["expected"])
    for rows in group(stats["class_balance"],*keys).values():
        total=sum(int(x["count"]) for x in rows)
        assert all(int(x["total"])==total for x in rows)
        if total:
            assert abs(sum(float(x["share"]) for x in rows)-1)<1e-10
    for cohort, rows in group(stats["density"],*keys).items():
        assert sum(int(x["frames"]) for x in rows)==int(index[cohort]["annotation_rows"])
        assert sum(int(x["boxes"])*int(x["frames"]) for x in rows)==int(index[cohort]["valid_boxes"])
    for cohort, rows in group(stats["heatmap"],*keys).items():
        assert len(rows)==16*16 and sum(int(x["count"]) for x in rows)==int(index[cohort]["valid_boxes"])
    for cohort, rows in group(stats["short_cdf"],*keys,"space").items():
        values=[int(x["count"]) for x in rows]
        assert values==sorted(values) and 0<=values[0]<=values[-1]<=int(index[cohort[:3]]["valid_boxes"])
    histogram=path/"statistics/geometry_histograms.csv"
    if histogram.is_file():
        for rows in group(table(histogram),*keys,"space","metric").values():
            assert sum(int(r["count"]) for r in rows)==int(rows[0]["denominator"])
    for cohort,rows in group(stats["overlap"],*keys,"unit").items():
        nums=[int(x["count"]) for x in rows]
        assert nums==sorted(nums,reverse=True) and all(0<=n<=int(r["denominator"]) for n,r in zip(nums,rows))
    for rows in group(stats["assignment"],*keys).values():
        assert len({(r["frames"],r["total_gt"]) for r in rows})==1
        for r in rows:
            gt,matched,missed,pos=map(int,(r["total_gt"],r["matched_gt"],r["unmatched_gt"],r["total_positives"]))
            assert matched+missed==gt and matched<=pos<=matched*(3 if r["variant"]=="T3" else 1)
    from collections import Counter
    assert dict(Counter(r["status"] for r in evidence))==summary["evidence_status_counts"]
    for path_png in sorted((path/"figures").glob("*.png")):
        with Image.open(path_png) as im:
            assert im.width>=1500 and im.height>=900 and im.info["dpi"][0]>=300
            im.verify()
        svg=path_png.with_suffix(".svg")
        assert "<svg" in svg.read_text(encoding="utf-8")
    count_figures=len(list((path/"figures").glob("*.png")))
    assert count_figures==len(list((path/"figures").glob("*.svg")))>0
    return dict(status="PASS",tables_checked=len(stats),evidence_rows=len(evidence),
                figures_pairs=count_figures,annotation_cohorts=len(inv))


def publish(repo, bundle=None):
    out=repo/"results/eda"
    receipt=verify(out)
    balance=table(out/"statistics/class_balance.csv")
    write_csv(out/"statistics/sign_class_names.csv",[dict(class_id=i,name=name) for i,name in enumerate(LABELS)])
    scopes=("dataset","stage","split","unit")
    imbalance=[]
    for k,rows in sorted(group(balance,*scopes).items()):
        counts=[int(r["count"]) for r in rows]
        present=[n for n in counts if n]
        imbalance.append(dict(zip(scopes,k)) | dict(
            n=sum(counts),classes=len(counts),absent=counts.count(0),
            min_positive=min(present) if present else None,max_positive=max(present) if present else None,
            max_div_min=max(present)/min(present) if present else None))
    write_csv(out/"statistics/imbalance.csv",imbalance)
    (out/"validation.json").write_text(json.dumps(receipt,indent=2)+"\n",encoding="utf-8")
    result_files=sorted(p for p in out.rglob("*") if p.is_file() and p.name!="SHA256SUMS")
    checksums=out/"SHA256SUMS"
    checksums.write_text("".join(f"{digest(p)}  {p.relative_to(out).as_posix()}\n" for p in result_files),
                         encoding="utf-8")
    for row in checksums.read_text().splitlines():
        expected, relative=row.split("  ",1)
        assert digest(out/relative)==expected
    if bundle:
        sources=sorted((repo/"project3_ml/eda").glob("*.py"))
        files=[*result_files,checksums,*sources,repo/"project3_ml/eda/README.md",
               repo/"project3_ml/notebooks/dataset_eda.ipynb",repo/"tests/test_dataset_eda.py",
               repo/"docs/EDA_REPORT.md",repo/"docs/EDA_REPORT_INTEGRATION.md"]
        temp=bundle.with_name(bundle.name+".incomplete")
        with ZipFile(temp,"w",compression=ZIP_DEFLATED,compresslevel=9) as z:
            start=(repo/"project3_ml/eda/README.md").read_text(encoding="utf-8")
            z.writestr("README_READ_FIRST.md",start.replace("](../../","]("))
            for p in files:
                z.write(p,p.relative_to(repo).as_posix())
        with ZipFile(temp) as z:
            assert z.testzip() is None and len(z.namelist())==len(files)+1
        if temp.stat().st_size>20_000_000:
            raise ValueError("Bundle exceeds the authorized size target")
        temp.replace(bundle)
        print(f"{bundle.name}: {len(files)+1} files, {bundle.stat().st_size} bytes, SHA-256 {digest(bundle)}")
    print(receipt)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle",type=Path)
    args=parser.parse_args()
    publish(Path(__file__).resolve().parents[2],args.bundle)
