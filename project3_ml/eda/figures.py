"""Render publication figures from aggregate CSVs, without reading any images."""

import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({"font.family":"DejaVu Sans","font.size":9,"svg.hashsalt":"trafficperception-eda",
                     "svg.fonttype":"path","axes.spines.top":False,"axes.spines.right":False})
INK = ("#f4f4f4", "#c3c3c3", "#838383", "#383838", "#ffffff")
HATCH = ("///","\\\\","xx","..","++")


def read(path):
    with path.open(encoding="utf-8",newline="") as file:
        return list(csv.DictReader(file))


def pick(rows, **keys):
    return [r for r in rows if all(r[k]==v for k,v in keys.items())]


def bars(ax, sets, labels, y="Số mẫu", log=False):
    x=np.arange(len(labels)); width=.8/len(sets)
    for i,(title,rows) in enumerate(sets.items()):
        data={r["label"]:int(r["count"]) for r in rows}
        ax.bar(x+(i-(len(sets)-1)/2)*width,[data.get(l,0) for l in labels],width,label=title,
               color=INK[i%5],edgecolor="#222222",linewidth=.5,hatch=HATCH[i%5])
    ax.set_xticks(x,labels,rotation=90 if len(labels)>20 else 30,ha="center" if len(labels)>20 else "right")
    ax.set_ylabel(y)
    if log:
        ax.set_yscale("symlog",linthresh=1)
    ax.legend(frameon=False,fontsize=8)


def render(out):
    figures=out/"figures"
    figures.mkdir(parents=True,exist_ok=True)
    tables={p.stem:read(p) for p in (out/"statistics").glob("*.csv")}
    cls=tables["class_balance"]

    def save(fig,name,title,caption):
        fig.suptitle(title,fontsize=14,fontweight="bold")
        fig.text(.02,.018,caption,fontsize=8)
        fig.tight_layout(rect=(0,.065,1,.93))
        fig.savefig(figures/(name+".png"),dpi=330,metadata={"Software":"TrafficPerception EDA"})
        svg=figures/(name+".svg")
        fig.savefig(svg,metadata={"Date":None})
        svg.write_bytes(b"\n".join(line.rstrip() for line in svg.read_bytes().splitlines())+b"\n")
        plt.close(fig)

    for name,dataset,stage,y in [("01_gtsrb","GTSRB","locked","Số ROI"),
                                ("02_gtsdb","GTSDB","locked","Số box biển báo")]:
        groups={s:pick(cls,dataset=dataset,stage=stage,split=s) for s in ("train","val","dev","test","confirmation")}
        groups={k:v for k,v in groups.items() if v}
        if not groups:
            continue
        fig,ax=plt.subplots(figsize=(12,4))
        bars(ax,groups,[str(k) for k in range(43)],y)
        ax.set_xlabel("ID lớp biển báo")
        save(fig,name,f"{dataset} | Phân bố theo lớp và tập dữ liệu",
             "Nguồn: annotation lịch sử đã đối chiếu. " + " · ".join(f"{s}: n={rs[0]['total']}" for s,rs in groups.items()))

    fig,ax=plt.subplots(figsize=(9,4.5))
    co={title:pick(cls,dataset="COCO",stage=s,split="train")
        for title,s in (("12.000 giữ lại","retained_12k"),("17.400 bổ sung","added_17400"),
                        ("29.400 tổng","locked_receipt"))}
    bars(ax,co,[r["label"] for r in co["29.400 tổng"]],"Số box",log=True)
    save(fig,"03_coco","COCO 2017 | Thành phần sáu lớp",
         "Nguồn: audit lịch sử. 12.000 ảnh giữ lại + 17.400 ảnh bổ sung = 29.400 ảnh; n = 204.517 box toàn tập.")

    fig,aa=plt.subplots(1,2,figsize=(12,5))
    raw={s:pick(cls,dataset="Bosch",stage="locked_receipt",split=s) for s in ("train","dev")}
    bars(aa[0],raw,sorted({r["label"] for group in raw.values() for r in group}),"Số box",log=True)
    aa[0].set_title("Nhãn raw")
    mapped={s:pick(tables["bosch_mapping"],dataset="Bosch",stage="locked_receipt",split=s) for s in raw}
    bars(aa[1],mapped,["red","yellow","green","unknown"],"Số box")
    aa[1].set_title("Nhãn cho LightCNN")
    save(fig,"04_bosch","Bosch | Trạng thái đèn",
         "Nguồn: audit lịch sử của 2.070 train và 732 dev, lần lượt 7.060 và 1.537 box.")

    fig,ax=plt.subplots(figsize=(9,4.5))
    carla={s:pick(cls,dataset="CARLA",stage="deduplicated",split=s) for s in ("train","val","test")}
    bars(ax,carla,[r["label"] for r in carla["train"]],"Số ROI")
    save(fig,"05_carla","CARLA Traffic Light | Phân bố ROI",
         "Nguồn: manifest sau lọc trùng. Train 12.786, validation 2.396, test 2.961 ROI.")

    selected={"GTSDB":("locked","train"),"COCO":("historical_m2r","dev"),"Bosch":("historical_m2r","train")}
    fig,axes=plt.subplots(1,3,figsize=(12,4),sharey=True)
    for (dataset,(stage,split)),ax in zip(selected.items(),axes):
        group=pick(tables["short_cdf"],dataset=dataset,stage=stage,split=split)
        for space,linestyle in [("original","-"),("letterbox","--")]:
            data=[r for r in group if r["space"]==space and int(r["denominator"])]
            if data:
                ax.plot([float(r["edge_px"]) for r in data],[int(r["count"])/int(r["denominator"]) for r in data],
                        color="black",ls=linestyle,label=f"{space} (n={data[0]['denominator']})")
        ax.set_title(f"{dataset} · {split}"); ax.set_xscale("log"); ax.set_xlabel("Cạnh ngắn (px)")
        ax.set_xlim(.9,1100); ax.legend(frameon=False,fontsize=8)
    axes[0].set_ylabel("Tỷ lệ box tích lũy")
    save(fig,"06_short_side","Cạnh ngắn bounding box trước và sau letterbox",
         "GTSDB: tập khóa. COCO và Bosch: cohort lịch sử. Bosch dùng toàn khung ở đây.")

    fig,axes=plt.subplots(2,3,figsize=(11,7))
    for (dataset,(stage,split)), top,bottom in zip(selected.items(),axes[0],axes[1]):
        base=dict(dataset=dataset,stage=stage,split=split)
        heat=pick(tables["heatmap"],**base)
        if not heat:
            continue
        values=np.array([int(r["count"]) for r in heat]).reshape(16,16)
        image=top.imshow(100*values/values.sum(),extent=(0,1,1,0),cmap="Greys")
        fig.colorbar(image,ax=top,fraction=.047,label="% box / ô")
        top.set_title(f"{dataset} · {split} (n={values.sum()} box)")
        top.set_xlabel("x/W"); top.set_ylabel("y/H")
        overlap=pick(tables["overlap"],**base,unit="frame")
        bottom.bar(["IoU > 0","IoU ≥ 0,1","IoU ≥ 0,5"],
                   [100*int(r["count"])/int(r["denominator"]) for r in overlap],
                   color=INK[1],edgecolor="black",hatch=HATCH[0])
        bottom.set_ylabel(f"% ảnh (n={overlap[0]['denominator']})")
    save(fig,"07_centers_overlap","Vị trí tâm và ảnh có đối tượng chồng lấp",
         "Tâm chuẩn hóa theo chiều khung gốc. Mỗi ảnh được tính tối đa một lần tại một ngưỡng IoU.")

    fig,axes=plt.subplots(1,3,figsize=(12,4))
    for (dataset,(stage,split)),ax in zip(selected.items(),axes):
        density=pick(tables["density"],dataset=dataset,stage=stage,split=split)
        if density:
            bins=["0","1","2–4","5–9","≥10"]; counts=np.zeros(5,dtype=int)
            for r in density:
                n=int(r["boxes"])
                i=0 if n==0 else 1 if n==1 else 2 if n<5 else 3 if n<10 else 4
                counts[i]+=int(r["frames"])
            ax.bar(bins,100*counts/counts.sum(),color=INK[1],edgecolor="black",hatch=HATCH[2])
            ax.set_title(f"{dataset} (n={counts.sum()} ảnh)")
            ax.set_xlabel("Số box hợp lệ mỗi ảnh")
            ax.set_ylabel("% ảnh")
    save(fig,"08_density","Mật độ đối tượng","Nguồn: annotation GTSDB khóa, COCO dev lịch sử và Bosch train lịch sử.")

    fig,axes=plt.subplots(1,3,figsize=(12,4))
    for (dataset,(stage,split)),ax in zip(selected.items(),axes):
        data=pick(tables["assignment"],dataset=dataset,stage=stage,split=split)
        if data and data[0]["coverage_rate"]:
            count=[int(r["unmatched_gt"]) for r in data]
            columns=ax.bar([r["variant"] for r in data],count,
                           color=INK[1],edgecolor="black",hatch=HATCH[0])
            ax.bar_label(columns,padding=2)
            ax.set_ylim(0,max(count)+1); ax.set_ylabel("Số GT chưa được gán")
            ax.set_title(f"{dataset} · {data[0]['frames']} ảnh, {data[0]['total_gt']} GT")
    save(fig,"09_assignment","So sánh số hộp chưa được gán trên CPU",
         "TPNet: mỗi biến thể dùng cùng ảnh và input. Bosch ở cấu hình toàn khung. Kết quả là coverage hình học.")

    fig,axes=plt.subplots(1,3,figsize=(12,4))
    for metric,ax,title in zip(("luma_mean","luma_sd","blur_laplacian_var"),axes,
                               ("Luma Y trung bình","Độ lệch chuẩn Y","Phương sai Laplacian")):
        entries=[]
        for dataset,stage,kind in (("Bosch","historical_m2r","gt_roi"),("CARLA","deduplicated","roi")):
            entries.extend(pick(tables["pixels"],dataset=dataset,stage=stage,split="train",kind=kind,
                                label="all",metric=metric))
        for y,r in enumerate(entries):
            low,mid,high=[float(r[k]) for k in ("q1","median","q3")]
            ax.errorbar(mid,y,xerr=[[mid-low],[high-mid]],fmt="o",color="black",capsize=4)
        ax.set_yticks(range(len(entries)),[f"{r['dataset']}\n(n={r['n']} ROI)" for r in entries])
        ax.set_title(title); ax.set_ylim(-.65,max(.65,len(entries)-.35))
    save(fig,"10_light_roi","ROI đèn thật và dữ liệu CARLA | Trung vị và IQR",
         "Bosch: crop GT trên train lịch sử. CARLA: crop train gồm cả unknown và nền. Laplacian: bilinear 32×64.")
