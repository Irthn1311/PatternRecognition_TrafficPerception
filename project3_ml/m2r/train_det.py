"""Bounded detector experiments on development data only."""
import argparse
import math
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw
from torch.nn import functional as F

from perception_core.detectors import MOBILE_INIT, STRIDE, CenterSign, sign_inputs, iou
from perception_core.refinement_models import CenterDetector, center_proposals, resize_image, tile_geometry
from project3_ml.gtsrb import sha256
from project3_ml.m1.data import write_json
from project3_ml.m1.train import resources, save_torch, seed_everything
from project3_ml.m2.det_metrics import coco_ap, match, tune_thresholds
from project3_ml.m2r.data import CACHE, RESULTS, RUNS, rows

OPTIONS = {"r2a": ((640, 384), "gtsdb", "traffic_sign", False, 16),
           "r2b": ((960, 576), "gtsdb", "traffic_sign", False, 18),
           "r3a": ((704, 704), "bosch", "traffic_light", True, 12)}


def box_targets(boxes, mapping, size):
    width, height = size
    heatmap = np.zeros((height // STRIDE, width // STRIDE), np.float32)
    objects = {}
    collision = 0
    for box in boxes:
        a, b, c, d = mapping.forward(box)
        w, h = (c - a) / STRIDE, (d - b) / STRIDE
        x, y = (a + c) / (2 * STRIDE), (b + d) / (2 * STRIDE)
        col, line = int(x), int(y)
        if (line, col) in objects:
            collision += 1
            continue
        sigma = min(3., max(.7, math.sqrt(w * h) / 4))
        r = math.ceil(3 * sigma)
        ys = np.arange(max(0, line-r), min(heatmap.shape[0], line+r+1))
        xs = np.arange(max(0, col-r), min(heatmap.shape[1], col+r+1))
        g = np.exp(-((ys[:, None]-line)**2 + (xs-col)**2) / (2*sigma**2))
        patch = np.ix_(ys, xs)
        heatmap[patch] = np.maximum(heatmap[patch], g)
        objects[(line, col)] = (math.log(w), math.log(h), x-col, y-line)
    return heatmap, objects, collision


def make_examples(source_rows, size, tiles, group):
    target = CACHE / "detector_cache" / group
    target.mkdir(parents=True, exist_ok=True)
    receipts = Counter()
    examples = []
    preview = Image.new("RGB", (800, 480))
    for row in source_rows:
        if tiles and not row["boxes"]:
            receipts["source_without_boxes_excluded"] += 1
            continue
        with Image.open(row["file"]) as source:
            image = source.convert("RGB")
        windows = tile_geometry(image.size) if tiles else [(0, 0, *image.size)]
        for k, (x, y, xx, yy) in enumerate(windows):
            boxes = []
            for gt in row["boxes"]:
                a,b,c,d = gt["xyxy"]
                bounds = (max(a,x)-x,max(b,y)-y,min(c,xx)-x,min(d,yy)-y)
                if bounds[2] <= bounds[0] or bounds[3] <= bounds[1]:
                    continue
                area = (bounds[2]-bounds[0])*(bounds[3]-bounds[1]) / ((c-a)*(d-b))
                if area < .65:
                    receipts["seam_partial_excluded_boxes"] += 1
                    continue
                boxes.append(bounds)
            resized, mapping = resize_image(image.crop((x, y, xx, yy)), size)
            heat, centers, collisions = box_targets(boxes, mapping, size)
            receipts["center_collisions"] += collisions
            receipts["positive_boxes"] += len(centers)
            receipts["negative_examples"] += not centers
            for box in boxes:
                a,b,c,d = mapping.forward(box)
                receipts["input_min_side_lt4"] += min(c-a,d-b)<4
            if boxes and len(examples) < 4:
                marked = resized.copy()
                draw = ImageDraw.Draw(marked)
                for box in boxes:
                    draw.rectangle(mapping.forward(box), outline="#2fffad", width=2)
                marked.thumbnail((400,240))
                preview.paste(marked,(len(examples)%2*400,len(examples)//2*240))
            f = target / f"{row['id']}-{k}.jpg"
            if not f.exists():
                resized.save(f, quality=96, subsampling=0)
            examples.append((f, heat, centers))
    preview_file = RUNS / f"{group}_targets.png"
    RUNS.mkdir(parents=True, exist_ok=True)
    preview.save(preview_file)
    return examples, dict(receipts), preview_file


def batch_data(examples, indices, device, improved):
    photos = []
    heats = []
    locations, targets = [], []
    for j, i in enumerate(indices):
        file, heat, centers = examples[i]
        with Image.open(file) as image:
            photos.append(np.array(image))
        heats.append(heat)
        for (y,x), value in centers.items():
            locations.append((j,y,x))
            targets.append(value)
    x = sign_inputs(photos, device)
    if improved:
        delta = (torch.rand(len(x),1,1,1,device=device)*2-1)*.09
        x = x*(1+delta)+delta
    return x, (torch.as_tensor(np.stack(heats),device=device),
               torch.tensor(locations, dtype=torch.long,device=device).reshape(-1,3),
               torch.tensor(targets,device=device,dtype=torch.float32).reshape(-1,4))


def loss_fn(logits, regression, labels, improved):
    heat, indices, goal = labels
    logits = logits.float()
    p = logits.sigmoid()
    peaks = heat == 1
    scale = torch.where(peaks, (1-p).square(), p.square()*(1-heat).pow(4))
    weighted = F.binary_cross_entropy_with_logits(logits, peaks.float(), reduction="none") * scale
    # Empty scenes contribute background loss with a fixed, resolution-aware scale.
    focal = weighted.sum() / max(len(indices), 4*len(heat))
    if not len(indices):
        return focal
    b,y,x = indices.unbind(1)
    values = regression[b,:,y,x].float()
    values = torch.cat([values[:,:2],values[:,2:].sigmoid()],1)
    l1 = F.smooth_l1_loss(values,goal)
    if not improved:
        return focal + 2*l1

    def bounds(data):
        half = data[:,:2].clamp(-4,6).exp()/2
        center = data[:,2:]
        return center-half,center+half

    a,b = bounds(values)
    c,d = bounds(goal)
    overlap = (torch.minimum(b,d)-torch.maximum(a,c)).clamp_min(0).prod(1)
    union = (b-a).prod(1)+(d-c).prod(1)-overlap
    outer = (torch.maximum(b,d)-torch.minimum(a,c)).prod(1)
    giou = overlap/union.clamp_min(1e-6) - (outer-union)/outer.clamp_min(1e-6)
    return focal+2*l1+(1-giou).mean()


@torch.inference_mode()
def predict(model, records, size, category, model_id, device, tiles):
    from project3_ml.m2.detection_data import read_frame

    model.eval()
    return {row["id"]: center_proposals(model, read_frame(row), size, category, model_id, device, tiles)
            for row in records}


def fit(name, device="cuda", epochs=None):
    size, source, category, tiles, default_epochs = OPTIONS[name]
    epochs = epochs or default_epochs
    model_id = f"center-{'sign' if category=='traffic_sign' else 'light'}-{name}"
    train, dev = rows(f"{source}_train"), rows(f"{source}_dev")
    examples, stats, preview = make_examples(train,size,tiles,name)
    val_subset = dev # all locked development frames
    improved = name != "r2a"
    seed_everything(2303,device)
    amp = device=="cuda"
    path = Path(f"checkpoints/m2r/{name}.pt")

    def network():
        model = CenterSign(MOBILE_INIT).to(device,memory_format=torch.channels_last)
        backbone, head = [], []
        for key, value in model.named_parameters():
            (backbone if key.startswith("stage") else head).append(value)
        opt = torch.optim.AdamW([{"params":backbone,"lr":.00025},{"params":head,"lr":.001}])
        scaler = torch.amp.GradScaler("cuda",enabled=amp,init_scale=512)
        return model,opt,scaler

    def update(model,opt,scaler,indices):
        x, labels = batch_data(examples,indices,device,improved)
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device,dtype=torch.float16,enabled=amp):
            logit,raw = model(x)
            loss = loss_fn(logit,raw,labels,improved)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        out = loss.item()
        if not math.isfinite(out):
            raise RuntimeError("Nonfinite detector loss")
        return out

    pilots = []
    for batch in (2,4) if amp else (2,):
        try:
            if amp:
                torch.cuda.reset_peak_memory_stats()
            model,opt,scaler=network()
            start=time.perf_counter()
            for i in range(3):
                update(model,opt,scaler,np.arange(batch)+i*batch)
            pilots.append({"batch":batch,"status":"PASS","seconds":time.perf_counter()-start,**resources(device)})
        except torch.cuda.OutOfMemoryError:
            pilots.append({"batch":batch,"status":"FAIL","reason":"CUDA OOM"})
        finally:
            model=opt=scaler=None
            if amp:
                torch.cuda.empty_cache()
    batch=max(p["batch"] for p in pilots if p["status"]=="PASS")
    seed_everything(2303,device)
    model,opt,scaler=network()
    schedule=torch.optim.lr_scheduler.CosineAnnealingLR(opt,epochs)
    rng=np.random.default_rng(2303)
    history=[]
    best=None
    for epoch in range(1,epochs+1):
        model.train()
        if amp:
            torch.cuda.reset_peak_memory_stats()
        start=time.perf_counter()
        order=rng.permutation(len(examples))
        losses=[update(model,opt,scaler,order[i:i+batch]) for i in range(0,len(order),batch)]
        schedule.step()
        record={"epoch":epoch,"loss":float(np.mean(losses)),"updates_attempted":len(losses)}
        if epoch>=3:
            predictions=predict(model,val_subset,size,category,model_id,device,tiles)
            ap=coco_ap(val_subset,predictions,[category])[category]
            op=match(val_subset,predictions,[category],{category:.25})[category]
            small=op["recall_by_max_side"]["16-31"]["recall"] or 0.
            record.update(ap, small_recall_at_025=small)
            criterion=(ap["ap50"],small,ap["ap50_95"])
            if best is None or criterion>best[0]:
                best=(criterion,epoch,predictions)
                save_torch(path,{"model_id":model_id,"category":category,"wh":list(size),"tiles":tiles,
                                 "epoch":epoch,"state_dict":{k:v.cpu() for k,v in model.state_dict().items()}})
        steps={int(value["step"].item()) for value in opt.state.values()}
        record.update(seconds=time.perf_counter()-start,optimizer_steps_per_state=sorted(steps),
                      grad_scale=scaler.get_scale(),**resources(device))
        history.append(record)
        print(name,record,flush=True)
        if best and epoch-best[1]>=6:
            break

    chosen=tune_thresholds(dev,best[2],[category])[category]["threshold"]
    result={"status":"PASS","name":name,"model_id":model_id,"checkpoint":path.as_posix(),"sha256":sha256(path),
            "train_images":len(train),"dev_images":len(dev),"training_examples":len(examples),
            "wh":list(size),"tiles":tiles,"batch":batch,"max_epochs":epochs,"patience":6,"seed":2303,
            "optimizer":"AdamW with cosine annealing, backbone .00025, head .001",
            "precision":"AMP FP16" if amp else "FP32","pilot":pilots,"targets":stats,
            "improved_loss":improved,"loss":"Gaussian focal, smooth L1, optional GIoU; denominator floor 4 per image",
            "recipe":"R2a horizontal full-frame, R2b higher resolution + GIoU + photometric jitter; R3a overlapping near-native tiles.",
            "initialization_sha256":sha256(MOBILE_INIT),"target_overlay":preview.as_posix(),
            "target_overlay_sha256":sha256(preview),"history":history,"best_epoch":best[1],
            "best_ap50":best[0][0],"best_ap50_95":best[0][2],"threshold":chosen}
    write_json(RESULTS/f"{name}.json",result)
    write_json(RUNS/f"{name}_development_predictions.json",best[2])


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("name",choices=tuple(OPTIONS))
    cli.add_argument("--epochs",type=int)
    cli.add_argument("--device",default="cuda",choices=("cpu","cuda"))
    args=cli.parse_args()
    fit(args.name,args.device,args.epochs)
