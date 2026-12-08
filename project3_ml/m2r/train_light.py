"""Adapt the existing LightCNN on real Bosch development data and CARLA reject retention."""
import statistics
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageFilter

from perception_core.light import LIGHT_LABELS, MODEL_ID, LightModel, roi_pixels
from project3_ml.gtsrb import sha256
from project3_ml.m1.data import read_json, write_json
from project3_ml.m1.train import resources, save_torch, seed_everything
from project3_ml.m2.evaluate import three_class
from project3_ml.m2.lights import probabilities, scores
from project3_ml.m2.lights_data import CACHE as CARLA
from project3_ml.m2r.data import CACHE, RESULTS, RUNS, rows

BASE = Path("checkpoints/m2/light.pt")


def real_crops(records, jitter=False):
    pixels, labels, tags = [], [], []
    rng = np.random.default_rng(2303)
    for row in records:
        with Image.open(row["file"]) as source:
            image = source.convert("RGB")
        for box in row["boxes"]:
            label = box["label"]
            target = LIGHT_LABELS.index(label) if label in LIGHT_LABELS[:3] else 3
            x, y, xx, yy = box["xyxy"]
            crop = image.crop((int(np.floor(x)), int(np.floor(y)), int(np.ceil(xx)), int(np.ceil(yy))))
            pixels.append(roi_pixels(crop))
            labels.append(target)
            tags.append({"id":row["id"],"state":label,"width":xx-x,"occluded":box.get("occluded",False)})
            if jitter:
                delta = rng.uniform(-.12,.12,4)*np.array([xx-x,yy-y,xx-x,yy-y])
                a,b,c,d = np.array([x,y,xx,yy])+delta
                altered=image.crop((max(0,int(np.floor(a))),max(0,int(np.floor(b))),
                                    min(image.width,int(np.ceil(c))),min(image.height,int(np.ceil(d)))))
                if rng.random()<.3:
                    altered=altered.filter(ImageFilter.GaussianBlur(.35))
                pixels.append(roi_pixels(altered))
                labels.append(target)
                tags.append(tags[-1])
    return np.asarray(pixels),np.asarray(labels,dtype=np.int64),tags


def action_stats(p,labels,threshold):
    predicted=p.argmax(1)
    known=(predicted<3)&(p.max(1)>=threshold)
    target=labels<3
    correct=known&(labels==predicted)
    return {"threshold":threshold,"n":len(labels),
            "accepted":int(known.sum()),"coverage":float(known.mean()),
            "accepted_accuracy":float(correct.sum()/known.sum()) if known.any() else None,
            "actionable_gt":int(target.sum()),"actionable_correct":int(correct.sum()),
            "actionable_recall":float(correct.sum()/target.sum()) if target.any() else None,
            "false_accept_non_actionable":int((known&~target).sum()),
            "non_actionable_gt":int((~target).sum()),
            "red_as_green":int((known&(predicted==2)&(labels==0)).sum()),
            "red_gt":int((labels==0).sum()),
            "yellow_correct":int((correct&(labels==1)).sum()),"yellow_gt":int((labels==1).sum())}


def raw_in_domain(p, labels):
    compatible = labels < 3
    compatible_report=three_class(labels[compatible],p[compatible].argmax(1))
    compatibility=[label for label in LIGHT_LABELS[:3] if compatible_report["per_class"][label]["support"]]
    compatible_report["compatible_3class_macro_f1"]=statistics.mean(
        compatible_report["per_class"][label]["f1"] for label in compatibility)
    return {"compatible_support":compatibility,"raw_compatible":compatible_report,
            "all_labeled_raw": scores(labels,p.argmax(1))}


def train(device="cuda"):
    dev=rows("bosch_dev")
    train=rows("bosch_train")
    real_x,real_y,real_tags=real_crops(train,jitter=True)
    dev_x,dev_y,dev_tags=real_crops(dev)
    del dev_tags
    if set(range(3))-set(dev_y):
        raise ValueError("Bosch dev lacks compatible state")
    train_states=dict(Counter(x["state"] for x in real_tags[::2]))
    seed_everything(2303,device)
    with np.load(CARLA/"carla_train.npz",allow_pickle=False) as src:
        indices=np.random.default_rng(2303).choice(np.flatnonzero(src["labels"]>=3),size=min(1200,len(real_y)),replace=False)
        train_x=np.concatenate([real_x,src["images"][indices]])
        train_y=np.concatenate([real_y,src["labels"][indices]])
    with np.load(CARLA/"carla_val.npz",allow_pickle=False) as val:
        carla_x,carla_y=val["images"],val["labels"]
    baseline=LightModel(BASE,device)
    baseline_real=probabilities(baseline.model,dev_x,baseline.stats,device)
    baseline_carla=probabilities(baseline.model,carla_x,baseline.stats,device)
    baseline_record=raw_in_domain(baseline_real,dev_y)|{"operating":action_stats(baseline_real,dev_y,baseline.threshold),
                                                        "carla_dev_macro_f1":scores(carla_y,baseline_carla.argmax(1))["macro_f1"]}
    weights=1/np.sqrt(np.bincount(train_y,minlength=5))
    weights=torch.tensor(weights/weights.mean(),dtype=torch.float32,device=device)
    candidates=[]
    for seed in (42,43,44):
        seed_everything(seed,device)
        if device=="cuda":
            torch.cuda.reset_peak_memory_stats()
        model=LightModel(BASE,device)
        opt=torch.optim.AdamW(model.model.parameters(),lr=.0004)
        rng=np.random.default_rng(seed)
        best=None
        history=[]
        for epoch in range(1,9):
            start=time.perf_counter()
            model.model.train()
            losses=[]
            for indices in np.array_split(rng.permutation(len(train_x)),(len(train_x)+63)//64):
                x=torch.as_tensor(train_x[indices],device=device).float().div_(255)
                delta=torch.rand((len(x),2,1,1,1),device=device)*2-1
                x=((x-.5)*(1+.12*delta[:,0])+.5+.07*delta[:,1]).clamp_(0,1)
                mean,std=(x.new_tensor(model.stats[key])[None,None,None,:] for key in ("mean","std"))
                logits=model.model(((x-mean)/std).permute(0,3,1,2))
                y=torch.as_tensor(train_y[indices],device=device,dtype=torch.long)
                loss=torch.nn.functional.cross_entropy(logits,y,weight=weights)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                losses.append(loss.detach())
            model.model.eval()
            prob=probabilities(model.model,dev_x,model.stats,device)
            val=raw_in_domain(prob,dev_y)
            f1=val["raw_compatible"]["compatible_3class_macro_f1"]
            curve=[action_stats(prob,dev_y,t) for t in (.45,.55,.65,.75,.85,.90,.95,.98)]
            safe=[item for item in curve if item["red_as_green"]==0 and item["actionable_correct"]>0
                  and item["false_accept_non_actionable"]<=.10*item["non_actionable_gt"]]
            selected=max(safe,key=lambda item:(item["actionable_correct"],item["accepted_accuracy"])) if safe else max(
                curve,key=lambda item:(-item["red_as_green"],-item["false_accept_non_actionable"],item["actionable_correct"]))
            score=(bool(safe),f1,selected["actionable_correct"])
            stats={"epoch":epoch,"loss":torch.stack(losses).mean().item(),"raw_f1":f1,
                   "operating":selected,"seconds":time.perf_counter()-start}
            if not np.isfinite(stats["loss"]):
                raise RuntimeError("Non-finite adaptation training loss")
            history.append(stats)
            if best is None or score>best[0]:
                best=(score,epoch,val,selected,curve,{key:value.detach().cpu().clone()
                                                     for key,value in model.model.state_dict().items()})
            print(f"R3b seed {seed} epoch {epoch}: {f1:.4f}",flush=True)
        _,epoch,val,op,curve,state=best
        model.model.load_state_dict(state)
        source_prob=probabilities(model.model,carla_x,model.stats,device)
        path=Path(f"checkpoints/m2r/light_seed{seed}.pt")
        save_torch(path,{"model_id":MODEL_ID,"labels":list(LIGHT_LABELS),"size_hw":[64,32],
                         "state_dict":state,"normalization":model.stats,"threshold":op["threshold"],
                         "seed":seed,"epoch":epoch,"parent_sha256":sha256(BASE)})
        candidates.append({"seed":seed,"path":path.as_posix(),"sha256":sha256(path),"best_epoch":epoch,
                           "validation":val,"operating":op,"validation_curve":curve,
                           "passes_reject_gate":best[0][0],"history":history,
                           "carla_dev_macro_f1":scores(carla_y,source_prob.argmax(1))["macro_f1"],**resources(device)})
    winner=max(candidates,key=lambda item:(item["passes_reject_gate"],
                                            item["validation"]["raw_compatible"]["compatible_3class_macro_f1"],
                                            item["operating"]["actionable_correct"],-item["seed"]))
    write_json(RESULTS/"light_adaptation.json",{
        "status":"PASS","baseline_sha256":sha256(BASE),"baseline_validation":baseline_record,
        "train_real_scenes":len(train),"val_real_scenes":len(dev),"train_states_before_jitter":train_states,
        "training_examples":len(train_y),"retained_CARLA_unknown_negative_examples":len(train_y)-len(real_y),
        "norm":"Frozen CARLA train statistics","mapping":"Red/yellow/green; off, arrows and combined states are non-actionable unknown.",
        "augmentation":"Crop boundary jitter ±12%, occasional radius .35 blur, shared brightness ±.07/contrast ±.12, no hue shift.",
        "loss":"Class-weighted CE with sqrt inverse train support. AdamW, LR .0004, batch approximately 64.",
        "candidates":candidates,"selected_seed":winner["seed"],"selected":winner["path"],
        "selected_sha256":winner["sha256"],"gate":"Zero red-as-green and <=10% non-actionable false accept before raw macro-F1."
    })


if __name__=="__main__":
    train()
