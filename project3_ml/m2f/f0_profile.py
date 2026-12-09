"""F0 Hardware-Aware Profiling Pilot on RTX 5060 Ti 16GB / i5-14600KF / 32GB RAM."""
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import time

import psutil
import torch
from torch.utils.data import DataLoader

from project3_ml.m2f.fast_dataset import FastTPNetDataset, fast_collate, worker_init_fn
from project3_ml.m2f.fast_loss import FastTPNetLoss
from project3_ml.m2f.model_f import TPNetQuality
from project3_ml.tpnet.assign import assign_image_targets
from project3_ml.tpnet.config import GENERAL_SIX, STRIDES, TPNET_M
from project3_ml.tpnet.dataset import TPNetDataset, tpnet_collate
from project3_ml.tpnet.loss import TPNetLoss
from project3_ml.tpnet.model import TPNet

RESULTS = Path("results/m2f")


def _gpu_snapshot() -> dict:
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu", "--format=csv,noheader,nounits"],
        text=True,
    ).strip().split(",")
    return {
        "gpu_util_pct": int(out[0].strip()),
        "device_vram_used_mib": int(out[1].strip()),
        "device_vram_total_mib": int(out[2].strip()),
        "temp_c": int(out[3].strip()),
    }


def _bench_baseline_h(rows: list[dict], batch_size: int = 16, num_workers: int = 6) -> dict:
    """Measure M2-H baseline eager loop (main-thread assign + Python loop loss + standard AdamW)."""
    device = torch.device("cuda")
    torch.backends.cudnn.benchmark = False
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)

    ds = TPNetDataset(rows, out_wh=(960, 576), annotated_classes=GENERAL_SIX, augment=True)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=True, collate_fn=tpnet_collate)
    model = TPNet(TPNET_M).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=1e-4)
    crit = TPNetLoss()
    shapes = {lvl: (576 // STRIDES[lvl], 960 // STRIDES[lvl]) for lvl in (0, 1, 2, 3)}

    # 2 warmup batches + timed remaining batches
    t_data_wait = 0.0
    t_assign = 0.0
    t_gpu = 0.0
    n_imgs = 0
    n_steps = 0
    it = iter(loader)
    for i in range(len(loader)):
        t0 = time.perf_counter()
        batch = next(it)
        t1 = time.perf_counter()
        imgs = batch["images"].to(device, non_blocking=True)
        tgts = [assign_image_targets(b, l, info, shapes, variant="T3", k_max=3)[0]
                for b, l, info in zip(batch["boxes_lb"], batch["labels"], batch["infos"])]
        t2 = time.perf_counter()
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", enabled=True, dtype=torch.bfloat16):
            outs = model(imgs)
        loss = crit(outs, tgts, batch["infos"], batch["class_masks"], batch["ignore_lb"])["loss"]
        loss.backward()
        opt.step()
        torch.cuda.synchronize()
        t3 = time.perf_counter()
        if i >= 2:
            t_data_wait += (t1 - t0)
            t_assign += (t2 - t1)
            t_gpu += (t3 - t2)
            n_imgs += imgs.shape[0]
            n_steps += 1

    total = t_data_wait + t_assign + t_gpu
    snap = _gpu_snapshot()
    vm = psutil.virtual_memory()
    res = {
        "name": "baseline_h_eager",
        "batch_size": batch_size,
        "num_workers": num_workers,
        "measured_images": n_imgs,
        "measured_steps": n_steps,
        "elapsed_sec": round(total, 3),
        "samples_per_sec": round(n_imgs / max(total, 1e-6), 2),
        "updates_per_sec": round(n_steps / max(total, 1e-6), 2),
        "breakdown_sec": {"data_wait": round(t_data_wait, 3), "main_assign": round(t_assign, 3), "gpu_fwd_loss_bwd": round(t_gpu, 3)},
        "peak_allocated_mib": round(torch.cuda.max_memory_allocated(device) / (1024 ** 2), 1),
        "peak_reserved_mib": round(torch.cuda.max_memory_reserved(device) / (1024 ** 2), 1),
        "ram_available_gib": round(vm.available / (1024 ** 3), 2),
        "swap_used_mib": round(psutil.swap_memory().used / (1024 ** 2), 1),
        **snap,
    }
    del model, opt
    return res


def _bench_optimized(
    rows: list[dict],
    batch_size: int,
    num_workers: int,
    channels_last: bool = True,
    fused_adamw: bool = True,
    cudnn_bench: bool = True,
    prefetch: int = 2,
) -> dict:
    device = torch.device("cuda")
    torch.backends.cudnn.benchmark = cudnn_bench
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)

    ds = FastTPNetDataset(rows, out_wh=(960, 576), annotated_classes=GENERAL_SIX, augment=True, variant="T3", k_max=3)
    loader = DataLoader(
        ds, batch_size=batch_size, shuffle=True, num_workers=num_workers,
        pin_memory=True, persistent_workers=(num_workers > 0), prefetch_factor=prefetch if num_workers > 0 else None,
        worker_init_fn=worker_init_fn, collate_fn=fast_collate,
    )
    model = TPNetQuality(TPNET_M).to(device)
    if channels_last:
        model = model.to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=1e-4, fused=fused_adamw)
    crit = FastTPNetLoss(w_qual=0.5)

    t_data = 0.0
    t_gpu = 0.0
    n_imgs = 0
    n_steps = 0
    it = iter(loader)
    for i in range(len(loader)):
        t0 = time.perf_counter()
        batch = next(it)
        t1 = time.perf_counter()
        imgs = batch["images"].to(device, non_blocking=True)
        if channels_last:
            imgs = imgs.to(memory_format=torch.channels_last)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", enabled=True, dtype=torch.bfloat16):
            outs = model(imgs)
        losses = crit(outs, batch["packed_levels"], batch["class_masks"])
        loss = losses["loss"]
        assert torch.isfinite(loss).item(), "Non-finite loss during profiling!"
        loss.backward()
        opt.step()
        torch.cuda.synchronize()
        t2 = time.perf_counter()
        if i >= 2:
            t_data += (t1 - t0)
            t_gpu += (t2 - t1)
            n_imgs += imgs.shape[0]
            n_steps += 1

    total = t_data + t_gpu
    snap = _gpu_snapshot()
    vm = psutil.virtual_memory()
    res = {
        "name": f"opt_bs{batch_size}_w{num_workers}_cl{int(channels_last)}_f{int(fused_adamw)}",
        "batch_size": batch_size,
        "num_workers": num_workers,
        "channels_last": channels_last,
        "fused_adamw": fused_adamw,
        "cudnn_benchmark": cudnn_bench,
        "prefetch_factor": prefetch,
        "measured_images": n_imgs,
        "measured_steps": n_steps,
        "elapsed_sec": round(total, 3),
        "samples_per_sec": round(n_imgs / max(total, 1e-6), 2),
        "updates_per_sec": round(n_steps / max(total, 1e-6), 2),
        "breakdown_sec": {"data_wait": round(t_data, 3), "gpu_fwd_loss_bwd": round(t_gpu, 3)},
        "peak_allocated_mib": round(torch.cuda.max_memory_allocated(device) / (1024 ** 2), 1),
        "peak_reserved_mib": round(torch.cuda.max_memory_reserved(device) / (1024 ** 2), 1),
        "ram_available_gib": round(vm.available / (1024 ** 3), 2),
        "swap_used_mib": round(psutil.swap_memory().used / (1024 ** 2), 1),
        **snap,
    }
    del model, opt, loader
    return res


def main() -> None:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    RESULTS.mkdir(parents=True, exist_ok=True)
    rows = json.loads(Path("datasets/processed/m2h/coco_train_12k.json").read_text(encoding="utf-8"))[:288]

    print("[F0] Benchmarking M2-H baseline (bs=16, w=6, eager loop)...", flush=True)
    base = _bench_baseline_h(rows, batch_size=16, num_workers=6)
    print(f"  Baseline: {base['samples_per_sec']} img/s | peak_res={base['peak_reserved_mib']} MiB | breakdown={base['breakdown_sec']}", flush=True)

    configs = [
        (12, 6, True, True),
        (12, 8, True, True),
        (12, 10, True, True),
        (16, 8, True, True),
        (16, 10, True, True),
        (8, 8, True, True),
    ]
    trials = []
    for bs, nw, cl, fa in configs:
        print(f"[F0] Benchmarking optimized bs={bs}, workers={nw}, channels_last={cl}, fused={fa}...", flush=True)
        r = _bench_optimized(rows, batch_size=bs, num_workers=nw, channels_last=cl, fused_adamw=fa)
        r["speedup_vs_baseline"] = round(r["samples_per_sec"] / max(base["samples_per_sec"], 1e-6), 3)
        print(f"  -> {r['samples_per_sec']} img/s ({r['speedup_vs_baseline']}x) | peak_res={r['peak_reserved_mib']} MiB | dev_vram={r['device_vram_used_mib']} MiB", flush=True)
        trials.append(r)

    # Select fastest config that keeps >= 1.5 GiB device VRAM headroom (device_vram_used_mib <= 14800)
    safe = [t for t in trials if t["device_vram_used_mib"] <= 14800]
    best = max(safe or trials, key=lambda t: t["samples_per_sec"])

    report = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "hardware": "i5-14600KF (14c/20t) / 32GB RAM / RTX 5060 Ti 16GB VRAM",
        "workload": "TPNet-M @ 960x576, BF16 AMP + FP32 geometry/loss, 288 real COCO images",
        "baseline_h": base,
        "optimized_trials": trials,
        "selected": best,
    }
    (RESULTS / "f0_hardware_profile.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"selected": best["name"], "samples_per_sec": best["samples_per_sec"], "speedup": best["speedup_vs_baseline"], "device_vram_used_mib": best["device_vram_used_mib"]}, indent=2))


if __name__ == "__main__":
    main()
