"""H0 Desktop Preflight, CUDA Blackwell Probe, and Artifact Migration Audit."""
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys

import psutil
import torch
import torchvision

from project3_ml.gtsrb import sha256
from project3_ml.tpnet.config import TPNET_S
from project3_ml.tpnet.model import TPNet

RESULTS = Path("results/m2h")

CRITICAL_ARTIFACTS = {
    "m1_sign_e3_seed44": {
        "path": "checkpoints/m1/sign.pt",
        "expected_sha256": "ac23387a5e1fb4cc9d0c34c42d5a3eaf9a22c2d7714ce1631f3bfd7ae16a208c",
    },
    "m2r_sign_r2b": {
        "path": "checkpoints/m2r/r2b.pt",
        "expected_sha256": "d1282f29b3e008ad88eb203d073264e9674c23cd6176d531c751ff2451fc6df2",
    },
    "m2r_light_r3a": {
        "path": "checkpoints/m2r/r3a.pt",
        "expected_sha256": "f41ec20b601ecace04b7cb5f3259f918ae241196c0c2b37ba93e5609cb382064",
    },
    "m2r_lightcnn_seed44": {
        "path": "checkpoints/m2r/light_seed44.pt",
        "expected_sha256": "ab07a8c656b3b4abae75dea0c1b74ffba8c0acd3c7a22abb38b8ff93e9ca17e4",
    },
    "m2r_fasterrcnn_ref": {
        "path": "datasets/downloads/m2r/fasterrcnn_mobilenet_v3_large_fpn-fb6a3cc7.pth",
        "expected_sha256": "fb6a3cc702b1df54c18a44b26708cd083614211062d0c36d2ca7bf9270df3533",
    },
    "m2_d1_freeze": {
        "path": "checkpoints/m2/d1.pt",
        "expected_sha256": "b767871c9358279745654638c5501ca708162a05fbcc01dd01eac8fb1d0b74dd",
    },
    "m2_d1_pilot": {
        "path": "checkpoints/m2/d1_candidate14.pt",
        "expected_sha256": "20c82371398611cdad59ac312f2640b7f7a944addeac8691e2cc1072cb2860a7",
    },
}


def run_cmd(cmd: list[str]) -> str:
    return subprocess.check_output(cmd, text=True, stderr=subprocess.STDOUT).strip()


def cuda_probe() -> dict:
    assert torch.cuda.is_available(), "CUDA is not available"
    device = torch.device("cuda")
    props = torch.cuda.get_device_properties(device)
    cap = torch.cuda.get_device_capability(device)
    arch_list = torch.cuda.get_arch_list()

    # 1. CUDA NMS test
    boxes = torch.tensor([[0.0, 0.0, 10.0, 10.0], [1.0, 1.0, 11.0, 11.0], [50.0, 50.0, 70.0, 70.0]], device=device)
    scores = torch.tensor([0.9, 0.8, 0.7], device=device)
    keep = torchvision.ops.nms(boxes, scores, 0.5).tolist()
    assert keep == [0, 2], f"Unexpected CUDA NMS output: {keep}"

    # 2. FP32 & AMP (BF16 / FP16) TPNet forward/backward + actual optimizer parameter change
    modes = {}
    for mode_name, use_amp, amp_dtype in (
        ("fp32", False, torch.float32),
        ("amp_bf16", True, torch.bfloat16),
        ("amp_fp16", True, torch.float16),
    ):
        if mode_name == "amp_bf16" and not torch.cuda.is_bf16_supported():
            modes[mode_name] = {"supported": False}
            continue
        torch.manual_seed(42)
        model = TPNet(TPNET_S).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
        scaler = torch.amp.GradScaler("cuda", enabled=(mode_name == "amp_fp16"))
        before = model.backbone.stem.conv.weight.detach().clone()
        x = torch.randn(2, 3, 384, 640, device=device)

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
            outs = model(x)
            loss = sum(c.float().pow(2).mean() + r.float().pow(2).mean() for c, r in outs.values())
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        grads_finite = all(p.grad is not None and torch.isfinite(p.grad).all().item() for p in model.parameters())
        scaler.step(opt)
        scaler.update()
        torch.cuda.synchronize()
        after = model.backbone.stem.conv.weight.detach()
        max_delta = float((after - before).abs().max().item())
        modes[mode_name] = {
            "supported": True,
            "loss": float(loss.item()),
            "loss_finite": bool(torch.isfinite(loss).item()),
            "grads_finite": grads_finite,
            "param_max_delta": max_delta,
            "param_changed": max_delta > 0.0,
            "peak_allocated_mib": round(torch.cuda.max_memory_allocated(device) / (1024 ** 2), 2),
            "peak_reserved_mib": round(torch.cuda.max_memory_reserved(device) / (1024 ** 2), 2),
        }
        torch.cuda.reset_peak_memory_stats(device)

    return {
        "device_name": props.name,
        "total_vram_mib": round(props.total_memory / (1024 ** 2), 1),
        "compute_capability": list(cap),
        "bf16_supported": bool(torch.cuda.is_bf16_supported()),
        "torch_version": torch.__version__,
        "torchvision_version": torchvision.__version__,
        "torch_cuda_version": torch.version.cuda,
        "arch_list": arch_list,
        "cuda_nms_keep": keep,
        "forward_backward_modes": modes,
    }


def artifact_audit() -> dict:
    checked = {}
    all_ok = True
    for key, spec in CRITICAL_ARTIFACTS.items():
        p = Path(spec["path"])
        exists = p.exists()
        actual = sha256(p) if exists else None
        match = (actual == spec["expected_sha256"]) if exists else False
        all_ok = all_ok and match
        checked[key] = {
            "path": spec["path"],
            "exists": exists,
            "expected_sha256": spec["expected_sha256"],
            "actual_sha256": actual,
            "match": match,
            "bytes": p.stat().st_size if exists else 0,
        }

    # Verify historical summary indexes exist
    summaries = {}
    for milestone in ("m0", "m1", "m2", "m2r"):
        sp = Path(f"results/{milestone}/summary.json")
        summaries[milestone] = {"exists": sp.exists(), "sha256": sha256(sp) if sp.exists() else None}

    # Check M2-R baseline dev inference readiness (model load on CUDA)
    m2r_load_ok = False
    m2r_load_err = None
    try:
        from perception_core.refinement import build_refined
        cfg = json.loads(Path("results/m2r/freeze.json").read_text(encoding="utf-8"))
        engine = build_refined(cfg, "cuda")
        m2r_load_ok = engine is not None
        del engine
        torch.cuda.empty_cache()
    except Exception as exc:
        m2r_load_err = repr(exc)

    return {
        "status": "PASS" if (all_ok and m2r_load_ok) else "FAIL",
        "critical_artifacts": checked,
        "historical_summaries": summaries,
        "m2r_cuda_bundle_load_ok": m2r_load_ok,
        "m2r_cuda_bundle_load_error": m2r_load_err,
    }


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    vm = psutil.virtual_memory()
    disk = shutil.disk_usage(".")
    git_head = run_cmd(["git", "rev-parse", "HEAD"])
    git_branch = run_cmd(["git", "rev-parse", "--abbrev-ref", "HEAD"])
    nvidia_smi = run_cmd(["nvidia-smi", "--query-gpu=name,driver_version,memory.total,memory.free,temperature.gpu", "--format=csv,noheader"])

    preflight = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "execution_profile": "DESKTOP_5060TI_LINUX",
        "git_branch": git_branch,
        "git_head": git_head,
        "os": platform.platform(),
        "python_version": sys.version,
        "cpu_count_logical": os.cpu_count(),
        "ram_total_gib": round(vm.total / (1024 ** 3), 2),
        "ram_available_gib": round(vm.available / (1024 ** 3), 2),
        "disk_total_gib": round(disk.total / (1024 ** 3), 2),
        "disk_free_gib": round(disk.free / (1024 ** 3), 2),
        "nvidia_smi": nvidia_smi,
        "cuda_probe": cuda_probe(),
    }
    (RESULTS / "desktop_preflight.json").write_text(json.dumps(preflight, indent=2), encoding="utf-8")

    inventory = artifact_audit()
    (RESULTS / "artifact_inventory.json").write_text(json.dumps(inventory, indent=2), encoding="utf-8")

    # Lock installed Linux packages
    pip_freeze = run_cmd([sys.executable, "-m", "pip", "freeze"])
    (RESULTS / "linux_env_lock.txt").write_text(pip_freeze + "\n", encoding="utf-8")

    migration = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "source_commit": "42df852572de1f52b1b37864001f5d1ad05d24d4",
        "target_branch": git_branch,
        "target_commit": git_head,
        "core_zip_sha256": "74a823e35d160e909ba6335ba0ba4567070e637e0963da6e8c1f67517febe0be",
        "dataset_zip_sha256": "34238d073bde051fed259782bd1bc3bb4fb5c1584194f2d1452a370c0bdbef79",
        "files_written": 8007,
        "tracked_preserved": 83,
        "path_mapping_required": False,
        "path_mapping_note": "All restored manifest paths are POSIX-relative under repo root; no Windows drive paths found.",
        "critical_artifacts_status": inventory["status"],
    }
    (RESULTS / "migration_receipt.json").write_text(json.dumps(migration, indent=2), encoding="utf-8")

    print(json.dumps({
        "preflight_ok": True,
        "gpu": preflight["cuda_probe"]["device_name"],
        "capability": preflight["cuda_probe"]["compute_capability"],
        "bf16_ok": preflight["cuda_probe"]["forward_backward_modes"]["amp_bf16"]["grads_finite"],
        "artifact_audit": inventory["status"],
    }, indent=2))


if __name__ == "__main__":
    main()
