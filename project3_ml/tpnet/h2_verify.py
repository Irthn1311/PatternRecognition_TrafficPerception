"""H2 Verification: Tiny real-image overfit, full checkpoint resume, and param/MAC audit."""
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil

import torch

from project3_ml.tpnet.config import TPNET_M, TPNET_S, TPNET_S_P2
from project3_ml.tpnet.model import TPNet
from project3_ml.tpnet.train import evaluate_loader, train_tpnet

RESULTS = Path("results/m2h")
RUN_DIR = Path("runs/m2h/h2_tiny_overfit")


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    if RUN_DIR.exists():
        shutil.rmtree(RUN_DIR)

    # 1. Measure actual parameter counts and Conv2d MACs across resolutions
    arch_profile = {}
    for name, cfg in (("tpnet_s_p2", TPNET_S_P2), ("tpnet_s", TPNET_S), ("tpnet_m", TPNET_M)):
        m = TPNet(cfg)
        arch_profile[name] = {
            "params": m.parameter_count(),
            "gmac_640x384": round(m.estimate_macs((384, 640)) / 1e9, 4),
            "gmac_960x576": round(m.estimate_macs((576, 960)) / 1e9, 4),
            "gmac_1280x768": round(m.estimate_macs((768, 1280)) / 1e9, 4),
        }

    # 2. Load 24 real GTSDB train images (20 with signs + 4 empty negatives)
    gtsdb_train = json.loads(Path("datasets/processed/m2r/gtsdb_train.json").read_text(encoding="utf-8"))
    with_boxes = [r for r in gtsdb_train if r["boxes"]][:20]
    empties = [r for r in gtsdb_train if not r["boxes"]][:4]
    tiny_rows = with_boxes + empties
    total_boxes = sum(len(r["boxes"]) for r in tiny_rows)

    # 3. Phase A: Train 60 epochs with resume=False, then Phase B: Resume to 100 epochs
    ckpt_path = RUN_DIR / "best_tiny.pt"
    r1 = train_tpnet(
        tiny_rows,
        tiny_rows,
        eval_classes=["traffic_sign"],
        run_dir=RUN_DIR,
        ckpt_best_path=ckpt_path,
        arch="tpnet-s",
        variant="T3",
        k_max=3,
        out_wh=(640, 384),
        epochs=60,
        batch_size=8,
        lr=2e-3,
        warmup_epochs=5,
        seed=42,
        num_workers=2,
        eval_interval=30,
        augment=False,
        allow_hflip=False,
        resume=False,
    )
    steps_after_60 = r1["total_optimizer_steps"]

    r2 = train_tpnet(
        tiny_rows,
        tiny_rows,
        eval_classes=["traffic_sign"],
        run_dir=RUN_DIR,
        ckpt_best_path=ckpt_path,
        arch="tpnet-s",
        variant="T3",
        k_max=3,
        out_wh=(640, 384),
        epochs=100,
        batch_size=8,
        lr=2e-3,
        warmup_epochs=5,
        seed=42,
        num_workers=2,
        eval_interval=20,
        augment=False,
        allow_hflip=False,
        resume=True,
    )

    # Verify resumed model strict load and final tiny overfit AP50
    loaded = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    model = TPNet(TPNET_S).cuda()
    model.load_state_dict(loaded["state_dict"], strict=True)
    final_eval, _ = evaluate_loader(
        model, tiny_rows, out_wh=(640, 384), eval_classes=["traffic_sign"],
        device=torch.device("cuda"), batch_size=8, num_workers=0,
    )

    initial_loss = r2["history"][0]["train_loss"]
    final_loss = r2["history"][-1]["train_loss"]
    final_ap50 = final_eval["macro_ap50"]
    overfit_pass = (final_loss < initial_loss * 0.25) and (final_ap50 >= 0.85)
    resume_pass = (r2["epochs_completed"] == 100) and (r2["total_optimizer_steps"] > steps_after_60)

    receipt = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "status": "PASS" if (overfit_pass and resume_pass) else "FAIL",
        "architecture_profile": arch_profile,
        "tiny_overfit": {
            "images": len(tiny_rows),
            "annotated_images": len(with_boxes),
            "empty_images": len(empties),
            "total_gt_boxes": total_boxes,
            "initial_train_loss": initial_loss,
            "final_train_loss": final_loss,
            "final_train_ap50": round(final_ap50, 5),
            "final_train_ap50_95": round(final_eval["macro_ap50_95"], 5),
            "overfit_pass": overfit_pass,
            "elapsed_sec": r2["elapsed_sec"],
            "peak_allocated_mib": r2["peak_allocated_mib"],
            "peak_reserved_mib": r2["peak_reserved_mib"],
        },
        "resume_check": {
            "steps_after_phase1_60ep": steps_after_60,
            "steps_after_phase2_100ep": r2["total_optimizer_steps"],
            "epochs_completed": r2["epochs_completed"],
            "resume_pass": resume_pass,
        },
    }
    (RESULTS / "h2_verification.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
