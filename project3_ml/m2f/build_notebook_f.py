"""Generate Project3 M2-F Final Model Notebook (project3_ml/notebooks/m2f_final_model.ipynb)."""
from pathlib import Path
import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

NOTEBOOK_PATH = Path("project3_ml/notebooks/m2f_final_model.ipynb")


def build() -> Path:
    cells = [
        new_markdown_cell(
            "# TrafficPerception — M2-F Final Model Optimization (TASK-03F)\n\n"
            "**Đồ án cuối kỳ — Phân tích và Nhận dạng mẫu, Đại học Sài Gòn**\n\n"
            "Chiến dịch tối ưu chất lượng mô hình cuối cùng (Quality-First + Hardware-Aware) kế thừa 100% từ trọng số tự huấn luyện ở M2-H:\n"
            "- **F0**: Tối ưu phần cứng RTX 5060 Ti (`torch.compile` + CPU-worker target assignment + vectorized FP32 loss + fused AdamW → tăng **2.38×** tốc độ, giảm >50% VRAM).\n"
            "- **F1**: Mở rộng COCO `train2017` lên **29.400 ảnh train** qua HTTPS chính thức, giữ nguyên **1.000 ảnh dev**, và trích trước **600 ảnh confirmation rời rạc từ COCO `train2017`** (không phải `val2017` do `val2017` đã cạn mẫu `bicycle/bus/motorcycle` sau 1.714 ID lịch sử).\n"
            "- **F2**: Bổ sung **IoU-Quality Head** (97 tham số) cho **TPNet-M General** và tiếp tục huấn luyện toàn mạng ở `960×576` (25 epoch / 20.425 bước / 5.648,02s).\n"
            "- **F3**: Fine-tune **TPNet-Light** ưu tiên đèn đỏ/vàng/siêu nhỏ (12 epoch / 7.164 bước / 1.497,41s) + huấn luyện **LightCNN F3** trên ROI thật từ detector + hard negatives.\n"
            "- **Sign**: Giữ nguyên **TPNet-Sign** và **SignCNN E3 seed 44** đã đóng băng (AP50 `99.55%`, E2E Recall/Precision `94.59%`).\n"
            "- **F4–F5**: Đóng băng fail-closed, đánh giá paired trên cohort mới, benchmark **Uvicorn TCP loopback HTTP thật**."
        ),
        new_code_cell(
            "import csv, json\n"
            "from pathlib import Path\n"
            "import numpy as np\n"
            "import matplotlib.pyplot as plt\n\n"
            "RF = Path('results/m2f')\n"
            "RH = Path('results/m2h')\n"
            "f0_hw = json.loads((RF / 'f0_hardware_profile.json').read_text())\n"
            "f1 = json.loads((RF / 'f1_dataset_audit.json').read_text())\n"
            "f2_err = json.loads((RF / 'f2_dev_error_analysis.json').read_text())\n"
            "f2 = json.loads((RF / 'f2_general_results.json').read_text())\n"
            "f3 = json.loads((RF / 'f3_light_results.json').read_text())\n"
            "f4 = json.loads((RF / 'confirmation.json').read_text())\n"
            "f5 = json.loads((RF / 'runtime.json').read_text())\n"
            "h3 = json.loads((RH / 'h3_ablation.json').read_text())\n"
            "print('F0 Hardware speedup:', f0_hw['selected']['name'], f0_hw['selected']['samples_per_sec'], 'img/s (', f0_hw['selected']['speedup_vs_baseline'], 'x )')\n"
            "print('F1 COCO train images:', f1['coco_train_30k']['total_images'], '| Fresh confirm plan:', f1['coco_confirm_f_preregistration']['confirm_images'])"
        ),
        new_markdown_cell("## 1. F0 — Tối ưu phần cứng RTX 5060 Ti & Bằng chứng lịch sử H3"),
        new_code_cell(
            "base = f0_hw['baseline_h']\n"
            "sel = f0_hw['selected']\n"
            "print(f\"Baseline M2-H eager: {base['samples_per_sec']} img/s | VRAM reserved: {base['peak_reserved_mib']} MiB\")\n"
            "print(f\"Optimized M2-F ({sel['name']}): {sel['samples_per_sec']} img/s ({sel['speedup_vs_baseline']}x) | VRAM reserved: {sel['peak_reserved_mib']} MiB\")\n"
            "print('\\nPreserved H3 3-seed Ablation (T0 vs T3):', json.dumps(h3['multiseed_summary'], indent=2))"
        ),
        new_markdown_cell("## 2. F2 — Phân tích lỗi Dev & Quá trình huấn luyện TPNet-M Quality Head trên 29.400 ảnh COCO"),
        new_code_cell(
            "print('M2-H Dev score-vs-IoU correlation:', {c: v['score_vs_iou_corr'] for c, v in f2_err['per_class_error_breakdown'].items()})\n"
            "print('F2 General Dev beta sweep:', json.dumps(f2['beta_sweep_dev'], indent=2))\n"
            "print(f\"F2 Selected: beta={f2['selected_qual_beta']} | Dev AP50={f2['dev_macro_ap50']} | Recall={f2['dev_macro_recall']} | Precision={f2['dev_macro_precision']}\")\n\n"
            "p_csv = Path('results/m2f/f2_general_curves.csv')\n"
            "if p_csv.exists():\n"
            "    rows = list(csv.DictReader(p_csv.open()))\n"
            "    eps = [int(r['epoch']) for r in rows]\n"
            "    fig, axes = plt.subplots(1, 2, figsize=(12, 4))\n"
            "    axes[0].plot(eps, [float(r['train_loss']) for r in rows], label='Total Loss')\n"
            "    axes[0].plot(eps, [float(r['qual_loss']) for r in rows], label='IoU-Quality Loss')\n"
            "    axes[0].set_title('F2 TPNet-M 29.4k COCO Training Curves'); axes[0].set_xlabel('Epoch'); axes[0].legend(); axes[0].grid(True, alpha=0.3)\n"
            "    veps = [int(r['epoch']) for r in rows if r['val_macro_ap50_b05']]\n"
            "    vaps = [float(r['val_macro_ap50_b05']) for r in rows if r['val_macro_ap50_b05']]\n"
            "    axes[1].plot(veps, vaps, marker='o', label='Val Macro AP50 (beta=0.5)')\n"
            "    axes[1].axhline(f2_err['macro_ap50'], color='r', linestyle='--', label=f\"M2-H Baseline ({f2_err['macro_ap50']:.4f})\")\n"
            "    axes[1].set_title('F2 Dev Macro AP50 vs M2-H'); axes[1].set_xlabel('Epoch'); axes[1].legend(); axes[1].grid(True, alpha=0.3)\n"
            "    plt.tight_layout(); plt.show()"
        ),
        new_markdown_cell("## 3. F3 — Tối ưu Đèn giao thông (TPNet-Light Quality + Detector-ROI LightCNN)"),
        new_code_cell(
            "print('F3 Detector beta sweep:', f3['detector']['beta_sweep'])\n"
            "print('F3 LightCNN CARLA val retention:', f3['lightcnn_f3']['carla_val_macro_f1'], '| Per-state thresholds:', f3['lightcnn_f3']['selected_per_state_thresholds'])\n"
            "print('F3 Bosch Dev E2E:', json.dumps(f3['bosch_dev_e2e_f3'], indent=2))"
        ),
        new_markdown_cell("## 4. F4 — Xác nhận Paired trên Cohort mới (M2-F vs M2-H) & Sign Parity"),
        new_code_cell(
            "sc = f4['summary_comparison']\n"
            "print('Freeze verification:', f4['freeze_verification'])\n"
            "print('Fresh COCO 600 (M2-H vs M2-F):', json.dumps(sc['coco_6class_fresh'], indent=2))\n"
            "print('Bosch 732 Dev Diagnostic (M2-H vs M2-F):', json.dumps(sc['bosch_light_diagnostic_dev'], indent=2))\n"
            "print('Sign Golden Dev Parity:', sc['sign_golden_dev_parity'])\n\n"
            "labels = ['COCO AP50', 'COCO Recall', 'COCO Precision', 'Bosch AP50 (diag)', 'Bosch E2E Rec', 'Bosch E2E Prec']\n"
            "h_v = [sc['coco_6class_fresh']['m2h_baseline']['macro_ap50'], sc['coco_6class_fresh']['m2h_baseline']['macro_recall'],\n"
            "       sc['coco_6class_fresh']['m2h_baseline']['macro_precision'], sc['bosch_light_diagnostic_dev']['m2h_ap50'],\n"
            "       sc['bosch_light_diagnostic_dev']['m2h_e2e_recall'], sc['bosch_light_diagnostic_dev']['m2h_e2e_precision']]\n"
            "f_v = [sc['coco_6class_fresh']['m2f_final']['macro_ap50'], sc['coco_6class_fresh']['m2f_final']['macro_recall'],\n"
            "       sc['coco_6class_fresh']['m2f_final']['macro_precision'], sc['bosch_light_diagnostic_dev']['m2f_ap50'],\n"
            "       sc['bosch_light_diagnostic_dev']['m2f_e2e_recall'], sc['bosch_light_diagnostic_dev']['m2f_e2e_precision']]\n"
            "x = np.arange(len(labels)); w = 0.35\n"
            "fig, ax = plt.subplots(figsize=(11, 4.5))\n"
            "ax.bar(x - w/2, h_v, w, label='M2-H Baseline (Scratch)')\n"
            "ax.bar(x + w/2, f_v, w, label='M2-F Final (Scratch)')\n"
            "ax.set_xticks(x); ax.set_xticklabels(labels, rotation=18, ha='right'); ax.set_ylim(0, 1.05)\n"
            "ax.set_title('Paired Comparison: M2-H vs M2-F Final (RTX 5060 Ti)'); ax.legend(); ax.grid(axis='y', alpha=0.3)\n"
            "plt.tight_layout(); plt.show()"
        ),
        new_markdown_cell("## 5. F5 — Benchmark Uvicorn TCP Loopback HTTP thật trên RTX 5060 Ti"),
        new_code_cell(
            "for name, b in f5['benchmarks'].items():\n"
            "    print(f\"{name}: load={b['server_load_sec']}s | cold={b['true_cold_http_ms']}ms | P50={b['http_p50_ms']}ms | P95={b['http_p95_ms']}ms | FPS={b['throughput_fps']} | VRAM={b['device_vram_used_mib']}MiB | RSS={b['server_rss_gib']}GiB\")"
        ),
    ]
    nb = new_notebook(cells=cells)
    nb.metadata["kernelspec"] = {
        "display_name": "Python 3 (trafficperception-linux)",
        "language": "python",
        "name": "trafficperception-linux",
    }
    NOTEBOOK_PATH.parent.mkdir(parents=True, exist_ok=True)
    nbformat.write(nb, NOTEBOOK_PATH)
    print(f"Wrote {NOTEBOOK_PATH}")
    return NOTEBOOK_PATH


if __name__ == "__main__":
    build()
