"""Generate and execute the Project3 M2-H TPNet Research Notebook (project3_ml/notebooks/m2h_tpnet_research.ipynb)."""
import json
from pathlib import Path

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

NOTEBOOK_PATH = Path("project3_ml/notebooks/m2h_tpnet_research.ipynb")


def build() -> Path:
    cells = [
        new_markdown_cell(
            "# TPNet — Traffic Pyramid Network (TASK-03H / M2-H)\n\n"
            "**Đồ án cuối kỳ — Phân tích và Nhận dạng mẫu, Đại học Sài Gòn**\n\n"
            "Notebook nghiên cứu tự xây dựng, huấn luyện từ trọng số ngẫu nhiên (random Kaiming initialization), "
            "đánh giá ablation (T0–T3), mở rộng dữ liệu & độ phân giải (T4–T6), chuyên biệt hóa detector biển báo & đèn giao thông, "
            "cập nhật LightCNN, và xác nhận paired trên cohort mới so với M2-R.\n\n"
            "> **Lưu ý minh bạch**: Notebook đọc các receipts thực tế đã đo từ các lượt huấn luyện và đánh giá trên máy desktop "
            "(Intel Core i5-14600KF, RTX 5060 Ti 16 GB VRAM, RAM 32 GB) và tái kiểm tra trực tiếp mô hình/kiến trúc TPNet "
            "không huấn luyện lại từ đầu trong cell."
        ),
        new_code_cell(
            "import json\n"
            "from pathlib import Path\n"
            "import csv\n"
            "import numpy as np\n"
            "import matplotlib.pyplot as plt\n"
            "import torch\n\n"
            "from project3_ml.tpnet.config import TPNET_S, TPNET_M, TPNET_S_P2, COARSE_CLASSES\n"
            "from project3_ml.tpnet.model import TPNet\n"
            "from project3_ml.tpnet.assign import assign_image_targets\n"
            "from project3_ml.tpnet.geometry import letterbox_info_only\n\n"
            "RES = Path('results/m2h')\n"
            "preflight = json.loads((RES / 'desktop_preflight.json').read_text())\n"
            "h1 = json.loads((RES / 'h1_dataset_audit.json').read_text())\n"
            "h2 = json.loads((RES / 'h2_verification.json').read_text())\n"
            "h3 = json.loads((RES / 'h3_ablation.json').read_text())\n"
            "h4 = json.loads((RES / 'h4_results.json').read_text())\n"
            "h5 = json.loads((RES / 'confirmation.json').read_text())\n"
            "rt = json.loads((RES / 'runtime.json').read_text())\n"
            "print('GPU:', preflight['cuda_probe']['device_name'], 'Capability:', preflight['cuda_probe']['compute_capability'])\n"
            "print('PyTorch:', preflight['cuda_probe']['torch_version'], 'BF16:', preflight['cuda_probe']['bf16_supported'])"
        ),
        new_markdown_cell(
            "## 1. H1 — Dữ liệu thực & Kiểm toán nguồn\n\n"
            "- **BDD100K**: Endpoint chính thức `dl.cv.ethz.ch` không phân giải được DNS (`Could not resolve host`), kích hoạt phương án dự phòng đã đặc tả: **COCO train2017** (12.000 train + 1.000 dev, 6 lớp người & phương tiện + ảnh nền).\n"
            "- **GTSDB**: Khai thác toàn bộ 600 ảnh development chính thức (480 train / 120 dev theo block 10 ảnh M2/M2-R).\n"
            "- **Bosch Small Traffic Lights**: Mở rộng từ 500 lên hơn 2.300+ ảnh train & 700+ ảnh dev giữ nguyên ranh giới recording/block.\n"
            "- **Confirmation mới**: Loại trừ toàn bộ ID đã tiếp xúc trong `DATASET_ACCESS_IDS.json` (và buffer ±150 frame cho Bosch) trước khi mở pixel sau freeze."
        ),
        new_code_cell(
            "for src in ('coco', 'gtsdb', 'bosch'):\n"
            "    print(f'=== {src.upper()} ===')\n"
            "    for k, v in h1.get(src, {}).items():\n"
            "        if 'sha256' not in k:\n"
            "            print(f'  {k}: {v}')"
        ),
        new_markdown_cell(
            "## 2. H2 — Kiến trúc TPNet, Phương trình Geometry & Target Assignment\n\n"
            "TPNet tự triển khai bằng PyTorch (random Kaiming init, GroupNorm + SiLU, Top-Down FPN P2–P5, Shared Decoupled DW+PW Heads):\n"
            "- Grid center: $q = ((j + 0.5)s, (i + 0.5)s)$\n"
            "- Encode: $dx = (c_x - q_x)/s,\\; dy = (c_y - q_y)/s,\\; t_w = \\log(w/s),\\; t_h = \\log(h/s)$\n"
            "- Decode (FP32): $c_x = q_x + s\\,dx,\\; c_y = q_y + s\\,dy,\\; w = s\\exp(\\mathrm{clip}(t_w)),\\; h = s\\exp(\\mathrm{clip}(t_h))$\n"
            "- Loss: $\\mathcal{L} = \\mathcal{L}_{\\mathrm{focal}} + 2\\,\\mathcal{L}_{\\mathrm{GIoU}} + 0.5\\,\\mathcal{L}_{\\mathrm{SmoothL1}}$ với chuẩn hóa $1/n_g$ theo từng GT và mask partial-annotation."
        ),
        new_code_cell(
            "print('Architecture profile (actual params & Conv2d MACs):')\n"
            "for k, v in h2['architecture_profile'].items():\n"
            "    print(f'  {k}: {v[\"params\"]:,} params | 640x384={v[\"gmac_640x384\"]} GMAC | 1280x768={v[\"gmac_1280x768\"]} GMAC')\n"
            "print('Tiny real-image overfit (24 GTSDB imgs):', h2['tiny_overfit'])\n\n"
            "# Visual comparison of T2 vs T3 assignment on coincident + nearby small objects\n"
            "info = letterbox_info_only((640, 384), (640, 384))\n"
            "shapes = {0: (96, 160), 1: (48, 80), 2: (24, 40), 3: (12, 20)}\n"
            "demo_boxes = torch.tensor([[100., 100., 114., 114.], [101., 101., 115., 115.], [108., 102., 122., 118.]])\n"
            "demo_labels = torch.tensor([6, 7, 6])\n"
            "for var in ('T0', 'T1', 'T2', 'T3'):\n"
            "    _, st = assign_image_targets(demo_boxes, demo_labels, info, shapes, variant=var, k_max=3)\n"
            "    print(f'  {var}: matched={st.matched_gt}/{st.total_gt}, collisions={st.collisions}, positives={st.total_positives}')"
        ),
        new_markdown_cell("## 3. H3 — Nghiên cứu Ablation có kiểm soát (T0–T3) & Learning Curves"),
        new_code_cell(
            "print('=== Screening Seed 42 (COCO 4k/1k, 640x384, TPNet-S) ===')\n"
            "for var in ('T0', 'T1', 'T2', 'T3'):\n"
            "    s = h3['screening_seed42'][var]\n"
            "    m = s['metrics']\n"
            "    ast = s['assignment_stats']\n"
            "    print(f\"{var}: AP50={m['macro_ap50']:.4f} | AP50:95={m['macro_ap50_95']:.4f} | Rec={m['macro_recall']:.4f} | Prec={m['macro_precision']:.4f} | Cov={ast['coverage_rate']:.4f} | Coll={ast['collision_rate']:.4f} | {s['elapsed_sec']:.1f}s\")\n\n"
            "print('\\n=== Multi-seed Summary (seeds 42, 43, 44) ===')\n"
            "print(json.dumps(h3.get('multiseed_summary', {}), indent=2))\n\n"
            "# Plot T0-T3 training loss and validation AP50 learning curves\n"
            "fig, axes = plt.subplots(1, 2, figsize=(12, 4))\n"
            "for var in ('T0', 'T1', 'T2', 'T3'):\n"
            "    p = Path(f'runs/m2h/h3/{var.lower()}_s42/curves.csv')\n"
            "    if p.exists():\n"
            "        rows = list(csv.DictReader(p.open()))\n"
            "        eps = [int(r['epoch']) for r in rows]\n"
            "        losses = [float(r['train_loss']) for r in rows]\n"
            "        axes[0].plot(eps, losses, label=var)\n"
            "        veps = [int(r['epoch']) for r in rows if r['val_macro_ap50']]\n"
            "        vaps = [float(r['val_macro_ap50']) for r in rows if r['val_macro_ap50']]\n"
            "        axes[1].plot(veps, vaps, marker='o', label=var)\n"
            "axes[0].set_title('H3 Train Loss (Seed 42)'); axes[0].set_xlabel('Epoch'); axes[0].set_ylabel('Loss'); axes[0].legend(); axes[0].grid(True, alpha=0.3)\n"
            "axes[1].set_title('H3 Val Macro AP50 (Seed 42)'); axes[1].set_xlabel('Epoch'); axes[1].set_ylabel('AP50'); axes[1].legend(); axes[1].grid(True, alpha=0.3)\n"
            "plt.tight_layout(); plt.show()"
        ),
        new_markdown_cell("## 4. H4 — Mở rộng dữ liệu/độ phân giải (T4–T6), Chuyên biệt hóa Biển/Đèn & LightCNN"),
        new_code_cell(
            "print('General scaling (T4/T5/T6):')\n"
            "for k, v in h4.get('general_scaling', {}).items():\n"
            "    print(f\"  {k}: val_AP50={v['best_val_macro_ap50']} | params={v['params']:,} | {v['elapsed_sec']}s | VRAM={v['peak_reserved_mib']} MiB\")\n"
            "print('\\nSign specialist (GTSDB 480/120):', json.dumps(h4.get('sign_specialist', {}), indent=2))\n"
            "print('\\nLight specialist (Bosch expanded):', json.dumps(h4.get('light_specialist', {}), indent=2))\n"
            "print('\\nLightCNN H4 (3 seeds):', json.dumps({k: v for k, v in h4.get('lightcnn_h4', {}).items() if k != 'seeds'}, indent=2))"
        ),
        new_markdown_cell("## 5. H5 — Kết quả xác nhận độc lập Paired (TPNet M2-H vs M2-R trên cùng cohort mới)"),
        new_code_cell(
            "print('Freeze commit:', h5['freeze_commit'])\n"
            "print('Cohorts:', h5['cohorts'])\n"
            "print(json.dumps(h5['summary_comparison'], indent=2))\n\n"
            "# Bar chart comparing M2-R vs TPNet M2-H on confirmation\n"
            "sc = h5['summary_comparison']\n"
            "labels = ['COCO 6-cls AP50', 'COCO 6-cls Recall', 'GTSDB Sign AP50', 'GTSDB Sign E2E Rec', 'Bosch Light AP50', 'Bosch Light E2E Rec']\n"
            "m2r_vals = [\n"
            "    sc['coco_6class']['m2r_ref_pretrained']['macro_ap50'] or 0,\n"
            "    sc['coco_6class']['m2r_ref_pretrained']['macro_recall'] or 0,\n"
            "    sc['gtsdb_sign']['m2r_ap50'] or 0,\n"
            "    sc['gtsdb_sign']['m2r_e2e_recall'] or 0,\n"
            "    sc['bosch_light']['m2r_ap50'] or 0,\n"
            "    sc['bosch_light']['m2r_e2e_recall'] or 0,\n"
            "]\n"
            "tp_vals = [\n"
            "    sc['coco_6class']['tpnet_m2h_scratch']['macro_ap50'] or 0,\n"
            "    sc['coco_6class']['tpnet_m2h_scratch']['macro_recall'] or 0,\n"
            "    sc['gtsdb_sign']['tpnet_ap50'] or 0,\n"
            "    sc['gtsdb_sign']['tpnet_e2e_recall'] or 0,\n"
            "    sc['bosch_light']['tpnet_ap50'] or 0,\n"
            "    sc['bosch_light']['tpnet_e2e_recall'] or 0,\n"
            "]\n"
            "x = np.arange(len(labels)); w = 0.35\n"
            "fig, ax = plt.subplots(figsize=(11, 4.5))\n"
            "ax.bar(x - w/2, m2r_vals, w, label='M2-R Reference (Pretrained)')\n"
            "ax.bar(x + w/2, tp_vals, w, label='TPNet M2-H (Scratch Own Model)')\n"
            "ax.set_xticks(x); ax.set_xticklabels(labels, rotation=20, ha='right')\n"
            "ax.set_ylim(0, 1.05); ax.set_ylabel('Score'); ax.set_title('Paired Fresh Confirmation: M2-R vs TPNet M2-H (RTX 5060 Ti)')\n"
            "ax.legend(); ax.grid(axis='y', alpha=0.3)\n"
            "plt.tight_layout(); plt.show()"
        ),
        new_markdown_cell("## 6. H6 — Hiệu năng REST API trên Desktop RTX 5060 Ti"),
        new_code_cell(
            "for name, b in rt['benchmarks'].items():\n"
            "    print(f\"{name}: P50={b['http_p50_ms']}ms | P95={b['http_p95_ms']}ms | FPS={b['throughput_fps']} | VRAM_res={b['peak_reserved_mib']}MiB | RSS={b['process_rss_gib']}GiB\")"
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
