# M2-H Handoff — TPNet (Traffic Pyramid Network)

**STOP_FOR_M2_H_REVIEW** · Linux Desktop (i5-14600KF, RTX 5060 Ti 16 GB, RAM 32 GB) · 2026-12-09 ICT

Nhánh triển khai: `feat/m2-h-tpnet` · Đặc tả nguồn: `4b41d274eea9c5abb8da86427f684237163631f6` · Freeze bất biến trước confirmation: **`74099a89f663e21699dda6e7548d4e141a080e6b`**.

Toàn bộ các mô hình chính của M2-H (**TPNet-M General**, **TPNet-Sign**, **TPNet-Light**, **SignCNN E3 seed 44**, **LightCNN H4 seed 44**) đều có nguồn gốc **100% tự thiết kế và huấn luyện từ trọng số ngẫu nhiên (random Kaiming init)** bởi nhóm, không sử dụng pretrained backbone, pretrained detector, pseudo-label teacher hay distillation bên ngoài (`external_pretrained: false` được xác minh trong cả training lẫn runtime).

---

## 1. Trạng thái cổng H0–H6

| Mốc | Trạng thái | Tóm tắt bằng chứng |
|---|---|---|
| **H0** | **PASS** | Khôi phục 8.007 file từ 2 gói migration (`PASS`), 7/7 checkpoint lịch sử khớp SHA-256 (bao gồm SignCNN E3 seed 44 `ac23387a...`). Dựng `.venv-ml-linux` (Python 3.12.3, PyTorch `2.9.1+cu128`, Torchvision `0.24.1+cu128`), xác minh Blackwell `sm_120`, CUDA NMS, FP32/BF16/FP16 forward/backward hữu hạn và cập nhật tham số thực tế. [Preflight](../../results/m2h/desktop_preflight.json) · [Inventory](../../results/m2h/artifact_inventory.json) · [Migration](../../results/m2h/migration_receipt.json) |
| **H1** | **PASS** *(BDD fallback COCO 12k)* | Endpoint BDD100K `dl.cv.ethz.ch` lỗi DNS (`Could not resolve host`) → kích hoạt phương án dự phòng theo đặc tả: **COCO `train2017` 12.000 train / 1.000 dev** (0 lỗi tải), đủ **600 ảnh GTSDB** (`480 train / 120 dev`), mở rộng **Bosch** lên **2.070 train (7.060 box) / 732 dev (1.537 box)**. Pre-register 3 cohort confirmation độc lập loại trừ toàn bộ `DATASET_ACCESS_IDS.json`, không giải mã pixel trước freeze. [H1 Audit](../../results/m2h/h1_dataset_audit.json) · [Pre-registration](../../results/m2h/h1_confirmation_preregistration.json) |
| **H2** | **PASS** | Tự triển khai đầy đủ TPNet (Backbone Residual CNN + GroupNorm/SiLU, Top-Down FPN P2–P5, Shared Decoupled DW+PW Head, FP32 geometry, T0–T3 assignment, Focal+GIoU+SmoothL1 với partial-annotation masking). **51/51 pytest PASS** (41 hồi quy + 10 unit test TPNet), tiny overfit 24 ảnh thật GTSDB đạt **AP50 = 1.0000 / AP50:95 = 0.9703**, resume checkpoint PASS. [H2 Verification](../../results/m2h/h2_verification.json) |
| **H3** | **PASS** | 8 lượt huấn luyện có kiểm soát (COCO 4k/1k, 640×384, TPNet-S 2.11M tham số, 40 epoch): tăng đơn điệu qua từng cơ chế **T0 (`0.0893`) → T1 (`0.2278`) → T2 (`0.2357`) → T3 (`0.2671`, coverage 100%)**. Lặp 3 seed (42/43/44): **T0 `0.0945 ± 0.0045` vs T3 `0.2736 ± 0.0058`** (gấp **2.90×**). [H3 Ablation](../../results/m2h/h3_ablation.json) |
| **H4** | **PASS** | Scaling `T5` (S 640: `0.4244`) → `T4` (S 960: `0.4770`) → `T6` (**TPNet-M 960: `0.5176`**). Chuyên biệt hóa từ checkpoint TPNet-M tự train: **TPNet-Sign** đạt GTSDB dev **AP50 = 96.62%**, **TPNet-Light** đạt Bosch dev **AP50 = 84.95%**. **LightCNN H4** (3 seed) đạt Bosch dev R/Y/G macro-F1 **`0.8510 ± 0.0044`** và khôi phục CARLA val retention lên **`0.9176`** (M2-R cũ là `0.7510`). [H4 Results](../../results/m2h/h4_results.json) |
| **H5** | **PARTIAL** *(Bosch fresh test `BLOCKED_ZENODO_403`)* | Đẩy freeze commit bất biến `74099a89f663e21699dda6e7548d4e141a080e6b` trước khi mở pixel. Hoàn tất paired confirmation sạch trên **500 ảnh COCO `val2017`** và **35 ảnh GTSDB official test**. Tập Bosch official test mới bị chặn `HTTP 403` từ Zenodo (ref `849d4eecf3349c911e93a4d25e6e519a`), được ghi nhận `BLOCKED` rõ ràng và bổ sung đối chiếu paired **diagnostic** trên 732 ảnh Bosch dev (1.537 đèn). [Freeze](../../results/m2h/freeze.json) · [Confirmation](../../results/m2h/confirmation.json) |
| **H6** | **PASS** | Tích hợp profile `m2h` vào `perception_core/tpnet_runtime.py` và FastAPI `project1_api/traffic.py` (giữ nguyên `m2` và `m2r`). Loopback benchmark 100 lượt trên RTX 5060 Ti (`P50 161.5 ms`, `P95 181.3 ms`, `7.14 FPS`, VRAM `870 MiB`), thực thi thành công Notebook nghiên cứu 14 cell (`PASS`), 51/51 pytest `PASS`. [Runtime](../../results/m2h/runtime.json) · [Notebook](../../results/m2h/notebook.json) |

---

## 2. Kết quả Ablation H3 & Scaling H4 (Development)

### H3 — Controlled Ablation (COCO 4k/1k, 640×384, TPNet-S `2,113,668` params, 40 epochs)

| Biến thể | Mô tả | Macro AP50 (s42) | Macro AP50:95 (s42) | Coverage | Collision | 3-seed AP50 (42/43/44) |
|---|---|---:|---:|---:|---:|---:|
| **T0** | P2-only nearest single-positive | 0.0893 | 0.0305 | 99.41% | 0.59% | `0.0945 ± 0.0045` |
| **T1** | Multi-scale P2–P5 (`d = sqrt(wh)`) | 0.2278 | 0.0948 | 99.02% | 0.98% | *(single-seed screening)* |
| **T2** | Short-side-aware P2–P5 | 0.2357 | 0.0983 | 99.02% | 0.98% | *(single-seed screening)* |
| **T3** | Coverage-first bipartite + Multi-positive (`k=3`) | **0.2671** | **0.1170** | **100.00%** | 0.98% *(resolved)* | **`0.2736 ± 0.0058`** |

### H4 — Scaling & Specialists (Dev)

| Thử nghiệm | Kiến trúc / Đầu vào | Dữ liệu | Val AP50 | Val AP50:95 | VRAM đỉnh |
|---|---|---|---:|---:|---:|
| **T5** | TPNet-S (`2.11M`) @ `640×384` | COCO 12k | 0.4244 | 0.2174 | 6,546 MiB |
| **T4** | TPNet-S (`2.11M`) @ `960×576` | COCO 12k | 0.4770 | — | 10,660 MiB |
| **T6** *(selected)* | **TPNet-M (`4.92M`) @ `960×576`** | COCO 12k | **0.5176** | — | 15,208 MiB |
| **TPNet-Sign** | TPNet-M @ `1280×768` *(từ T6)* | GTSDB 480 / 120 | **0.9662** | **0.8311** | — |
| **TPNet-Light** | TPNet-M Tiled `640×640` *(từ T6)* | Bosch 2,070 (11,251 tiles) / 732 | **0.8495** | **0.4266** | — |

---

## 3. Kết quả H5 — Đối chứng Paired (TPNet M2-H vs M2-R trên cùng RTX 5060 Ti)

| Hạng mục | Cohort | M2-R (Pretrained ref) | **TPNet M2-H (100% Scratch)** | Mục tiêu phấn đấu |
|---|---|---:|---:|---|
| **GTSDB Sign AP50** | 35 ảnh official test mới (37 biển) | 77.51% | **99.55%** *(+22.05 pts)* | **PASS** (≥ 90%) |
| **GTSDB Sign E2E Recall** | 35 ảnh official test mới | 64.86% | **94.59%** (35/37, *+29.73 pts*) | **PASS** (≥ 80%) |
| **GTSDB Sign E2E Precision** | 35 ảnh official test mới | 75.00% | **94.59%** *(accepted-only: **100.0%**)* | **PASS** (≥ 85%) |
| **COCO 6-lớp Macro AP50** | 500 ảnh `val2017` mới | 59.50% | **49.49%** | — |
| **COCO 6-lớp Macro Recall** | 500 ảnh `val2017` mới | 52.33% | **52.13%** *(CI95: [-3.04%, +2.54%])* | **FAIL** (mục tiêu ≥ 75%) |
| **COCO 6-lớp Macro Precision** | 500 ảnh `val2017` mới | 73.14% | **49.53%** | **FAIL** (mục tiêu ≥ 75%) |
| **Bosch Light AP50** | 732 ảnh dev *(diagnostic; fresh test BLOCKED Zenodo 403)* | 55.23% | **85.03%** *(+29.80 pts)* | *(Fresh test BLOCKED)* |
| **Bosch Light E2E Recall / Prec** | 732 ảnh dev (1,537 đèn) | 39.13% / 36.67% | **60.31% / 62.58%** *(+21.2 / +25.9 pts)* | *(Fresh test BLOCKED)* |
| **Bosch `red → green`** | 453 GT đèn đỏ trên 732 ảnh dev | 0 / 453 | **0 / 453** | **PASS (diagnostic)** |

**Phân tích trung thực khoảng cách & giới hạn:**
1. **Biển báo GTSDB**: TPNet-Sign + E3 vượt toàn bộ 3 mục tiêu (`99.55% AP50`, `94.59% E2E Recall`, `94.59% E2E Precision`, `100%` accepted precision). Lưu ý số lượng mẫu official test còn hoàn toàn sạch chỉ là **35 ảnh / 37 biển** (do 265/300 ID đã bị loại bảo thủ ở M2/M2-R).
2. **COCO 6 lớp**: TPNet-M tự train từ scratch trên 12k ảnh đạt **Macro Recall ngang ngửa Faster R-CNN pretrained 118k ảnh (`52.13%` vs `52.33%`)** và thắng trên `car`, `truck`, `bicycle`, `motorcycle`, nhưng Macro Precision (`49.53%`) và Recall (`52.13%`) vẫn dưới mốc phấn đấu `75%` do giới hạn dữ liệu scratch 12k ảnh và ngưỡng vận hành `0.20` ưu tiên F1/recall.
3. **Đèn giao thông Bosch**: TPNet-Light + LightCNN H4 cải thiện vượt bậc so với M2-R trên mọi trạng thái (`red`: `189/453` vs `85/453`; `yellow`: `10/75` vs `2/75`; `green`: `547/709` vs `397/709`; `red→green = 0/453`). Tuy nhiên, **fresh confirmation 180 ảnh test bị Zenodo chặn HTTP 403** sau khi tải 2.652 ảnh train, và bản thân tập Bosch official test chỉ còn 0 mẫu yellow dưới mọi buffer ≥ 15 frame.

---

## 4. H6 — Hiệu năng Desktop API & Lineage

Đo loopback 100 lượt tuần tự (warmup 12) trên 15 ảnh dev đa nguồn (5 COCO + 5 GTSDB + 5 Bosch) tại **RTX 5060 Ti 16 GB / i5-14600KF**:

| Profile / Backend | Cold HTTP | HTTP P50 | HTTP P95 | FPS | Peak VRAM (res) | RSS |
|---|---:|---:|---:|---:|---:|---:|
| **`m2h` (TPNet CUDA)** | 84.3 ms | **161.5 ms** | **181.3 ms** | **7.14** | 870 MiB | 2.12 GiB |
| `m2r` (Ref CUDA) | 30.5 ms | 48.6 ms | 60.4 ms | 21.96 | 614 MiB | 2.41 GiB |
| `m2h` (TPNet CPU) | 605.9 ms | 963.0 ms | 1470.2 ms | 1.00 | — | 2.67 GiB |

**Model Lineage & SHA-256 (Freeze `74099a89f663e21699dda6e7548d4e141a080e6b`):**
- `checkpoints/m2h/h4/tpnet_m_coco12k_960.pt`: `1bc7173397900c6bc6bd7f15914afda4f5fa86411160ee6dd5cac7b9b528fbc0` (scratch)
- `checkpoints/m2h/h4/tpnet_sign_1280.pt`: `d4f8456d90e4a30d1f52147c5b2c776de9dc7e52c2e4b299103dde74d5f3b262` (từ TPNet-M scratch)
- `checkpoints/m2h/h4/tpnet_light_tiled.pt`: `8d49405dcf1ba85a2e17c988d75049c498b58b353acbc30ec750b4f00e0b0b8c` (từ TPNet-M scratch)
- `checkpoints/m1/sign.pt`: `ac23387a5e1fb4cc9d0c34c42d5a3eaf9a22c2d7714ce1631f3bfd7ae16a208c` (SignCNN E3 seed 44 đóng băng)
- `checkpoints/m2h/h4/lightcnn_h4_s44.pt`: `cda0d60cd6cb549d39807d03b3c3c0ec9f18a703c7351f531450f3a1c52e38ad` (từ CARLA LightCNN scratch)

---

## 5. Lệnh tái lập & Khởi chạy API TPNet

```bash
# Chạy REST API với bộ mô hình TPNet tự huấn luyện (m2h) trên GPU
TRAFFIC_PERCEPTION_PROFILE=m2h TRAFFIC_M2_DEVICE=cuda \
  .venv-ml-linux/bin/python -m uvicorn project1_api.app:app --host 127.0.0.1 --port 8000

# Kiểm tra readiness & regression tests (51 tests)
curl -fsS http://127.0.0.1:8000/models
.venv-ml-linux/bin/python -m pytest -q
```

Toàn bộ chỉ mục hash nằm tại [results/m2h/summary.json](../../results/m2h/summary.json) và notebook đã thực thi tại [project3_ml/notebooks/m2h_tpnet_research.ipynb](../../project3_ml/notebooks/m2h_tpnet_research.ipynb).
