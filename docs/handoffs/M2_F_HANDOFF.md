# M2-F Handoff — Final Model Optimization (Quality-First + Hardware-Aware)

**STOP_FOR_M2_F_REVIEW** · Linux Desktop (i5-14600KF, RTX 5060 Ti 16 GB, RAM 32 GB) · 2026-12-09 ICT

Nhánh triển khai: `feat/m2-f-final-model` · Đặc tả nguồn: `942fc5df58c930f6fde8906c08e98b873f7b53f3` · Parent M2-H: `fdd44559fad6aad14dafdb5ef43f11e1fecfedef` · Freeze bất biến fail-closed trước confirmation: **`3c3c8a819400a2b34b91437be7f6dc9c26ca5562`**.

Toàn bộ bộ mô hình cuối cùng của profile **`m2f`** (**TPNet-M Quality General**, **TPNet-Sign**, **TPNet-Light Quality**, **SignCNN E3 seed 44**, **LightCNN F3**) kế thừa **100% từ trọng số tự huấn luyện từ scratch của nhóm** (`external_pretrained: false`), không có bất kỳ pretrained backbone/detector ẩn nào. **TPNet-Sign** và **SignCNN E3** được giữ nguyên hoàn toàn từ M2-H/M1 (`20/20` khớp tuyệt đối trên golden dev).

---

## 1. Trạng thái các mốc F0–F5

| Mốc | Trạng thái | Tóm tắt kết quả & bằng chứng |
|---|---|---|
| **F0** | **PASS** | Kiểm toán đủ 5/5 checkpoint M2-H + 5/5 local H4 receipts + 13/13 published receipts; ghi nhận minh bạch các bản vá sau freeze của H. Tối ưu phần cứng RTX 5060 Ti (`torch.compile` + CPU-worker target assignment + vectorized FP32 loss + fused AdamW + cuDNN benchmark): tốc độ `TPNet-M @ 960×576` tăng từ **`35.83 → 85.38 img/s`** ở pilot (**2.38×**) và đạt **`134 img/s`** khi train thực tế (**3.6×** M2-H), đồng thời giảm peak VRAM reserved hơn 50% (`11,412 → 4,930 MiB`). [Audit](../../results/m2f/f0_integrity_audit.json) · [Hardware Profile](../../results/m2f/f0_hardware_profile.json) |
| **F1** | **PASS** | Mở rộng COCO `train2017` lên **29.400 ảnh train** (0 lỗi tải qua official S3 HTTPS) + giữ nguyên **1.000 ảnh `coco_dev_1k`**. Sau khi kiểm toán thấy `val2017` cạn 0 ảnh chưa chạm tới cho `bicycle/bus/motorcycle` (do 1.714 ID lịch sử), đã trích trước **600 ảnh confirmation mới cân bằng đủ 6 lớp** (`person: 2305, car: 985, truck: 238, motorcycle: 233, bicycle: 181, bus: 145` + 48 ảnh âm) hoàn toàn rời rạc khỏi M2-H 12k, M2-F 29.4k và `coco_dev_1k`, khóa trước khi train F2. [F1 Audit](../../results/m2f/f1_dataset_audit.json) |
| **F2** | **PASS** | Phân tích lỗi dev cho thấy tương quan score–IoU rất yếu (đặc biệt `truck = 0.073`, `motorcycle = 0.297`). Bổ sung **IoU-Quality Head** (97 tham số) vào `TPNet-M`, nạp toàn bộ trọng số M2-H, sửa lỗi clipped-box thành ignore, huấn luyện 25 epoch (1 seed `42`) trên 29.400 ảnh ở `960×576`. Dev Macro AP50 tăng **`51.71% → 53.16%`** (`qual_beta=1.0`), Dev Macro Precision tăng vọt **`52.66% → 66.69%`** (+14.03 pts). [Error Audit](../../results/m2f/f2_dev_error_analysis.json) · [F2 Results](../../results/m2f/f2_general_results.json) |
| **F3** | **PASS** | Fine-tune **TPNet-Light** từ M2-H với IoU-Quality Head + oversampling tile đỏ/vàng/siêu nhỏ (19.087 tile, 12 epoch / 7.164 bước / **`1.497,41s`** thực tế theo [f3_light_curves.csv](../../results/m2f/f3_light_curves.csv); ghi nhận `elapsed_sec=0.0` trong `f3_light_results.json` là do lượt resume bắt đầu ở `start_epoch=12` sau khi sửa tie-break rút ROI). Bosch dev AP50 **`85.03% → 86.63%`** (`AP50:95` `42.66% → 45.28%`), Localization Recall **`77.20% → 86.82%`**. Rút ROI thật + hard negatives từ detector trên 2.070 ảnh Bosch TRAIN để fine-tune **LightCNN F3** (CARLA val retention `0.90+`, ngưỡng riêng từng màu). [F3 Results](../../results/m2f/f3_light_results.json) |
| **F4** | **PARTIAL** *(Bosch fresh test `BLOCKED_ZENODO_403`)* | Đẩy freeze commit bất biến `3c3c8a819400a2b34b91437be7f6dc9c26ca5562` và kiểm định độc lập trực tiếp từ `git show` bằng [audit_closure.py](../../project3_ml/m2f/audit_closure.py) → `PASS` (5/5 checkpoint, 5/5 file mã nguồn đóng băng và tính rời rạc 29.400/1.000/600 khớp 100%). Hoàn tất paired confirmation trên **600 ảnh rời rạc từ COCO `train2017`** (không phải `val2017`), **20/20** Sign parity, và paired **diagnostic** trên 732 ảnh Bosch dev (Zenodo test tiếp tục trả `HTTP 403`). [Freeze](../../results/m2f/freeze.json) · [Confirmation](../../results/m2f/confirmation.json) · [Closure Audit](../../results/m2f/closure_audit.json) |
| **F5** | **PASS** | Tích hợp profile **`m2f`** ([m2f_runtime.py](../../perception_core/m2f_runtime.py) + [traffic.py](../../project1_api/traffic.py)), bảo toàn `m2/m2r/m2h`. Benchmark **Uvicorn TCP loopback HTTP thật** (100 lượt, warmup 12, cold thật): `m2f` nhanh hơn `m2h` (**P50 `152.7 ms` vs `162.2 ms`**, **P95 `175.6 ms` vs `182.4 ms`**, **`7.43 FPS`**). **55/55 pytest PASS**, Notebook 12 cell thực thi `PASS` (`1.78s`). [Runtime](../../results/m2f/runtime.json) · [Notebook](../../results/m2f/notebook.json) |

---

## 2. Kết quả Paired Confirmation F4 (M2-F vs M2-H trên cùng RTX 5060 Ti)

| Hạng mục | Cohort | M2-H Baseline (Scratch) | **M2-F Final (Scratch)** | Đánh giá mục tiêu |
|---|---|---:|---:|---|
| **COCO 6-lớp Macro AP50** | 600 ảnh mới rời rạc từ `train2017` | 51.42% | **53.76%** *(+2.33 pts)* | Cải thiện rõ |
| **COCO 6-lớp Macro AP50:95** | 600 ảnh mới rời rạc từ `train2017` | 29.14% | **31.61%** *(+2.48 pts)* | Cải thiện rõ |
| **COCO 6-lớp Macro Precision** | 600 ảnh mới rời rạc từ `train2017` | 49.17% | **64.83%** *(+15.66 pts)* | **PARTIAL/FAIL** *(mục tiêu ≥ 75%; `person` 80.2%, `car` 74.0%, `motorcycle` 73.3%, `bus` 71.3%)* |
| **COCO 6-lớp Macro Recall** | 600 ảnh mới rời rạc từ `train2017` | 55.38% | **50.01%** *(F1: 52.1% → 56.5%)* | **PARTIAL/FAIL** *(mục tiêu ≥ 75%; đánh đổi -5.4 pts recall lấy +15.7 pts precision)* |
| **Bosch Light AP50** | 732 ảnh dev *(diagnostic; test BLOCKED Zenodo 403)* | 85.03% | **86.75%** *(+1.72 pts)* | *(Fresh test BLOCKED)* |
| **Bosch Light Loc / E2E Recall** | 732 ảnh dev (1,237 R/Y/G) | 77.20% / 60.31% | **83.19% / 64.51%** *(+6.0 / +4.2 pts)* | *(Yellow `10→22/75`, Red `189→225/453`, Green `547→551/709`)* |
| **Bosch Light E2E / Accepted Precision** | 732 ảnh dev (1,237 R/Y/G) | **62.58% / 81.35%** | **56.04% / 78.85%** *(-6.5 / -2.5 pts)* | *(Ghi nhận trung thực đánh đổi Precision khi tăng Recall định vị & trạng thái)* |
| **Bosch `red → green`** | 453 GT đèn đỏ trên 732 dev | 0 / 453 | **0 / 453** | **PASS (diagnostic)** |
| **GTSDB Sign Parity** | 20 ảnh golden dev (không test) | 20 / 20 | **20 / 20 khớp tuyệt đối** | **PASS** *(giữ nguyên M2-H: AP50 99.55%, E2E 94.59%)* |

---

## 3. Benchmark Uvicorn TCP Loopback HTTP thật (RTX 5060 Ti 16 GB)

Đo qua socket TCP thật (`127.0.0.1` bằng `httpx` tới tiến trình `uvicorn`), 12 warmup + 100 request tuần tự trên 15 ảnh dev đa nguồn:

| Profile | Load server | True Cold HTTP | HTTP P50 | HTTP P95 | FPS | Device VRAM | Server RSS |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`m2f` (CUDA)** | 1.61 s | 400.3 ms | **152.7 ms** | **175.6 ms** | **7.43** | 1,723 MiB | 2.14 GiB |
| `m2h` (CUDA) | 1.85 s | 400.4 ms | 162.2 ms | 182.4 ms | 7.09 | 1,699 MiB | 2.09 GiB |

---

## 4. Model Lineage & SHA-256 (Khớp 5/5 với Freeze `3c3c8a819400a2b34b91437be7f6dc9c26ca5562`)

- `checkpoints/m2f/tpnet_m_general_f2.pt`: `2767231c0bdef6498574216ba16d956e5465f3062259eec02f2c7a6bdd13e1ca` *(từ `tpnet_m_coco12k_960.pt`, 25 ep / 20.425 bước / 5.648,02s)*
- `checkpoints/m2h/h4/tpnet_sign_1280.pt`: `d4f8456d90e4a30d1f52147c5b2c776de9dc7e52c2e4b299103dde74d5f3b262` *(giữ nguyên M2-H)*
- `checkpoints/m2f/tpnet_light_f3.pt`: `ccbebc6e534c7392ebb3eb3968a2f7e3384c88a8a7fcf2c5a3dd86db89ddaf53` *(từ `tpnet_light_tiled.pt`, 12 ep / 7.164 bước / 1.497,41s)*
- `checkpoints/m1/sign.pt`: `ac23387a5e1fb4cc9d0c34c42d5a3eaf9a22c2d7714ce1631f3bfd7ae16a208c` *(SignCNN E3 seed 44 giữ nguyên)*
- `checkpoints/m2f/lightcnn_f3.pt`: `27246855e32af76c456883feb6456d916351c8b430d3fdbcb71eaf50bb916318` *(từ `lightcnn_h4_s44.pt`)*

---

## 5. Khởi chạy API profile `m2f` cho giai đoạn M3

```bash
TRAFFIC_PERCEPTION_PROFILE=m2f TRAFFIC_M2_DEVICE=cuda \
  .venv-ml-linux/bin/python -m uvicorn project1_api.app:app --host 127.0.0.1 --port 8000
```

Toàn bộ chỉ mục bằng chứng nằm tại [results/m2f/summary.json](../../results/m2f/summary.json), kiểm toán đóng gói tại [results/m2f/closure_audit.json](../../results/m2f/closure_audit.json), learning curves thực tế tại [f2_general_curves.csv](../../results/m2f/f2_general_curves.csv) & [f3_light_curves.csv](../../results/m2f/f3_light_curves.csv), và notebook cuối cùng tại [project3_ml/notebooks/m2f_final_model.ipynb](../../project3_ml/notebooks/m2f_final_model.ipynb). Hai gói cục bộ phục vụ chuyển sang Windows (kèm script khôi phục an toàn không ghi đè file khác hash): `_handoff/TrafficPerception_M2F_Model_Bundle.zip` và `_handoff/TrafficPerception_M2F_Training_Receipts_Bundle.zip`.
