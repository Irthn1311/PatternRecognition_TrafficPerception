# M2-R handoff

**STOP_FOR_M2_R_REVIEW** · Windows laptop · 2026-12-08 ICT

Nhánh `feat/m2-r-perception-refinement` triển khai đặc tả `d666fdda3c1539c1295b16465d07f177c411fc8b`. R0 dùng đúng engine và checkpoint đã đóng băng ở M2 `c3e88364c37cae7e1d355f44df2aeb7cf3773ef2`. SignCNN E3 seed 44 giữ nguyên SHA-256 `ac23387a5e1fb4cc9d0c34c42d5a3eaf9a22c2d7714ce1631f3bfd7ae16a208c`.

Freeze `c195a8f587eae595ce2350780df81cf2a2df040d` đã có trên GitHub trước khi tải pixel confirmation. Bundle chọn Faster R-CNN MobileNetV3-Large FPN, R2b, R3a và LightCNN thích nghi seed 44. Freeze chứa seed và cấu hình thông qua receipt huấn luyện, SHA-256 checkpoint, ngưỡng, transform, profile và hash của cohort. [Freeze](../../results/m2r/freeze.json)

| Tiêu chí | Trạng thái thực thi | Kết quả |
|---|---|---|
| R0 | PASS | Replay D0 development, xác minh artifact M2 và E3, audit cohort và pilot CUDA. Không có giao SHA-256 với development hoặc held-out M2 ở ba cohort mới. |
| R1 | PASS | Faster runtime cải thiện macro recall và AP. Person/motorcycle qua guard, macro FP/ảnh giảm trên confirmation. |
| R2 | PASS | Hoàn thành R2a và R2b. R2b cải thiện localization và E2E với E3 đóng băng. Mục tiêu tuyệt đối còn thiếu. |
| R3 | PASS | Hoàn thành detector đèn riêng và ba seed LightCNN. Cải thiện localization và E2E. Recall đèn đỏ ngoài oracle và precision full-frame còn yếu. |
| R4 | PASS | Tách ngân sách ROI, quản lý clock domain, tracker theo quan sát và chạy API thật trên CPU/CUDA. Độ trễ chuyển trạng thái thực `NOT_RUN` vì cohort không có event đủ điều kiện. |
| R5 | PASS | Freeze trước confirmation, hoàn thành paired replay trên ba cohort mới. `IMPROVEMENT_CONFIRMED` cho số đo đã nêu. Chất lượng kỹ thuật chung `PARTIAL`. |

**M3_IMAGE_API_READY** đạt trong phạm vi endpoint ảnh và registry sau review. M4 scenario-specific `NOT_RUN`, M5 `BLOCKED` cho đến khi có kiểm chứng M4. D2 detector hợp nhất `NOT_RUN`. SHA của bàn giao là HEAD remote nhánh M2-R. [Summary](../../results/m2r/summary.json) · [Hồi quy 41 test](../../results/m2r/regression.json)

## Quyết định trên development

- COCO 153 ảnh. D0 exact có macro recall sáu lớp **0,3436**, macro FP/ảnh **0,3159** và P95 detector có đồng bộ theo stage **181,1 ms**. Nhánh SSD lọc lớp sớm đạt **0,3631** và **77,0 ms**, nhưng không qua guard. Faster runtime đạt **0,5725**, **0,1993** FP/ảnh và **68,4 ms**. Ranked Faster dùng score floor 0,005 và tối đa 200 box, runtime dùng 0,12 và 100 box. Ranked AP và điểm vận hành được ghi riêng. Trên đúng 90 ảnh development gốc, replay CUDA của SSD lệch AP50 tối đa 0,0029 so với số M2 CPU. P50 decode/NMS SSD **87,5 ms** và P50 backbone/head **37,2 ms**. [General detector](../../results/m2r/general.json)
- GTSDB 90 ảnh. D1 gốc đạt AP50 **0,3108**, R2a **0,5450**, R2b **0,7519**. R2b ghép letterbox lớn hơn, GIoU và jitter sáng/tương phản, nên số đo thuộc về recipe kết hợp. Fine đúng **29/127 → 75/127** trên full-frame. Hình bbox target và các ảnh overlay development có hash trong bằng chứng local. [R2a](../../results/m2r/r2a.json) · [R2b](../../results/m2r/r2b.json) · [Full-frame development](../../results/m2r/fine_development.json)
- Bosch 100 ảnh. AP50 detector đèn **0,0056 → 0,5491**. Hai tile 704×704 phủ hết ảnh với chồng lấn 12% chiều rộng, sau đó ghép NMS. Trong 720 tile train có 1.863 target, 181 target có min side dưới 4 px ở đầu vào và 42 box cắt tại biên tile bị loại vì thiếu phần nhìn thấy. Full-frame đúng **4/196 → 67/196**. [R3a](../../results/m2r/r3a.json) · [Full-frame development](../../results/m2r/fine_development.json)
- LightCNN thích nghi trên crop Bosch, giữ stats CARLA và mẫu reject từ CARLA train. Ba seed 42/43/44 cho macro-F1 oracle thực **0,8764 / 0,8719 / 0,8795**, baseline **0,5579**. Seed 44 qua guard với ngưỡng 0,95, chấp nhận đúng 117/196 GT actionable, false accept 3/51 non-actionable và red→green 0/69. CARLA validation macro-F1 giảm **0,9489 → 0,7510**. Profile M2 vẫn có thể dùng cho đối chứng simulator. [Light adaptation](../../results/m2r/light_adaptation.json)

## Tài nguyên huấn luyện

Laptop i7-12700H, RAM 16 GB, RTX 3050 Ti Laptop 4 GiB, driver 576.52. Giữ `.venv-ml` với Python 3.10.21, PyTorch 2.9.1+cu128, Torchvision 0.24.1+cu128 và `.venv-world` riêng. Trước lượt confirmation còn khoảng 133 GiB trống. Pilot batch 2 và 4 đều PASS với ảnh thật. Các lượt detector chạy tuần tự với AMP FP16, đánh giá FP32. [Preflight](../../results/m2r/preflight.json)

| Lượt | Ảnh đầu vào | Batch | Epoch đã chạy / epoch chọn | Bước thử cập nhật | Train và validation | PyTorch reserved đỉnh |
|---|---|---:|---:|---:|---:|---:|
| R2a | 640×384 | 4 | 13 / 7 | 1.040 | 190,2 s | 188 MiB |
| R2b | 960×576 | 4 | 18 / 16 | 1.440 | 461,9 s | 422 MiB |
| R3a | Hai tile 704×704 | 4 | 11 / 5 | 1.980 | 580,2 s | 378 MiB |

Thời gian là tổng các epoch trong receipt. LightCNN chạy 27,1 s qua ba seed và peak reserved 122 MiB. RSS tiến trình detector đạt khoảng 2,25 GiB. R2b ghi nhận optimizer state cuối ở bước 1.439–1.440. PyTorch báo phép backward adaptive average pooling CUDA có tính không tất định dù seed cố định. Trong 2.151 mẫu GPU device-wide cách nhau khoảng một giây từ cuối R2a đến smoke render, mức cao nhất là **3.677/4.096 MiB** và **65 °C**. GTSDB bị giới hạn bởi tốc độ tải archive của nhà cung cấp. [Tài nguyên](../../results/m2r/resources.json)

## Dữ liệu và quy tắc đo

| Nguồn | Train | Development | Confirmation | Tách tập |
|---|---:|---:|---:|---|
| GTSDB | 320 | 90 | 120 | ID 0–599 được chia theo block 10 ảnh, giữ các nhóm development cũ. Confirmation lấy trong ID 600–899, loại 64 ID M2 từng dùng. |
| COCO val2017 | Dùng weights pretrained | 153 | 162 | Development gồm 90 ảnh cũ và 63 ảnh mới. Confirmation loại cả 198 ID M2 đã dùng và toàn bộ development. |
| Bosch | 500 | 100 | 84 | Train và development lấy từ official train theo recording path và block thời gian đệm. Confirmation gồm bảy block 12 frame từ official test, cách 70 ID cũ hơn 150 frame. |

Cohort và mục tiêu được push ở `977789e301cf4fb0606b4aa29decf984b2f00868`. Hai máy chủ của GTSDB đều hết 35 giây cho một phép thử HTTP Range 4 MiB. Commit `7adf4e9e68587d24c798c7144000e0b3b7275fd1` khóa hạn ngạch theo block trước khi huấn luyện R2. Train đạt 2,5 lần số ảnh M2 và có 466 box. Confirmation sử dụng 120 trong 236 ID còn khả dụng. Mỗi ảnh tải riêng từ archive có CRC và SHA-256. [Cohort](../../results/m2r/cohorts.json) · [Hạn ngạch](../../results/m2r/acquisition.json) · [Data audit](../../results/m2r/data_audit.json)

Bosch confirmation có 73 nhãn green, 5 red, 14 off, 8 box occluded và 24 ảnh trống. Yellow không có support trong các block đủ điều kiện. Bosch giữ off và arrow trong localization. LightCNN đưa off, arrow và các trạng thái kết hợp vào lớp không hành động. Detector đèn bỏ ảnh train hoàn toàn không có box vì độ đầy đủ nhãn không chắc chắn, nhưng giữ tile nền từ cảnh có annotation. Ảnh Bosch, annotation nguồn và checkpoint học từ Bosch lưu local theo phạm vi nghiên cứu phi thương mại. COCO có benchmark overlap với pretrained, vì các trọng số Torchvision từng được đánh giá trên COCO. Disjoint ID và block chỉ là proxy độc lập thu thập. [Bosch Small Traffic Lights Dataset](https://zenodo.org/records/12706046) · [Torchvision Faster R-CNN MobileNetV3 FPN](https://docs.pytorch.org/vision/main/models/generated/torchvision.models.detection.fasterrcnn_mobilenet_v3_large_fpn.html)

AP dùng proposal đã xếp điểm và COCOeval. Điểm vận hành áp ngưỡng đóng băng, IoU ≥0,5, xử lý crowd theo hợp đồng evaluator M2. E2E dùng box nguyên pixel của API. Precision chính giữ mẫu số của M2, gồm cả abstention và loại các match với nhãn ngoài taxonomy. Báo cáo thêm precision trên mọi đầu ra đã chấp nhận, kể cả lỗi off/unsupported, cùng số đúng và độ phủ. Các phép đo paired dùng cùng ảnh, FP32 và cùng laptop. Chính sách resize riêng của từng adapter ghi trong freeze. Bootstrap lấy lại mẫu theo proxy ảnh hoặc block khi có đủ nhóm. Bosch dùng số đếm mô tả theo block.

## Kết quả paired trên confirmation

| Phép đo | R0 M2 | M2-R | Mục tiêu |
|---|---:|---:|---|
| COCO 6 lớp người và phương tiện, macro recall | 34,24% | **49,44%** | PASS, qua guard |
| COCO 6 lớp, macro AP50 / AP50:95 | 0,3880 / 0,2357 | **0,5955 / 0,3465** | Tăng cả sáu AP50 |
| GTSDB sign, AP50 / AP50:95 | 0,2372 / 0,0531 | **0,7683 / 0,3160** | Định vị cải thiện |
| GTSDB sign, fine recall / precision | 24/135 / 24/57 | **79/135 / 79/117** | FAIL mục tiêu 60% / 70%. Đạt 58,52% / 67,52%. |
| Bosch light, AP50 / AP50:95 | 0,0052 / 0,0009 | **0,4471 / 0,1000** | Định vị cải thiện |
| Bosch light, fine recall / precision | 0/78 / 0/197 | **36/78 / 36/72** | FAIL mục tiêu 50% / 70%. Đạt 46,15% / 50,00%. |

COCO macro FP/ảnh giảm **0,5494 → 0,2233**. Người đi bộ tăng recall 174/462 → 267/462, FP 412 → 112. Xe máy tăng recall 39/84 → 43/84, FP 15 → 8. Xe buýt và xe tải tăng recall kèm giảm precision. Bootstrap paired 2.000 lần cho macro recall bảy lớp COCO gồm sáu lớp này và STOP cho mức tăng 16,76 điểm phần trăm, khoảng percentile 95% **11,88–21,75 điểm**. [Confirmation](../../results/m2r/confirmation.json)

GTSDB detector riêng có **32/25/103 → 89/21/46** TP/FP/FN tại IoU ≥0,5. Bootstrap theo 30 block cho mức tăng recall 42,22 điểm, khoảng 95% **32,31–51,43 điểm**. Box rộng 16–31 px chỉ đọc đúng 12/43 ở M2-R, so với 67/92 ở nhóm ≥32 px. Oracle E3 giữ **132/135** đúng ở cả hai profile. Khi chỉ đếm đầu ra đã chấp nhận, fine precision mới là **79/84**. [Confirmation](../../results/m2r/confirmation.json)

Bosch detector riêng có **6/191/86 → 43/29/49** TP/FP/FN, gồm localization off. Fine đúng theo chiều rộng nguồn lần lượt **2/18** ở <8 px, **10/24** ở 8–15 px và **24/36** ở 16–31 px. Fine precision trên đầu ra đã chấp nhận **36/60**. Oracle crop có macro-F1 raw red/green **0,8261 → 1,0000**, nhưng raw argmax mới đọc nhầm 12/14 off thành green. Ngưỡng 0,95 loại cả 12 đầu ra đó và trả đúng 64/78 crop actionable. Không quan sát red→green trên 5 GT red. Full-frame M2-R bỏ sót vị trí cả 5 red, còn yellow không có mẫu. [Confirmation](../../results/m2r/confirmation.json)

Bảy block Bosch ở 7,5 Hz có 39 quan sát GT tương thích. R0 abstain 39/39. M2-R raw đúng 17, abstain 22. Fusion đúng 6, abstain 33. Không có chấp nhận sai ở các match đó. Flicker raw 0/6 và filtered 0/4 cặp nhãn liên tiếp hợp lệ. Không có chuyển red↔green theo proxy GT trong các block đã khóa, nên độ trễ chuyển màu trên ảnh thực `NOT_RUN`. Không có GT track ID cho MOT identity. [Confirmation](../../results/m2r/confirmation.json)

## API và hiệu năng

Mỗi backend và profile chạy 12 warmup và 100 mẫu loopback, FP32 batch 1, luân phiên cùng 15 ảnh từ ba cohort. Server dùng hai thread OpenMP/MKL. Benchmark đo trọn HTTP và pipeline. Một lượt tải đồng thời tám request thật sau phép đo tuần tự trả 4×200 và 4×503 ở cả bốn tổ hợp. Dữ liệu sai trả 422, frame trùng trả 409. Kiểm tra reset, cách ly source, stale capture, clock tương lai và `/predict/sign` cùng SHA E3 đều PASS. [Runtime](../../results/m2r/runtime.json)

| Backend | R0 HTTP P50 / P95 | M2-R HTTP P50 / P95 | Server peak RSS R0 → M2-R |
|---|---:|---:|---:|
| CUDA | 193,2 / 268,2 ms | **199,3 / 257,0 ms** | 1,30 → 1,46 GiB |
| CPU | 233,5 / 301,8 ms | **1.557,1 / 1.892,4 ms** | 0,67 → 1,10 GiB |

Trên CUDA, M2-R đạt khoảng 5,04 ảnh/giây trong loopback tuần tự, gần bằng R0. Tổng reserved đỉnh PyTorch tăng **138 → 662 MiB**, còn VRAM device-wide chụp tại cuối lượt tăng **2.125 → 2.755 MiB**. Ba stage detector M2-R có P95 riêng **83,1 / 63,4 / 92,9 ms** theo thứ tự general/sign/light. Trên CPU, riêng Faster R-CNN đã có P95 **1.507,1 ms**, chiếm phần lớn chi phí tăng. Giữ profile M2 cho trường hợp cần phản hồi nhanh hơn trên CPU. Toàn bộ train và benchmark đã hoàn tất trên laptop, không có workload bắt buộc chuyển RTX 5060 Ti. [Runtime](../../results/m2r/runtime.json)

Profile M2-R dự trữ 16 ROI riêng cho biển và 16 ROI riêng cho đèn trước cap 100 box tổng, trả số lượng bỏ qua theo cap, và tách điểm detector khỏi điểm classifier. Fusion mở rộng source ID theo thời gian quan sát tối đa 0,35 s. Đỏ cần một, vàng hai, xanh ba quan sát ổn định. Mất detection, stale hoặc mâu thuẫn xóa phiếu cũ, giữ raw output riêng. [Regression](../../results/m2r/regression.json)

Smoke MetaDrive 0.4.3 render offscreen RGB 640×360 và API CUDA chạy trong hai tiến trình riêng trên RTX 3050 Ti. Chuỗi thay màu đỏ → xanh → vàng → đỏ chỉ dùng nhãn để đối chiếu sau xử lý. Khi khởi động lạnh, request đầu mất 10,51 s từ readback đến client, P95 5,95 s, bỏ 14/24 slot và có hai phản hồi stale. Lượt lặp với 12 ảnh development để warmup API trước khi render đạt P50/P95 **188,0/234,2 ms**, gửi 16/24 slot, bỏ 8/24 slot và không có phản hồi stale. VRAM snapshot là **3.586 MiB**. Kết quả xác nhận hai tiến trình chạy cùng nhau, đồng thời cho thấy lịch yêu cầu 8 Hz vẫn bị hụt frame và chưa đủ cơ sở mở M4. [Cold smoke](../../results/m2r/render_smoke.json) · [Warm smoke](../../results/m2r/render_smoke_warm.json)

## Tái lập

Chạy từ gốc repository với môi trường `.venv-ml` đã có của M2, checkpoint, archive cache hợp lệ và manifest local `datasets/processed/m2r/cohort_annotations.json` đúng hash trong `cohorts.json`. Lượt gốc dùng `python -m project3_ml.m2r.data --plan` và `--bound-sign-acquisition` để tạo các khóa lần đầu. Hai lệnh này từ chối ghi đè khóa đã có. Các binary dataset và checkpoint lưu local. [Summary và chỉ mục hash](../../results/m2r/summary.json)

```powershell
.venv-ml/Scripts/python.exe -m project3_ml.m2r.data coco_dev gtsdb_train gtsdb_dev bosch_train bosch_dev
New-Item -ItemType Directory -Force datasets/downloads/m2r | Out-Null
curl.exe -fLsS -o datasets/downloads/m2r/fasterrcnn_mobilenet_v3_large_fpn-fb6a3cc7.pth https://download.pytorch.org/models/fasterrcnn_mobilenet_v3_large_fpn-fb6a3cc7.pth
.venv-ml/Scripts/python.exe -m project3_ml.m2r.general
.venv-ml/Scripts/python.exe -m project3_ml.m2r.train_light
.venv-ml/Scripts/python.exe -m project3_ml.m2r.train_det r2a
.venv-ml/Scripts/python.exe -m project3_ml.m2r.train_det r2b
.venv-ml/Scripts/python.exe -m project3_ml.m2r.train_det r3a
.venv-ml/Scripts/python.exe -m project3_ml.m2r.audit
.venv-ml/Scripts/python.exe -m pytest -q --tb=short
```

`.venv-ml/Scripts/python.exe -m project3_ml.m2r.evaluate --freeze` chạy một lần tại checkout phát triển để tạo bundle. Để tái kiểm định, dùng worktree tại commit freeze đã push và đúng checkpoint theo hash. Trình đánh giá từ chối ghi đè `confirmation.json`. [Notebook đã chạy](../../results/m2r/notebook.json)

```powershell
$M2rFreezeSha = 'c195a8f587eae595ce2350780df81cf2a2df040d'
.venv-ml/Scripts/python.exe -m project3_ml.m2r.data coco_confirmation gtsdb_confirmation bosch_confirmation --freeze-commit $M2rFreezeSha
.venv-ml/Scripts/python.exe -m project3_ml.m2r.evaluate --confirmation $M2rFreezeSha
.venv-ml/Scripts/python.exe -m project3_ml.m2r.runtime
.venv-ml/Scripts/python.exe -m ipykernel install --prefix .venv-ml --name trafficperception-m2r
$env:MPLCONFIGDIR = (Join-Path (Get-Location).Path 'runs/m2r/mpl')
.venv-ml/Scripts/python.exe -c "import nbformat; from nbclient import NotebookClient; n=nbformat.read('project3_ml/notebooks/m2r_refinement.ipynb',as_version=4); NotebookClient(n,timeout=300,kernel_name='trafficperception-m2r',resources={'metadata':{'path':'.'}}).execute(); nbformat.write(n,'runs/m2r/m2r.executed.ipynb')"
```

Chọn `TRAFFIC_PERCEPTION_PROFILE=m2r` và `TRAFFIC_M2_DEVICE=cuda` hoặc `cpu` rồi chạy `.venv-ml/Scripts/python.exe -m uvicorn project1_api.app:app --host 127.0.0.1 --port 8000`. Profile mặc định `m2` dùng bundle M2. Thiếu checkpoint hoặc sai hash của profile yêu cầu sẽ trả trạng thái unavailable và endpoint full-frame trả 503. `/predict/sign` vẫn dùng artifact M1 có sẵn.

Hai endpoint `/analyze/image` và `/analyze/frame` nhận multipart `file`. Frame dùng metadata JSON gồm `episode_id`, `source`, `frame_id` và `reset` tùy chọn. Với video, đặt `clock_domain=media` và truyền `source_timestamp_s` hoặc `source_fps` để tính thời gian từ số frame. Với mô phỏng live cùng máy, đặt `clock_domain=host_monotonic` và timestamp readback từ `time.monotonic()`. `timing` công bố source timestamp, thời điểm server nhận/xử lý, capture age khi so được đồng hồ và cờ stale. Request thiếu thông tin capture dùng `server_receive` làm mốc fusion và trả capture age `null`. Khi đổi clock domain, reset session trước. API trả raw detection riêng với temporal state.

Lệnh render khi dịch vụ CUDA M2-R chạy tại cổng 8000 là `.venv-world/Scripts/python.exe -m project2_ui.simulator.m2r_combined http://127.0.0.1:8000 --output runs/m2r/render_replay.json`. Lượt warm gửi trước bốn ảnh đầu của mỗi tập COCO, GTSDB và Bosch development qua `/analyze/image`, theo đúng thứ tự trong receipt.
