# M2 handoff

**STOP_FOR_M2_REVIEW** · Windows laptop · 2026-12-08 ICT

Nhánh `feat/m2-traffic-perception` bắt đầu ở đặc tả `dfdcf1a25abc9bc2a47340579dac2f3594047947` trên M1 `44a825a28189a5791c012a54c6db0d506bf9d688`. Freeze checkpoint, manifest, ngưỡng và metric được push tại `da52302aab548f657c55af508bc41e2a101cc5e8` trước khi chạy held-out. SHA của bàn giao là HEAD remote của nhánh M2.

| Tiêu chí | Kết quả | Bằng chứng |
|---|---|---|
| M2.0 | PASS | PyTorch 2.9.1+cu128, torchvision 0.24.1+cu128, CUDA NMS. Đủ 1.968 optimizer step mỗi lượt M1 trên cả 9 trạng thái local. CPU FP32 và CUDA AMP đồng nhất top-1 trên 344 ảnh validation phân tầng, chênh lệch xác suất lớn nhất 0,002760. M1 endpoint 200 với đúng SHA E3 seed 44. [Preflight](../../results/m2/preflight.json) |
| M2.1 | PASS | CARLA prefix-disjoint, COCO, GTSDB và Bosch cohort từ archive chính thức. BDD100K `BLOCKED` ở bước xác thực chứng chỉ HTTPS. COCO cung cấp vật thể/đèn và GTSDB cung cấp generic sign. [Nguồn](../../results/m2/sources.json) · [CARLA](../../results/m2/carla_data.json) · [COCO](../../results/m2/coco_data.json) · [GTSDB](../../results/m2/gtsdb_data.json) · [Bosch](../../results/m2/bosch_data.json) |
| M2.2 | PASS | L0 HSV và ba LightCNN seed 42/43/44 chạy thật trên CARLA. Bosch đánh giá riêng trên crop tương thích. [Validation](../../results/m2/light_validation.json) · [Held-out](../../results/m2/heldout.json) |
| M2.3 | PASS | D0 pretrained COCO, D1 generic-sign MobileNetV3-Small head stride 4. Hai ngân sách D1 so sánh trên development. COCO/GTSDB có AP, precision/recall, hỗ trợ từng lớp và bin kích thước. D2 `NOT_RUN`. [Freeze](../../results/m2/freeze.json) · [Held-out](../../results/m2/heldout.json) |
| M2.4 | PASS phạm vi baseline | Tracker IoU và temporal filter kiểm bằng fixture, REST có session tách biệt và chạy trên 20 frame Bosch liên tiếp. Độ trễ đỏ↔xanh và MOT identity `NOT_RUN` vì thiếu event đủ điều kiện và GT identity. [Tracking](../../results/m2/heldout.json) |
| M2.5 | PASS | Full-frame D0/D1, dedup STOP, E3 và LightCNN trên CPU/CUDA, Uvicorn loopback thật, có endpoint frame tuần tự, fail-closed. [Integration](../../results/m2/integration.json) |
| M2.6 | PASS | 35 test PASS, notebook chạy, các checkpoint, overlay và manifest local có SHA-256. [Summary](../../results/m2/summary.json) · [Notebook](../../results/m2/notebook.json) |

**M2_CORE_READY** đạt trong phạm vi nghiên cứu ảnh và API. **M3** có thể dùng endpoint ảnh/frame và registry sau kiểm định. Khả năng đọc trạng thái đèn nhỏ trên ảnh thực còn hạn chế, như số đo Bosch bên dưới.

## Dữ liệu và freeze

- CARLA 18.201 crop, 32×64, giữ red/yellow/green/unknown/negative riêng. Từ tên tệp thu hồi prefix, cycle và camera, rồi tách trọn prefix. Loại 7 bản pixel trùng và 51 cặp cross-split gần theo dHash/MAE. Split còn 12.786 train, 2.396 val và 2.961 test. Prefix là proxy nhóm thu thập, chưa xác minh độc lập theo tuyến hoặc chuyến. [CARLA v1.0, CC BY 4.0](https://zenodo.org/records/20575485)
- GTSDB FullIJCNN2013 gắn CRC chính xác với 600 file TrainIJCNN và 300 file TestIJCNN đã đổi tên. Standalone `gt.txt` khớp phần ID 0–599 trong Full ZIP. Phép chạy lấy cohort 128 train, 36 validation và 64 holdout. Phân nhóm contiguous block chỉ là proxy cho dữ liệu development. Ảnh không có bbox là âm trong taxonomy được gắn nhãn. GTSDB và GTSRB có miền thu thập chung quanh Bochum, nên cần thận trọng với điểm E3 trên oracle crop. [GTSDB của tác giả](https://doi.org/10.17894/UCPH.358970EB-0474-4D8F-90B5-3F124D9F9BC6)
- COCO dùng 90 ảnh development để chọn ngưỡng và 198 ảnh holdout, chọn theo quota lớp hiếm trước, có ảnh âm theo taxonomy. Pretrained SSDLite dùng COCO và upstream có benchmark trên val2017. Các số đo là cohort cục bộ. Ảnh có mã license riêng, crowd được tính theo COCO. [COCO](https://cocodataset.org/#download) · [Torchvision D0](https://docs.pytorch.org/vision/main/models/generated/torchvision.models.detection.ssdlite320_mobilenet_v3_large.html)
- Bosch official test có 8.334 frame, lấy 70 frame thật gồm 54 crop red/yellow/green cân bằng và clip 20 frame. Có 17 box được đánh dấu occluded trong 140 box của cohort. `off` loại khỏi điểm fine-state tương thích, vẫn là đối tượng đèn cho phép đối chiếu localization. Mỗi member tải từ ZIP chính thức theo HTTP Range và xác minh CRC. Manifest lưu SHA từng ảnh, chưa có SHA archive đầy đủ cho các nguồn tải chọn lọc. [Bosch Small Traffic Lights](https://zenodo.org/records/12706046)

## Kết quả held-out

| Phép đo | Kết quả |
|---|---|
| CARLA 2.961 crop, macro-F1 năm lớp | HSV **0,3817**. LightCNN seed 42/43/44 **0,8896 / 0,9172 / 0,8753**. |
| LightCNN đã chọn, ngưỡng 0,45 | Seed 43 chấp nhận **35,12%** số crop, accuracy **99,13%** trong phần chấp nhận. Có 8 crop unknown/negative được chấp nhận và 1 red thành green. |
| Bosch 54 oracle crop, macro-F1 ba lớp tương thích | HSV **0,5308**, LightCNN **0,6065**. Đo miền thực riêng. |
| D1 generic sign, GTSDB 64 ảnh | **AP50 0,3352**, **AP50:95 0,0846**. Ngưỡng 0,40 cho 24 TP, 19 FP, 53 miss trên 77 GT. Recall bin 16–31 px là 3/18. |
| D0+D1+E3, GTSDB sign full-frame | Định vị **23/77**, nhận đúng fine label **18/77**, precision **18/43**. Oracle ROI 77/77 có nhãn được chấp nhận và đúng trên cohort này. |
| D0+LightCNN, Bosch full-frame | Định vị **1/139** đèn tương thích, nhận đúng **1/139**. Localization đầu vào là giới hạn lớn của đường ống trên cohort này. |

D0 có TP tại ngưỡng đã khóa cho person 244/721, bicycle 15/88, car 94/394, motorcycle 29/87, bus 26/73, truck 11/79, traffic light 19/176 và stop sign 10/25. D0 hỗ trợ STOP theo COCO. D1 chịu trách nhiệm generic sign và được ưu tiên khi hai box chồng IoU ≥0,5. AP và recall từng bin kích thước nằm trong [heldout.json](../../results/m2/heldout.json).

Clip Bosch có **176 detection gắn track, 22 track ID**, với 40 GT đèn tương thích. Full-frame abstain cả 40. Diagnostic oracle localization cùng clip có raw 7 đúng, 5 chấp nhận sai, 28 abstain và 2 lần đổi nhãn hợp lệ liên tiếp. Temporal cho 1 đúng, 5 sai, 34 abstain và 0 lần đổi nhãn hợp lệ liên tiếp. Bộ lọc giảm flicker trong diagnostic này cùng với giảm số nhãn trả được. Red cần 1 quan sát, yellow 2, green 3 trên cùng track. Mất detection hoặc hết tuổi cho trạng thái unknown. Clip và metadata đầy đủ ở [heldout.json](../../results/m2/heldout.json).

## Mô hình, API và tài nguyên

- LightCNN Conv-BN-ReLU 16/32/64, batch 128, 8 epoch mỗi seed, AdamW và CE trọng số căn bậc hai nghịch support. Stats train-only, jitter độ sáng/tương phản giữ hue. L0 chọn ngưỡng trên validation. Ba lượt LightCNN mất tổng cộng **30,37 s** train và validation. Production dùng checkpoint thắng trên validation.
- D1 có pretrained MobileNetV3-Small, letterbox 640×384, focal heatmap, offset/log-size, AMP batch 4. Pilot batch 1/2/4 đều chạy. Ngân sách 24 epoch thắng ngân sách 14 epoch trên dev AP50, lấy checkpoint tốt nhất của lượt 24 epoch. Hai lượt train và validation mất **70,14 s** và **111,15 s**. Peak reserved D1 **188 MiB**. RTX 3050 Ti hoàn tất workload M2 trên laptop.
- `POST /analyze/image` stateless. `POST /analyze/frame` nhận file và metadata JSON gồm `episode_id`, `source`, `frame_id`, `reset` tùy chọn. Frame trùng hoặc lùi trả 409, trường GT trả 422. `/models` công bố SHA, phiên bản, ontology và readiness. `/predict/light` trả trạng thái/actionable label riêng với raw label và score. `/predict/sign` giữ checkpoint E3 seed 44 đã đóng băng.
- Benchmark FP32 batch 1 dùng 12 warmup và 100 mẫu cho mỗi backend. P50/P95 end-to-end HTTP là **188,48/259,40 ms** trên CPU và **160,73/222,30 ms** trên CUDA. Pipeline CUDA trước HTTP đạt **6,27 FPS** theo latency trung bình, peak PyTorch reserved **160 MiB**, snapshot VRAM toàn GPU **2.358 MiB**. Khi đo riêng trên CUDA, D0 có P95 **151,95 ms** và D1 **34,06 ms**, gồm preprocess và postprocess. Loạt loopback có một ảnh STOP trả fine label `Stop`, hai ảnh âm trả danh sách rỗng, cùng các ca miss và false positive lưu trong overlay local. [Integration](../../results/m2/integration.json) · [Detector profile](../../results/m2/detector_profile.json)
- Kết quả phục vụ phân loại ROI và localization 2D. M2 chưa có benchmark range, closed-loop, realtime trong simulator hoặc calibration xác suất.

## Lệnh tái lập

Chạy từ gốc repo, với checkpoint E3 và cache GTSRB validation của M1. Giữ archive, weights và ảnh trong các thư mục local đã ignore.

```powershell
uv pip install --python .venv-ml/Scripts/python.exe --no-deps --index-url https://download.pytorch.org/whl/cu128 torchvision==0.24.1+cu128
uv pip install --python .venv-ml/Scripts/python.exe --no-deps -r project3_ml/requirements-m2.txt
uv pip check --python .venv-ml/Scripts/python.exe

New-Item -ItemType Directory -Force datasets/downloads/m2 | Out-Null
curl.exe -fLsS -o datasets/downloads/m2/bosch_license.pdf https://zenodo.org/records/12706046/files/non-commercial_license.pdf
curl.exe -fLsS -o datasets/downloads/m2/ssdlite320_mobilenet_v3_large_coco-a79551df.pth https://download.pytorch.org/models/ssdlite320_mobilenet_v3_large_coco-a79551df.pth
curl.exe -fLsS -o datasets/downloads/m2/mobilenet_v3_small-047dcff4.pth https://download.pytorch.org/models/mobilenet_v3_small-047dcff4.pth
.venv-ml/Scripts/python.exe -m project3_ml.m2.preflight
.venv-ml/Scripts/python.exe -m project3_ml.m2.lights_data
.venv-ml/Scripts/python.exe -m project3_ml.m2.bosch
.venv-ml/Scripts/python.exe -m project3_ml.m2.detection_data coco
.venv-ml/Scripts/python.exe -m project3_ml.m2.detection_data gtsdb
.venv-ml/Scripts/python.exe -m project3_ml.m2.lights --epochs 8
.venv-ml/Scripts/python.exe -m project3_ml.m2.det_train D0 --device cpu
.venv-ml/Scripts/python.exe -m project3_ml.m2.det_train D1 --device cuda --epochs 24
.venv-ml/Scripts/python.exe -m pytest -q --disable-warnings
```

Tạo freeze bằng `.venv-ml/Scripts/python.exe -m project3_ml.m2.review --device cuda` ở lượt mới. Trình đánh giá chỉ mở held-out sau xác minh commit với nhánh ứng viên trên GitHub. Replay cần checkout sạch của freeze và đúng checkpoint theo SHA đã công bố.

```powershell
.venv-ml/Scripts/python.exe -m project3_ml.m2.evaluate --freeze-commit da52302aab548f657c55af508bc41e2a101cc5e8 --device cuda
.venv-ml/Scripts/python.exe -m project3_ml.m2.integration
.venv-ml/Scripts/python.exe -m project3_ml.m2.profile_detectors

.venv-ml/Scripts/python.exe -m ipykernel install --prefix .venv-ml --name trafficperception-m2
$env:MPLCONFIGDIR = (Join-Path (Get-Location).Path 'runs/m2/mpl')
.venv-ml/Scripts/python.exe -c "import nbformat; from nbclient import NotebookClient; n=nbformat.read('project3_ml/notebooks/m2_traffic_perception.ipynb',as_version=4); NotebookClient(n,timeout=300,kernel_name='trafficperception-m2',resources={'metadata':{'path':'.'}}).execute(); nbformat.write(n,'runs/m2/m2_traffic_perception.executed.ipynb')"
```

Để gọi API, chạy `.venv-ml/Scripts/python.exe -m uvicorn project1_api.app:app --host 127.0.0.1 --port 8000`. Mặc định CPU. Đặt `TRAFFIC_M2_DEVICE=cuda` để chọn CUDA. Gửi ảnh PNG, JPEG hoặc WebP đến `/analyze/image` bằng multipart trường `file`. Nhánh dừng tại `STOP_FOR_M2_REVIEW`.
