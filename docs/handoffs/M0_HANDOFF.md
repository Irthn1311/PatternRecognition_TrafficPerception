# M0 handoff

**STOP_FOR_M0_REVIEW** · Windows laptop · 2026-12-08 ICT

Baseline được fast-forward bằng `git merge --ff-only origin/main` từ `838a74e` đến `4e1286030cabd57be61db4a60ddcf301945e9d88` khi working tree sạch. Hai commit triển khai là `972c581715d6cea02b93b14c501f1c1a54c2cad0` và `92119cc746646c8ec3fa9325a4b92c80ce5c3516`. Commit bàn giao là HEAD của nhánh ứng viên `feat/m0-bootstrap`. Kiểm tra SHA công bố bằng `git ls-remote origin refs/heads/feat/m0-bootstrap`.

| Gate | Kết quả | Phạm vi |
|---|---|---|
| `M0_CORE_READY` | PASS | GTSRB thật, train/checkpoint smoke, contract và API thật |
| `M0_WORLD_READY` | PASS | MetaDrive thật, từng actor trên đường thẳng, biển STOP, đèn ba màu, reset và annotation |
| `M0_VISION_ONLY_READY` | PASS | Cặp cùng seed, tư thế và camera cho observation M0, với một actor trong structured context |
| M1 readiness | READY | Có thể bắt đầu E1–E3 trên development split sau kiểm định M0 |
| Desktop transfer | NONE | Laptop hoàn tất workload M0, CUDA PyTorch là blocker cài đặt riêng |

## Ma trận nghiệm thu

| ID | Kết quả | Kiểm chứng |
|---|---|---|
| A01 | PASS | MetaDrive pin `85e5dad`, assets 0.4.3, Python 3.10.21, Panda3D 1.10.16, WGL/OpenGL 4.6 NVIDIA. RGB thật HWC uint8 ở 640×360 và 960×540. Kiểm tra ảnh nhìn xuôi đường, bầu trời ở trên, chữ STOP đọc đúng chiều. Camera gắn ở tư thế người lái. Xem [world 640](../../results/m0/world_640.json). |
| A02 | PASS | Native car, truck, pedestrian và Cyclist có dịch chuyển 0,267 m, 0,270 m, 0,108 m và 0,180 m trong bước Bullet 0,1 s. Cone và barrier tĩnh. Sáu actor có collision shape và thay đổi ảnh khi ẩn. STOP dùng hình tự dựng, render-only. Asset Cyclist là xe đạp không có rider mesh. Motorcycle, bus và mixed scene đầy đủ `NOT_RUN`. Xem [catalog](../../results/m0/asset_catalog.json). |
| A03 | PASS | Đèn native đỏ, vàng, xanh hiện rõ. Native red→green làm thay đổi LiDAR và đổi mask 256→0. Prototype render-only đổi 910 pixel đỏ→xanh và 916 pixel đỏ→vàng tại 640×360. State, 120 tia LiDAR và structured vehicle context của harness bằng nhau ở cả hai cặp. Controller SAC, encoder 409D và closed-loop `NOT_RUN`. Xem [paired observations](../../results/m0/paired_observations.json). |
| A04 | PASS | Một reset đầu và hai reset kế tiếp, mỗi episode có namespace frame riêng. Camera reattach vào ego hiện tại, số camera/sensor/window và số object ổn định, object smoke được thu hồi và engine đóng. GT dùng projection world AABB của mesh, bbox half-open. Kiểm tra trực quan bbox truck, bicycle, STOP và STOP cắt ở mép trái. Hide/show xác nhận đóng góp pixel, bbox vẫn là bao chiếu bảo thủ. Depth/calibration và occlusion benchmark `NOT_RUN`. Xem [scene manifest](../../results/m0/scene_manifest.json), [GT](../../results/m0/gt_annotations.json). |
| B01 | PASS | 43 lớp, 39.209 ảnh official training, 1.307 track. Train 31.379 ảnh/1.046 track, val 7.830 ảnh/261 track, seed 42. Track `33/00019` có 29 ảnh trong bản gốc. Có 0 ảnh invalid và 0 bộ ảnh trùng pixel, 1 cặp dHash trùng được xem trực quan và khác hình xe tải/mép gá biển. Official test 12.630 ảnh được kiểm kê tên ZIP, GT test giữ riêng. Xem [audit](../../results/m0/gtsrb_audit.json). |
| B02 | PASS | CLI và notebook chạy cùng module trên 32 crop thuộc 32 track thật, bốn lớp train, RGB 64×64, AdamW, 80 cập nhật, loss/gradient hữu hạn. Cấu hình 25 cập nhật ban đầu không đạt ngưỡng overfit, sau đó tăng ngân sách smoke. Loss 3,73680 → 0,00622, 32/32 trên batch đã học. Nạp lại checkpoint cho max logit delta 0. Val benchmark, official test và huấn luyện đầy đủ `NOT_RUN`. Xem [SignCNN smoke](../../results/m0/sign_smoke.json). |
| B03 | PASS | CARLA v1.0 có 18.201 dòng khớp ảnh, 5.655 negative, 4.837 unknown, 25 mẫu decode 32×64, một thư mục ảnh và không có split/sequence column. Torchvision COCO SSDLite320 MobileNetV3 Large được chọn làm D0 batch 1, có stop sign, thiếu generic sign. GTSDB standalone GT có 43 ID, 852 box trên 506 ID ảnh trong dải 0–599, với 94 ID không xuất hiện trong bảng. Kiểm tra ghép archive trước khi coi là negatives hoặc dùng vào D1. Inference detector `NOT_RUN`. [Audit nguồn](../../results/m0/source_audit.json). |
| B04 | PASS | Hai dependency lock đã kiểm bằng `uv pip check`. Huấn luyện smoke trên CPU, MetaDrive dùng RTX 3050 Ti. CUDA PyTorch `BLOCKED` do tải wheel chưa hoàn tất trong lượt này. Xem phần tài nguyên và [summary](../../results/m0/summary.json). |
| C01 | PASS | Contract Frame, Detection, DetectionResult, SceneState, Action, DrivingController, SupervisorResult. Fixture kiểm thiếu metadata, bbox/score/action, trạng thái unknown/rejected, dữ liệu từ episode/source khác, future, stale và frame trùng. GT lưu riêng ở evaluator. |
| C02 | PASS | FastAPI `/health`, `/models`, `/predict/sign`. Fixture checkpoint thiếu/hỏng trả 503. Sáu kiểm tra ASGI dùng model thật, top-5 giống inference trực tiếp, upload sai trả 422 và vượt kích thước trả 413. Kiểm thêm Uvicorn loopback với ảnh GTSRB thật. [ASGI evidence](../../results/m0/api_smoke.json), [loopback evidence](../../results/m0/api_loopback.json). |
| C03 | PASS | Fixture synthetic kiểm red hold, giữ steering, giữ can thiệp khi unknown/stale, chỉ nhả với green của cùng signal và reset theo episode. ActionAdapter và DrivingController dùng protocol thay thế được. Closed-loop `NOT_RUN`. |

Domain light cho M2 dùng CARLA để phát triển sau khi điều tra nhóm sequence và dedup. Giữ `unknown` riêng với `not_traffic_light`. Bosch Small Traffic Lights là tập thực để đánh giá held-out. Dùng split gốc, đo crop oracle và full-frame riêng, giữ `off` riêng và báo cáo theo kích thước và occlusion. Tập Bosch dành cho nghiên cứu theo điều khoản công bố. [CARLA v1.0, CC BY 4.0](https://zenodo.org/records/20575485) · [Bosch Small Traffic Lights](https://hci.iwr.uni-heidelberg.de/content/bosch-small-traffic-lights-dataset) · [Torchvision SSDLite](https://docs.pytorch.org/vision/main/models/generated/torchvision.models.detection.ssdlite320_mobilenet_v3_large.html) · [GTSDB archive](https://sid.erda.dk/public/archives/ff17dc924eba88d5d01a807357d6614c/published-archive.html)

## Bằng chứng và tài nguyên

| Workload | Số đo |
|---|---|
| Laptop | i7-12700H, 16.962.281.472 B RAM vật lý, RTX 3050 Ti Laptop 4.096 MiB, driver 576.52. 189.262.958.592 B trống trên D: ở preflight. |
| SignCNN CPU | 32,16 s cho 80 cập nhật, 39,58 s tổng, peak working set 452.653.056 B. |
| SignCNN inference CPU | Batch 1, 10 warmup/30 mẫu, p50 8,23 ms và p95 9,53 ms. Một request ASGI 20,63 ms. |
| World 640×360 | 29,26 capture/s, 42,43 env step/s có image observation, peak working set 5.577.383.936 B, một mẫu VRAM toàn thiết bị 2.448 MiB. |
| World 960×540 | 17,44 capture/s, 23,47 env step/s có image observation, peak working set 5.510.606.848 B, một mẫu VRAM toàn thiết bị 2.510 MiB. |
| World + CPU classifier | 18,85 FPS ở 640×360, p50 20,43 ms và p95 40,18 ms từ lúc đọc xong RGB đến khi có kết quả. Render/readback → fixed ROI PNG → SignCNN qua HTTP loopback, 10 warmup/20 mẫu, peak working set simulator 5.643.149.312 B, một mẫu VRAM 2.451 MiB. [World combined](../../results/m0/world_combined.json). |

Capture benchmark gọi hai lượt render và readback, còn step benchmark dùng image observation của engine. Mẫu VRAM là device-wide snapshot. Dữ liệu này chưa chỉ ra workload M0 cần RTX 5060 Ti. Larger detector và huấn luyện M1 đầy đủ `NOT_RUN`. Chỉ quyết định chuyển máy sau khi profile workload thực.

Nạp PyTorch vào cùng process MetaDrive gặp Windows `WinError 1114` tại `c10.dll`. Phép đo kết hợp dùng hai venv và API qua loopback trên cùng laptop.

`pytest` **17 passed**, gồm contract và supervisor fixture, cùng hai test fixture checkpoint thiếu/hỏng. Starlette cảnh báo về adapter HTTPX của TestClient, cả kiểm tra checkpoint thật và Uvicorn loopback vẫn chạy. Notebook thực thi trên kernel project, bản đã chạy giữ ở `runs/m0/notebook/m0_sign_smoke.executed.ipynb`.

| Artifact local | Dấu vết |
|---|---|
| `datasets/manifests/gtsrb_m0.csv` | SHA-256 `69ed5cbfc991db11bcb76f721d3dd076d00d901d3438580145f8548848df8ab5` |
| `checkpoints/m0/signcnn.pt` | SHA-256 `f3656a905aba0b8ff0b19293c03582215a4536ff03b575ec0588492b902c4411` |
| `runs/m0/gtsrb_montage.png`, cặp dHash, notebook đã chạy | Đường dẫn và SHA-256 trong audit/summary |
| `runs/m0/world_640/`, `runs/m0/world_960/`, `runs/m0/world_combined/` | Raw PNG, overlay và SHA-256 từng file local trong các JSON world. `m0-world-0.png` là RGB raw. `stop_clipped_overlay.png` kiểm clipping. |
| `datasets/downloads/` | SHA-256 của từng ZIP GTSRB, CARLA Light và asset release trong audit/catalog. Archive, checkpoint và PNG chỉ lưu local. |

## Lệnh tái lập

Chạy từ gốc repo. Tạo hai venv Python 3.10.21, chọn đường dẫn interpreter hiện có trên máy. Bản CPU đã xác minh là PyTorch 2.14.1+cpu. Lượt chạy cục bộ tạo `.venv-cpu-local` và copy package CPU từ một cài đặt sẵn sang venv, sau đó cài dependency và kiểm versions. Máy mới có thể cài cùng wheel từ index chính thức.

```powershell
uv venv --python 3.10.21 .venv-cpu-local
uv pip install --python .venv-cpu-local/Scripts/python.exe --no-deps --index-url https://download.pytorch.org/whl/cpu torch==2.14.1+cpu
uv pip install --python .venv-cpu-local/Scripts/python.exe --no-deps -r project3_ml/requirements-m0.txt
uv pip check --python .venv-cpu-local/Scripts/python.exe
uv venv --python 3.10.21 .venv-world
uv pip install --python .venv-world/Scripts/python.exe -r project2_ui/simulator/requirements-m0.txt
uv pip check --python .venv-world/Scripts/python.exe

New-Item -ItemType Directory -Force datasets/downloads | Out-Null
$gtsrb = 'https://sid.erda.dk/public/archives/daaeac0d7ce1152aea9b61d9f1e19370'
foreach ($archive in @('GTSRB_Final_Training_Images.zip','GTSRB_Final_Test_Images.zip','GTSRB_Final_Test_GT.zip')) {
    curl.exe -fLsS --retry 2 -o "datasets/downloads/$archive" "$gtsrb/$archive"
    if ($LASTEXITCODE -ne 0) { throw "Download failed for $archive" }
}
curl.exe -fLsS --retry 2 -o datasets/downloads/carla_traffic_light_dataset.zip https://zenodo.org/records/20575485/files/carla_traffic_light_dataset.zip
curl.exe -fLsS -o datasets/downloads/gtsdb-test-gt.txt https://sid.erda.dk/public/archives/ff17dc924eba88d5d01a807357d6614c/gt.txt
curl.exe -fLsS -o datasets/downloads/torchvision-coco-meta.py https://raw.githubusercontent.com/pytorch/vision/v0.24.1/torchvision/models/_meta.py
curl.exe -fLsS --retry 2 -o datasets/downloads/metadrive-0.4.3-assets.zip https://github.com/metadriverse/metadrive/releases/download/MetaDrive-0.4.3/assets.zip
Get-FileHash datasets/downloads/metadrive-0.4.3-assets.zip -Algorithm SHA256
# Compare the archive hash with asset_catalog.json before extracting into the fresh simulator venv.
.venv-world/Scripts/python.exe -m zipfile -e datasets/downloads/metadrive-0.4.3-assets.zip .venv-world/Lib/site-packages/metadrive

.venv-cpu-local/Scripts/python.exe -m project3_ml.gtsrb
.venv-cpu-local/Scripts/python.exe -m project3_ml.audit_sources
.venv-cpu-local/Scripts/python.exe -m project3_ml.train_sign --device cpu --steps 80
.venv-cpu-local/Scripts/python.exe -m pytest -q
.venv-cpu-local/Scripts/python.exe -m project1_api.smoke
.venv-cpu-local/Scripts/python.exe -m ipykernel install --prefix .venv-cpu-local --name trafficperception-m0
.venv-cpu-local/Scripts/python.exe -c "import nbformat; from nbclient import NotebookClient; n=nbformat.read('project3_ml/notebooks/m0_sign_smoke.ipynb', as_version=4); NotebookClient(n, timeout=300, kernel_name='trafficperception-m0', resources={'metadata':{'path':'.'}}).execute(); nbformat.write(n,'runs/m0/notebook/m0_sign_smoke.executed.ipynb')"

.venv-world/Scripts/python.exe -m project2_ui.simulator.world_smoke --output runs/m0/world_640
.venv-world/Scripts/python.exe -m project2_ui.simulator.world_smoke --resolution 960x540 --output runs/m0/world_960

# Terminal 1 for the combined profile
$env:OMP_NUM_THREADS = '2'
$env:MKL_NUM_THREADS = '2'
.venv-cpu-local/Scripts/python.exe -m uvicorn project1_api.app:app --host 127.0.0.1 --port 8000

# Terminal 2 after /health and /models are ready
.venv-world/Scripts/python.exe -m project2_ui.simulator.world_smoke --output runs/m0/world_combined --sign-api-port 8000
```

Live API chạy bằng `.venv-cpu-local/Scripts/python.exe -m uvicorn project1_api.app:app --host 127.0.0.1 --port 8000`. Dùng một crop PNG/JPEG/WebP từ train và chạy `curl.exe -f -F "file=@crop.png" "http://127.0.0.1:8000/predict/sign?top_k=3"`. GTSRB dùng bộ official research của Stallkamp và cộng sự, với tên track từ archive gốc. [Nguồn GTSRB](https://github.com/houbensebastian/GermanTrafficSignBenchmarks) · [Bài báo GTSRB](https://doi.org/10.1016/j.neunet.2012.02.016)

## Sau kiểm định độc lập

M1 dùng manifest đã audit và tính lại normalization trên **toàn bộ train**. Chốt augment, seeds và ngân sách trước khi so sánh E1–E3 bằng validation macro-F1. Giữ official test cho bước đánh giá sau khi khóa cấu hình. Nhánh ứng viên dừng tại `STOP_FOR_M0_REVIEW`.
