# M1 handoff

**STOP_FOR_M1_REVIEW** · Windows laptop · 2026-12-08 ICT

Nhánh ứng viên `feat/m1-sign-recognition` bắt đầu từ đặc tả `739ca2be81e42006569686b8d885744f2ed9f846`, có M0 `4ab89b41a9dcd56a137a21da94429dbfb4c8bcda` trong ancestry. Mã train và ngân sách của chín lượt chạy được commit ở `652beaa787b534d98f66b2e44c1af529e568ac47`. Freeze trước khi mở official test nằm ở `d1848e54e1a2146c3a3e5e1e944430fdc7252515`. SHA bàn giao cuối là HEAD được xác nhận bằng `git ls-remote origin refs/heads/feat/m1-sign-recognition`.

| Tiêu chí | Kết quả | Bằng chứng |
|---|---|---|
| M1.0 CUDA và tài nguyên | PASS | CUDA 12.8, forward/backward/update FP32 và pilot AMP với DataLoader thật. [CUDA](../../results/m1/cuda.json) · [Pilot](../../results/m1/pilot_cuda.json) · [Environment](../../results/m1/environment.json) |
| M1.1 Dữ liệu | PASS | 39.209 ảnh development, 43 lớp, 31.379 train / 7.830 val. 1.046 train track / 261 val track, không có track giao nhau hoặc duplicate pixel chính xác. [Data](../../results/m1/data.json) · [Near-duplicate review](../../results/m1/near_duplicate_review.json) |
| M1.2 Mô hình | PASS | E1/E2 chung SignCNN V1 và seed khởi tạo. E2 thêm augment, E3 dùng residual projection và cùng augment. Resume lấy đủ optimizer/scheduler/scaler/RNG, giữ best riêng với last. [Config](../../experiments/m1_sign.json) · [Tests](../../results/m1/tests.json) |
| M1.3 Training và validation | PASS | E1–E3 × seed 42, 43, 44, cùng budget và precision. E0 HOG/LinearSVC báo cáo riêng. [Run CSV](../../results/m1/runs.csv) · [Validation đầy đủ](../../results/m1/validation_runs.json) |
| M1.4 Freeze và official test | PASS | Nhánh remote đã có freeze trước khi giải mã archive/GT. Đánh giá 12.630 ảnh với toàn bộ checkpoint prespecified, gồm E0. [Freeze](../../results/m1/freeze.json) · [Official test](../../results/m1/test.json) |
| M1.5 Export và ứng dụng | PASS | Checkpoint chính thức theo version, CPU API loopback, trực tiếp/API khớp top-5, notebook đã chạy. [API](../../results/m1/api.json) · [Notebook receipt](../../results/m1/notebook.json) |

`M1_MINIMUM_COMPLETE` **PASS** · `M1_MULTISEED_COMPLETE` **PASS**. Ở working tree, archive, cache, ảnh minh họa, checkpoint và notebook đã chạy đều local. Bằng chứng phát hành và SHA-256 ở [summary.json](../../results/m1/summary.json).

## So sánh và lựa chọn

| Cấu hình | Seed | Validation macro-F1 | Test macro-F1 | Test accuracy |
|---|---|---:|---:|---:|
| E1 | 42, 43, 44 | 0.8766 ± 0.0028 | 0.8706 ± 0.0040 | 0.9123 ± 0.0032 |
| E2 | 42, 43, 44 | 0.9047 ± 0.0105 | 0.8833 ± 0.0080 | 0.9236 ± 0.0050 |
| E3 | 42, 43, 44 | 0.9804 ± 0.0026 | 0.9712 ± 0.0014 | 0.9830 ± 0.0021 |

Bảng CNN dùng mean ± sample SD của ba seed. Macro-F1 là trung bình 43 lớp với zero division bằng 0. Candidate được chọn bằng mean macro-F1 validation, hòa thì ưu tiên ít tham số hơn rồi ID. Trong cấu hình thắng, chọn checkpoint có validation macro-F1 cao nhất, hòa thì chọn seed thấp hơn.

Checkpoint triển khai **E3-seed44** có macro-F1 validation **0.9831**, macro-F1 official test **0.9720** và accuracy official test **98.38%**. SHA-256 `ac23387a5e1fb4cc9d0c34c42d5a3eaf9a22c2d7714ce1631f3bfd7ae16a208c` tại `checkpoints/m1/sign.pt`. Việc chọn seed bằng validation tạo selection bias cho điểm checkpoint riêng. Báo cáo giữ đủ kết quả từng seed, confusion matrix, precision/recall/F1 và support theo lớp. [Run CSV](../../results/m1/runs.csv) · [Official test](../../results/m1/test.json)

E0 HOG grayscale 1.764 chiều + LinearSVC class-weight balanced chọn C=0,1 từ hai mức 0,1 và 1,0 trên validation. Macro-F1 validation **0.9530**, official test **0.9320**. Đây là baseline bổ sung với một seed và hai giá trị C.

Ba lớp có F1 thấp nhất của checkpoint chọn trên official test gồm ID 42 (End no passing for heavy vehicles, F1 0.766, n=90), ID 21 (Double curve, F1 0.854, n=90), ID 41 (End no passing, F1 0.868, n=60). Notebook minh họa thêm lỗi trên validation từ ảnh local.

## Phương pháp và giới hạn

- E1/E2 dùng Conv–BN–ReLU–MaxPool 32/64/128, adaptive average pool 2×2, linear 512→43. E3 có stem stride 2, ba residual block 32/64/128 và projection khi đổi kích thước. So sánh E2/E3 bao gồm cả khác biệt kiến trúc và dung lượng. Tham số và MACs conv/linear được đếm cùng đầu vào 64×64. [Đo model](../../results/m1/api.json)
- ROI GTSRB inclusive được đổi thành half-open, crop RGB, resize bilinear 64×64. Mean/std quần thể tính trên 31.379 crop train chưa augment. So sánh cache với 24 ROI gốc mỗi split. Manifest seed 42, SHA-256 `69ed5cbfc991db11bcb76f721d3dd076d00d901d3438580145f8548848df8ab5`. Preprocess SHA-256 `c2ea9f756d516f5cdf45deb523c980b165aa47bd6f4afaabd04b83bf3f8a795d`. [Dữ liệu](../../results/m1/data.json)
- E2/E3 áp dụng cùng phép affine và chỉnh sáng/tương phản xác suất 0,8, xoay tối đa 9°, dịch tối đa 6,5% mỗi trục, scale ±9%, brightness ±0,10, contrast ±18%, padding border. Validation và official test dùng crop gốc đã chuẩn hóa. Dữ liệu học là ROI cắt sẵn, kết quả áp dụng cho phân loại crop.
- AdamW LR đầu 0,001, weight decay 0,01, cosine đến 0,0001, 8 epoch, patience 8, batch 128, FP16 autocast và GradScaler, workers 0. Chín lượt khởi tạo độc lập từ đầu. Resume ở ranh giới epoch có test CPU lần chạy liên tục so với khôi phục. PyTorch cảnh báo gradient của adaptive average pooling trên CUDA có thể không deterministic, dù Python/NumPy/PyTorch và sampler đều được đặt seed. [Config](../../experiments/m1_sign.json)
- dHash Hamming ≤3 cùng lớp khác split phát hiện 541 cặp, đã xem 16 cặp gần nhất. Một số cặp có bối cảnh rất giống qua hai track khác nhau. Giữ split đã chấp nhận và coi đây là giới hạn khi diễn giải kết quả. Clean transfer sang biển báo ngoài GTSRB, detector full-frame, simulator và closed-loop ngoài phạm vi phép đo. [Near-duplicate review](../../results/m1/near_duplicate_review.json)
- **27 test PASS**. Starlette ghi một cảnh báo deprecation ở adapter HTTPX TestClient. API kiểm thật qua Uvicorn loopback. Fixture checkpoint M0 kiểm tra chế độ opt-in, mặc định M1 báo unavailable khi artifact thiếu hoặc không tương thích. [Test receipt](../../results/m1/tests.json)

## Tài nguyên

- Máy i7-12700H, RAM thực 16.962.281.472 B, RTX 3050 Ti Laptop 4.096 MiB, NVIDIA driver 576.52. Base và các môi trường cũ được kiểm tra trước. `metadrive_sb3` trả `2.14.1+cpu`, CUDA build null. Cache CUDA chỉ có metadata và phần giải nén dở. Wheel chính thức tải 114 HTTP range, ghép và kiểm SHA-256 `64399adaa8ea0896d02cf844cba3c5dd77e769520a1af73572599e0eaa2cf551`. `.venv-ml` dùng Python 3.10.21 và PyTorch 2.9.1+cu128. [PyTorch previous versions](https://pytorch.org/get-started/previous-versions/) · [NVIDIA CUDA 12.8 release notes](https://docs.nvidia.com/cuda/archive/12.8.1/cuda-toolkit-release-notes/index.html)
- Pilot FP32 trên CUDA có gradient hữu hạn và trọng số thay đổi. AMP batch 128/0 đạt ước tính 20,26–30,19 s/epoch. Các lượt chính có **17.712** optimizer update thực trên **72** epoch, tổng thời gian train + validation **31.76 phút**. Peak allocated tối đa **266.6 MiB**, peak reserved tối đa **324.0 MiB**, peak working set process **1822 MiB**. Nhiệt độ snapshot cao nhất **67°C**.
- CPU batch 1, FP32, 2 threads, 20 warmups, 120 mẫu. P50/P95 của preprocessing **0.82/0.98 ms**, loopback HTTP **14.41/16.26 ms**. Logits benchmark riêng mỗi cấu hình trong receipt. Chênh lệch score trực tiếp/API tối đa **0**. Không cần chuyển workload M1 sang RTX 5060 Ti. [API receipt](../../results/m1/api.json)

## Lệnh tái lập

Từ gốc repo, giữ nguyên dataset development và hash đã audit. Dùng official GTSRB ZIP và GT theo [hướng dẫn thu thập M0](M0_HANDOFF.md#lệnh-tái-lập). Cài wheel CUDA vào venv mới trước khi cài các package khóa version.

```powershell
uv venv --python 3.10.21 .venv-ml
uv pip install --python .venv-ml/Scripts/python.exe --no-deps --index-url https://download.pytorch.org/whl/cu128 torch==2.9.1+cu128
uv pip install --python .venv-ml/Scripts/python.exe --no-deps -r project3_ml/requirements-m1.txt
uv pip check --python .venv-ml/Scripts/python.exe
.venv-ml/Scripts/python.exe -m project3_ml.m1.data
.venv-ml/Scripts/python.exe -m project3_ml.m1.train cuda
.venv-ml/Scripts/python.exe -m project3_ml.m1.train pilot --device cuda
.venv-ml/Scripts/python.exe -m pytest -q --disable-warnings
foreach ($seed in @(42, 43, 44)) {
    foreach ($model in @('E1', 'E2', 'E3')) {
        .venv-ml/Scripts/python.exe -m project3_ml.m1.train run $model $seed
        if ($LASTEXITCODE -ne 0) { throw "Training stopped for $model seed $seed" }
    }
}
.venv-ml/Scripts/python.exe -m project3_ml.m1.classical
```

Nếu gián đoạn ở ranh giới epoch, chạy lại cùng lệnh train thêm `--resume` với `last.pt` hiện có. Lệnh tạo receipt là `python -m project3_ml.m1.review freeze --seeds 42 43 44`. Official test đã hoàn tất trên freeze công bố ở trên. Để replay, dùng bản checkout sạch của freeze, đúng các checkpoint SHA đã liệt kê và trình đánh giá `python -m project3_ml.m1.review test --freeze-commit d1848e54e1a2146c3a3e5e1e944430fdc7252515`. Trình đánh giá xác minh SHA của HEAD trong lịch sử nhánh ứng viên trên GitHub trước khi đọc test. Có thể đọc trực tiếp kết quả đã lưu trong receipt.

```powershell
.venv-ml/Scripts/python.exe -m project3_ml.m1.api_receipt
.venv-ml/Scripts/python.exe -m ipykernel install --prefix .venv-ml --name trafficperception-m1
$env:MPLCONFIGDIR = (Join-Path (Get-Location).Path 'runs/m1/mpl')
.venv-ml/Scripts/python.exe -c "import nbformat; from nbclient import NotebookClient; n=nbformat.read('project3_ml/notebooks/m1_sign_recognition.ipynb',as_version=4); NotebookClient(n,timeout=300,kernel_name='trafficperception-m1',resources={'metadata':{'path':'.'}}).execute(); nbformat.write(n,'runs/m1/m1_sign_recognition.executed.ipynb')"
```

Lưu bản notebook đã chạy ở `runs/m1/m1_sign_recognition.executed.ipynb`. Bước kế tiếp là kiểm định độc lập M1 với [freeze](../../results/m1/freeze.json), [run CSV](../../results/m1/runs.csv), [official test](../../results/m1/test.json) và file [summary](../../results/m1/summary.json).
