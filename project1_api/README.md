# Project 1 · Python REST API

M4 gửi frame camera thật vào `/analyze/frame` với `strict_session=true` và `host_monotonic`. Đây vẫn là cùng API ảnh/video và cùng checkpoint. [Thời gian, bridge và ví dụ M4](../docs/M4_LIVE_STUDIO.md)

Profile mặc định của launcher là M2-F. Bộ model gồm TPNet-M Quality, TPNet Sign, TPNet-Light Quality, SignCNN E3 seed 44 và LightCNN F3 có ngưỡng theo màu. Dùng `/health` kiểm tra tiến trình và `/models` kiểm tra profile, thiết bị, hash và readiness từng thành phần.

## Chạy trên Windows

Từ gốc checkout, dùng Python của môi trường dự án. M3-I đã chạy với Python 3.10.21, Torch 2.9.1+cu128 và Torchvision 0.24.1+cu128. Đặt hai ZIP M2-F trong cùng thư mục và truyền đường dẫn thư mục cho helper.

```powershell
& .\.venv-ml\Scripts\python.exe -m project1_api.restore_m2f 'D:\path\to\bundles'
& .\.venv-ml\Scripts\python.exe -m project1_api.m3_samples
& .\project1_api\start_m3.ps1 -Profile m2f -Device cuda
```

Dùng `-Profile m2h` để quay về bộ M2-H đã khôi phục. `-Device cpu` chọn CPU một cách tường minh, `-Port` chọn cổng loopback và `-Python` chọn môi trường theo đường dẫn tuyệt đối. Launcher giải quyết gốc repository từ vị trí script. M2 và M2-R vẫn có đường khởi chạy khi đủ checkpoint tương ứng. F kiểm SHA-256 của freeze trước khi đọc trọng số và báo unavailable nếu cấu hình sai hoặc thiết bị yêu cầu không khả dụng.

### Môi trường mới

Với Python CPython 3.10 x64, cài vào môi trường riêng bằng các lệnh sau từ gốc checkout. Bản đã dùng là Python 3.10.21. Driver cần chạy được CUDA 12.8 để dùng GPU.

```powershell
py -3.10 -m venv .venv-app-win
$pythonExe = Resolve-Path .venv-app-win\Scripts\python.exe
& $pythonExe -m pip install torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cu128
& $pythonExe -m pip install -r project1_api/requirements-m3r-win.txt
& $pythonExe -m pip check
& $pythonExe -m project1_api.restore_m2f 'D:\path\to\bundles'
& .\project1_api\start_m3.ps1 -Profile m2f -Port 8000 -Python $pythonExe
```

Nếu cần chạy notebook hoặc test Python, cài thêm pin trong `project3_ml/requirements-m2.txt` vào môi trường riêng sau khi có Torch/Torchvision. Các wheel CUDA ghim theo danh mục chính thức. [Phiên bản PyTorch](https://pytorch.org/get-started/previous-versions/) · [Notebook](../project3_ml/notebooks/README.md).

| Endpoint | Input | Phản hồi |
|---|---|---|
| `GET /health` | — | Tiến trình API có phản hồi |
| `GET /models` | — | Profile, thiết bị, định danh phiên chạy, readiness, SHA-256 và nguồn trọng số |
| `GET /docs` | — | Swagger với form thử request |
| `POST /predict/sign?top_k=5` | Multipart `file`; `top_k` là query | Nhãn, score, model ID và SHA-256 |
| `POST /predict/light` | Multipart `file` | Màu, trạng thái, score, model và SHA-256 |
| `POST /analyze/image` | Multipart `file` | Kích thước ảnh, thời gian xử lý, model versions và danh sách phát hiện |
| `POST /analyze/frame` | Multipart `file` và `metadata` là JSON | DetectionResult với định danh frame và track theo episode |
| `GET /demo/samples` | — | Mẫu sẵn có trên checkout local |
| `GET /demo/research` | — | Receipt của nghiên cứu cùng SHA-256 và provenance |
| `GET /demo/profile-receipt` | — | Receipt đã đối chiếu freeze và registry đang chạy; JSON null nếu chưa có receipt |

```powershell
$url = 'http://127.0.0.1:8000'
curl.exe -fsS "$url/models"
curl.exe -fsS -X POST "$url/predict/sign?top_k=5" -F "file=@project1_api/samples/stop.png"
curl.exe -fsS -X POST "$url/predict/light" -F "file=@runs/m3/demo/light-crop.png"
curl.exe -fsS -X POST "$url/analyze/image" -F "file=@runs/m3i/samples/m2f_api_smoke/coco_dev_0.jpg"
$metadataPath = Join-Path (Get-Location) 'runs/m3i/frame_metadata.json'
$episode = [guid]::NewGuid().ToString('N')
@{episode_id=$episode; source='readme'; frame_id=0; source_timestamp_s=0.0; clock_domain='media'; reset=$true; strict_session=$true} |
    ConvertTo-Json -Compress |
    Set-Content -LiteralPath $metadataPath -Encoding ascii
curl.exe -fsS -X POST "$url/analyze/frame" -F "file=@runs/m3i/samples/m2f_api_smoke/coco_dev_0.jpg" -F "metadata=<$metadataPath"
```

Ảnh STOP do nhóm vẽ có sẵn trong Git. Lệnh đèn dùng crop local tạo từ cache Bosch đã có quyền sử dụng bằng `python -m project1_api.m3_samples`. Các lệnh ảnh/frame dùng JPEG development đã khôi phục từ bundle. Swagger ở `http://127.0.0.1:8000/docs`. [Bốn response CUDA của M2-F](../results/m3i/api_samples.json) · [Kiểm tra lỗi và parity](../results/m3i/api_acceptance.json).

Upload hỗ trợ JPEG, PNG, WebP tối đa 5 MiB và 4 megapixel. Bounding box dùng pixel ảnh đã chuẩn hóa hướng EXIF, dạng nửa mở `[x1,y1,x2,y2)`. Score detector và score classifier là hai trường riêng. Range có giá trị `null` khi thiếu hiệu chuẩn. Client gửi frame tuần tự theo episode. Khi tua, thay nguồn hoặc gặp 409, khởi tạo episode mới với `frame_id=0` và `reset=true`. 413 biểu thị giới hạn upload, 422 biểu thị input/metadata không hợp lệ, 503 biểu thị model chưa sẵn sàng hoặc hàng đợi đã đầy.

Client M3-R gửi `metadata.strict_session=true` trên mọi frame. Episode mới dùng UUID, frame 0 và `reset=true`; frame sau tiếp tục episode với `reset=false`. Khi session hết TTL mặc định 120 giây, bị evict, trùng frame hoặc sai thứ tự, API trả 409. Studio giữ kết quả đã nhận và chờ người dùng tiếp tục bằng episode mới từ mẫu chưa nhận đầu tiên. Client cũ có thể bỏ field này để dùng hành vi lịch sử.

`X-Traffic-Instance` trong response nhận diện tiến trình API. Studio gửi lại giá trị đã đọc từ registry khi bắt đầu POST; API trả 409 `instance_changed` nếu tiến trình đã đổi. `X-Traffic-Error: queue_full` phân biệt 503 do hàng đợi với 503 model unavailable. HTTP abort ở browser có thể xảy ra sau khi server đã nhận frame; Studio tạo episode mới khi trạng thái cũ không chắc chắn.
