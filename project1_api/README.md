# Project 1 · Python REST API

Profile M2-H gồm TPNet tổng quát, TPNet Sign, TPNet Light, SignCNN E3 seed 44 và LightCNN H4. Registry kiểm tra checkpoint và báo trạng thái của từng thành phần. Dùng `/health` để kiểm tra tiến trình và `/models` để xác nhận model sẵn sàng.

## Chạy trên Windows

Từ gốc checkout, dùng Python của môi trường dự án. M3 đã chạy với Python 3.10.21, Torch 2.9.1+cu128 và Torchvision 0.24.1+cu128.

```powershell
& .\.venv-ml\Scripts\python.exe -m project1_api.restore_m2h 'D:\path\TrafficPerception_M2H_Model_Bundle.zip'
& .\.venv-ml\Scripts\python.exe -m project1_api.m3_samples
& .\project1_api\start_m3.ps1 -Profile m2h -Device cuda
```

Dùng `-Device cpu` để chạy trên CPU, `-Port` để chọn cổng loopback và `-Python` với đường dẫn tuyệt đối nếu dùng môi trường khác. Launcher giải quyết gốc repository từ chính vị trí script. Profile được hỗ trợ hiện tại là `m2`, `m2r`, `m2h`; mỗi profile cần cấu hình và checkpoint của nó. Helper kiểm nội dung bundle trước khi khôi phục. Trình demo đọc mẫu local, ROI từ cache nếu có và hình STOP do dự án vẽ sẵn.

### Môi trường mới

Với Python CPython 3.10 x64, cài vào môi trường riêng bằng các lệnh sau từ gốc checkout. Bản đã dùng là Python 3.10.21. Driver cần chạy được CUDA 12.8 để dùng GPU.

```powershell
py -3.10 -m venv .venv-app-win
$pythonExe = Resolve-Path .venv-app-win\Scripts\python.exe
& $pythonExe -m pip install torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cu128
& $pythonExe -m pip install -r project1_api/requirements-m3r-win.txt
& $pythonExe -m pip check
& $pythonExe -m project1_api.restore_m2h 'D:\path\TrafficPerception_M2H_Model_Bundle.zip'
& .\project1_api\start_m3.ps1 -Profile m2h -Port 8000 -Python $pythonExe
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
curl.exe -fsS -X POST "$url/analyze/image" -F "file=@runs/m3/samples/m2h_api_smoke/coco_dev_0.jpg"
$metadataPath = Join-Path (Get-Location) 'runs/m3/frame_metadata.json'
'{"episode_id":"readme-example","source":"readme","frame_id":0,"source_timestamp_s":0.0,"clock_domain":"media","reset":true}' |
    Set-Content -LiteralPath $metadataPath -Encoding ascii
curl.exe -fsS -X POST "$url/analyze/frame" -F "file=@runs/m3/samples/m2h_api_smoke/coco_dev_0.jpg" -F "metadata=<$metadataPath"
```

Ảnh STOP do nhóm vẽ có sẵn trong Git. Lệnh đầu tiên chạy được khi đã khôi phục model, không cần dataset huấn luyện. Lệnh đèn cần crop local từ `python -m project1_api.m3_samples` và cache Bosch đã có quyền sử dụng. Các lệnh ảnh/frame có thể dùng JPEG của người dùng hoặc mẫu development đã khôi phục từ bundle. Swagger hiển thị tại `http://127.0.0.1:8000/docs`. [Mẫu/response CUDA M3-R](../results/m3r/api_sample.json) · [API samples lịch sử](../results/m3/api_samples.json).

Upload hỗ trợ JPEG, PNG, WebP tối đa 5 MiB và 4 megapixel. Bounding box dùng pixel ảnh đã chuẩn hóa hướng EXIF, dạng nửa mở `[x1,y1,x2,y2)`. Score detector và score classifier là hai trường riêng. Range có giá trị `null` khi thiếu hiệu chuẩn. Client gửi frame tuần tự theo episode. Khi tua, thay nguồn hoặc gặp 409, khởi tạo episode mới với `frame_id=0` và `reset=true`. 413 biểu thị giới hạn upload, 422 biểu thị input/metadata không hợp lệ, 503 biểu thị model chưa sẵn sàng hoặc hàng đợi đã đầy.

Client M3-R gửi `metadata.strict_session=true` trên mọi frame. Episode mới dùng UUID, frame 0 và `reset=true`; frame sau tiếp tục episode với `reset=false`. Khi session hết TTL mặc định 120 giây, bị evict, trùng frame hoặc sai thứ tự, API trả 409. Studio giữ kết quả đã nhận và chờ người dùng tiếp tục bằng episode mới từ mẫu chưa nhận đầu tiên. Client cũ có thể bỏ field này để dùng hành vi lịch sử.

`X-Traffic-Instance` trong response nhận diện tiến trình API. Studio gửi lại giá trị đã đọc từ registry khi bắt đầu POST; API trả 409 `instance_changed` nếu tiến trình đã đổi. `X-Traffic-Error: queue_full` phân biệt 503 do hàng đợi với 503 model unavailable. HTTP abort ở browser có thể xảy ra sau khi server đã nhận frame; Studio tạo episode mới khi trạng thái cũ không chắc chắn.
