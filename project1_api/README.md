# Project 1 · Python REST API

Profile M2-H gồm TPNet tổng quát, TPNet Sign, TPNet Light, SignCNN E3 seed 44 và LightCNN H4. Registry kiểm tra checkpoint và báo trạng thái của từng thành phần. Dùng `/health` để kiểm tra tiến trình và `/models` để xác nhận model sẵn sàng.

## Chạy trên Windows

Từ gốc checkout, dùng Python của môi trường dự án. M3 đã chạy với Python 3.10.21, Torch 2.9.1+cu128 và Torchvision 0.24.1+cu128.

```powershell
& .\.venv-ml\Scripts\python.exe -m project1_api.restore_m2h 'D:\path\TrafficPerception_M2H_Model_Bundle.zip'
& .\.venv-ml\Scripts\python.exe -m project1_api.m3_samples
& .\project1_api\start_m3.ps1 -Device cuda
```

Dùng `-Device cpu` để chạy trên máy chỉ có CPU và `-Python` nếu môi trường cô lập ở đường dẫn khác. Helper restore sẽ từ chối xung đột nội dung. Trình demo đọc mẫu local đã khôi phục, ROI từ cache nếu có và hình STOP do dự án vẽ sẵn.

| Endpoint | Input | Phản hồi |
|---|---|---|
| `GET /health` | — | Tiến trình API có phản hồi |
| `GET /models` | — | Profile, thiết bị, định danh phiên chạy, readiness, SHA-256 và nguồn trọng số |
| `GET /docs` | — | Swagger với form thử request |
| `POST /predict/sign` | Multipart `file`; tùy chọn `top_k` | Nhãn, score, model ID và SHA-256 |
| `POST /predict/light` | Multipart `file` | Màu, trạng thái, score, model và SHA-256 |
| `POST /analyze/image` | Multipart `file` | Kích thước ảnh, thời gian xử lý, model versions và danh sách phát hiện |
| `POST /analyze/frame` | Multipart `file` và `metadata` là JSON | DetectionResult với định danh frame và track theo episode |
| `GET /demo/samples` | — | Mẫu sẵn có trên checkout local |
| `GET /demo/research` | — | Receipt của nghiên cứu cùng SHA-256 và provenance |

```powershell
$url = 'http://127.0.0.1:8000'
curl.exe -fsS "$url/models"
curl.exe -fsS -X POST "$url/predict/sign" -F "file=@project1_api/samples/stop.png" -F "top_k=5"
curl.exe -fsS -X POST "$url/predict/light" -F "file=@runs/m3/demo/light-crop.png"
curl.exe -fsS -X POST "$url/analyze/image" -F "file=@runs/m3/samples/m2h_api_smoke/coco_dev_0.jpg"
$metadataPath = Join-Path (Get-Location) 'runs/m3/frame_metadata.json'
'{"episode_id":"readme-example","source":"readme","frame_id":0,"source_timestamp_s":0.0,"clock_domain":"media","reset":true}' |
    Set-Content -LiteralPath $metadataPath -Encoding ascii
curl.exe -fsS -X POST "$url/analyze/frame" -F "file=@runs/m3/samples/m2h_api_smoke/coco_dev_0.jpg" -F "metadata=<$metadataPath"
```

Receipt gồm response CUDA thật cho hình STOP do nhóm tạo, crop GTSRB validation, crop Bosch development và ảnh từ bundle M2-H. Swagger hiển thị tại `http://127.0.0.1:8000/docs`. [API samples](../results/m3/api_samples.json) · [API acceptance](../results/m3/api_acceptance.json).

Upload hỗ trợ JPEG, PNG, WebP tối đa 5 MiB và 4 megapixel. Bounding box dùng pixel ảnh đã chuẩn hóa hướng EXIF, dạng nửa mở `[x1,y1,x2,y2)`. Score detector và score classifier là hai trường riêng. Range có giá trị `null` khi thiếu hiệu chuẩn. Client gửi frame tuần tự theo episode. Khi tua, thay nguồn hoặc gặp 409, khởi tạo episode mới với `frame_id=0` và `reset=true`. 413 biểu thị giới hạn upload, 422 biểu thị input/metadata không hợp lệ, 503 biểu thị model chưa sẵn sàng hoặc hàng đợi đã đầy.
