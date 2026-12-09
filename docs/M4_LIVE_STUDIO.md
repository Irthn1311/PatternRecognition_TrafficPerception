# Chạy Simulation Lab trên Windows

Studio dùng ba tiến trình loopback. MetaDrive/Panda3D chạy trong `.venv-world`; Uvicorn một worker chạy M2-F CUDA FP32 trong `.venv-ml`; Vite phục vụ Studio và chuyển tiếp HTTP. Luồng trực tiếp chỉ gửi ảnh camera và metadata thời gian tới API. Bộ điều khiển Level A đọc hình học làn và trạng thái ego. Truth nằm trong công cụ đánh giá tách riêng.

## Khởi chạy

Từ repo, chạy `npm ci` và `npm run build` trong `project2_ui/frontend` nếu chưa có bản build. Dùng checkpoint đã khôi phục ở M3-I. Từ repo hoặc thư mục cha, gọi launcher bằng đường dẫn đúng tới script.

```powershell
powershell -ExecutionPolicy Bypass -File .\project2_ui\start_m4.ps1 -ApiPort 8043 -BridgePort 8091 -PreviewPort 4195
```

Nếu đã có API M2-F CUDA trên 8043, thêm `-ReuseApi`. Có thể chỉ định `-WorldPython` và `-MlPython`. Nếu cổng bận, dùng cổng khả dụng. Ctrl+C dừng bridge và các tiến trình do launcher tạo. Studio nối lại với bridge còn chạy sau khi reload hoặc rời trang. Bấm **Dừng** để giải phóng renderer khi kết thúc một cảnh.

Mở `http://127.0.0.1:4195/#simulation`. Chọn **MetaDrive trực tiếp**, chọn cảnh, rồi bấm **Bắt đầu**. Bấm **Dừng** trước khi chuyển cảnh. Camera hiện tại đứng riêng khỏi ảnh đã phân tích. Inspector, ROI và PNG export lấy đúng JPEG có checksum gắn với kết quả. Chọn một mục trong lịch sử để xem lại. JSON và JSONL xuất toàn bộ mục còn trong bộ nhớ. Chế độ **Bản ghi RGB** giữ workflow video và replay M3-I.

## Tài sản và cảnh

| Cảnh | Hình học và tài sản |
|---|---|
| S01 | Khối PG S, biển STOP GTSRB lớp 14. Texture octagon 256×256 tạo bằng Pillow trong `world_smoke.py`; card 1,10 × 1,10 m, đặt cách spawn 17 m, cao tâm 1,65 m. |
| S02 | Khối PG X, stop line 3,0 × 0,35 m đặt tại 19 m. Đèn render-only cao tâm 2,65 m, card 0,64 × 1,82 m dùng ảnh 80×228 ba trạng thái tự tạo. Tư thế cố định, pháp tuyến quay về hướng tiếp cận. Cột giữ nguyên khi đổi màu. |
| S03 | Khối PG S, STOP và bốn tài sản MetaDrive gốc `TrafficDefaultVehicle`, `XLVehicle`, `Pedestrian`, `Cyclist`. Nguồn pin MetaDrive 0.4.3, asset version 0.4.3; lớp M2-F tương ứng car, truck, person, bicycle. Vị trí và vận tốc cấu hình trong manifest. |

Các hình STOP, đèn, cột và vạch do mã nguồn trong dự án tạo. Tài sản native tải từ gói MetaDrive đã cài, dùng cục bộ. Upstream phát hành mã theo Apache-2.0. ZIP chỉ chứa ảnh màn hình và bản ghi tạo từ simulator, cùng tài liệu và receipt. [Giấy phép upstream tại commit pin](https://github.com/metadriverse/metadrive/blob/85e5dadc6c7436d324348f6e3d8f8e680c06b4db/LICENSE.txt)

## HTTP và đồng hồ

| Endpoint bridge | Hành vi |
|---|---|
| `GET /sim-live/status` | Lifecycle, episode, camera/tham chiếu kết quả, bộ đếm, trạng thái API và lệnh gần nhất. |
| `POST /sim-live/command` | JSON nhỏ, ví dụ `{"action":"start","scene":"S02"}`; 202 là đã xếp hàng. Kiểm tra `last_command` để biết renderer đã áp dụng. 409 nếu thao tác không hợp lệ với trạng thái. |
| `GET /sim-live/camera` | JPEG mới nhất và header `X-M4-Packet` / `ETag` trong cùng response. |
| `GET /sim-live/result/{packet}`, `GET /sim-live/frame/{packet}` | Response nhận dạng và đúng JPEG đã gửi. 410 khi packet đã rời cache. |
| `GET /sim-live/export`, `GET /sim-live/diagnostics` | Kết quả còn trong cache và nhật ký vận hành hữu hạn. |

Mail slot giữ một ảnh chờ mới nhất và một request đang xử lý. Bridge giữ tối đa 60 kết quả và 8 MiB JPEG/JSON. Cache trục xuất mục cũ trước. Cổng loopback, lệnh allowlist, body tối đa 512 byte, tối đa tám handler HTTP và một lệnh chờ áp dụng. Mặc định đặt bước 6 Hz và chụp 5 Hz, mỗi bước tương đương 0,1 s mô phỏng.

Bridge gửi `host_monotonic` lấy tại lúc RGB readback. Cửa sổ fusion 350 ms được API giữ nguyên. Ảnh stale vẫn có nhận dạng từng ảnh và không có track ID mới. Pause ngừng bước/chụp/gửi và vô hiệu hóa kết quả chưa về. Resume, reset, lỗi request hay instance mới tạo tracking episode mới, bắt đầu frame 0 strict. Kết quả cũ giữ nguyên model, instance, world episode và đồng hồ nguồn. Bench M4.4 dùng stateless `/analyze/image` trên cohort cố định.

```powershell
curl.exe http://127.0.0.1:8043/models
curl.exe http://127.0.0.1:8091/sim-live/status
curl.exe http://127.0.0.1:8091/sim-live/export
```

[Task M4](tasks/M4_LIVE_TRAFFIC_PERCEPTION.md) · [Protocol đánh giá](M4_EVALUATION_PROTOCOL.md) · [Handoff](handoffs/M4_HANDOFF.md)
