# Project 2 · Recognition Studio

Simulation Lab có hai nguồn: **MetaDrive trực tiếp** và **Bản ghi RGB**. Để chạy live với API CUDA và bridge, dùng [launcher Windows M4](../../docs/M4_LIVE_STUDIO.md).

React, TypeScript và Vite. Recognition Studio gọi API qua proxy cùng origin trên loopback. Profile và readiness đọc trực tiếp từ `GET /models`. Project 1 chạy một worker để giữ trạng thái tracking trong cùng phiên.

## Chạy trên Windows

Trong terminal thứ nhất, từ gốc repository, khởi chạy API. [Project 1](../../project1_api/README.md)

```powershell
& .\project1_api\start_m3.ps1 -Profile m2f -Device cuda
```

Trong terminal thứ hai, từ gốc repository, cài theo lockfile. M3 đã kiểm tra Node.js 22.20.0 và npm 11.16.0.

```powershell
Push-Location project2_ui/frontend
npm.cmd ci
npm.cmd run build
Pop-Location
& .\project2_ui\frontend\start_m3.ps1 -Preview -Port 4173
```

Mở `http://127.0.0.1:4173`. Khi phát triển, bỏ `-Preview` để dùng Vite dev server. Cả hai chế độ chuyển tiếp Swagger và các endpoint cần thiết. Dùng `-ApiPort` nếu API chạy trên cổng khác. Dừng bằng Ctrl+C trong từng terminal đã mở.

## Sử dụng

- **Phân loại** gửi một ROI tới SignCNN hoặc LightCNN. SignCNN dùng 43 lớp GTSRB.
- **Ảnh toàn cảnh** chọn ảnh hoặc mẫu local, bấm phân tích rồi chọn box hoặc mục trong inspector. Nhãn dùng D cho điểm detector và C cho điểm classifier. JSON gốc chứa mọi detection. PNG dùng lớp hiển thị và bộ lọc hiện tại; khi ẩn box, nút xuất tải ảnh nguyên hướng EXIF đã hiển thị.
- **Video** mở MP4 hoặc WebM local, đặt điểm kết thúc, chọn khoảng lấy mẫu. **Frame đã xử lý** phát lại JPEG đúng với phản hồi đã nhận, hỗ trợ trước/sau, phát/dừng và tua trên timeline riêng. Replay dùng dữ liệu local. JSON/JSONL lưu provenance, episode và danh sách frame kèm mốc yêu cầu, mốc tua trình duyệt và raw JSON; mốc tua trình duyệt có thể khác PTS codec. Cache một lượt giữ tối đa 64 MiB JPEG, 300 frame và 60 giây. Khi bị gián đoạn, mở episode mới từ mẫu chưa nhận đầu tiên; phiên và track ID trước đó vẫn có thể xem và xuất.
- **Mô phỏng** nhận bản ghi RGB và dùng cùng luồng phân tích video. Tạo mẫu từ gốc repository bằng `python -m project2_ui.simulator.m3_recording` trong môi trường mô phỏng có FFmpeg và asset local. Bản ghi sử dụng camera RGB và TPNet tạo toàn bộ prediction.
- **Nghiên cứu & Model** mở bảng so sánh, nguồn receipt và registry. Kết quả đo laptop được trình bày theo Uvicorn TCP, còn H6 desktop theo ASGI TestClient.

Tệp trong `runs/m3/`, `runs/m3r/` và `runs/m3i/` là local. Khi API mất kết nối, Studio giữ media, kết quả, bộ lọc và lựa chọn. Khi tiến trình hoặc profile đổi, lượt video cũ kết thúc và giữ provenance riêng. Research hiển thị learning curves, paired H/F trên cohort chung, Bosch development và benchmark laptop/desktop tách riêng. [Handoff M3-I](../../docs/handoffs/M3_I_HANDOFF.md).
