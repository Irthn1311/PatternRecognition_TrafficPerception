# Project 2 · Recognition Studio

React, TypeScript và Vite. Recognition Studio gọi API qua proxy cùng origin trên loopback. Profile và readiness đọc trực tiếp từ `GET /models`. Project 1 chạy một worker để giữ trạng thái tracking trong cùng phiên.

## Chạy trên Windows

Trong terminal thứ nhất, từ gốc repository, khởi chạy API. [Project 1](../../project1_api/README.md)

```powershell
& .\project1_api\start_m3.ps1 -Device cuda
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
- **Ảnh toàn cảnh** chọn ảnh hoặc mẫu local, bấm phân tích, chọn box hoặc mục trong inspector để xem ROI, confidence và JSON gốc. Bộ lọc chỉ điều chỉnh phần hiển thị. Có thể lưu JSON và PNG có overlay.
- **Video** mở MP4 hoặc WebM local, đặt điểm kết thúc và khoảng lấy mẫu rồi phân tích. Tab **Frame đã xử lý** hiển thị đúng snapshot từng kết quả. Tua hoặc đổi nguồn mở phiên tracking mới. JSON/JSONL lưu thời điểm media, kết quả API, episode và số frame đã xử lý. Một request được gửi tại mỗi thời điểm, tối đa 300 frame hoặc 60 giây cho một lượt.
- **Mô phỏng** nhận bản ghi RGB và dùng cùng luồng phân tích video. Tạo mẫu từ gốc repository bằng `python -m project2_ui.simulator.m3_recording` trong môi trường mô phỏng có FFmpeg và asset local. Bản ghi sử dụng camera RGB và TPNet tạo toàn bộ prediction.
- **Nghiên cứu & Model** mở bảng so sánh, nguồn receipt và registry. Kết quả đo laptop được trình bày theo Uvicorn TCP, còn H6 desktop theo ASGI TestClient.

Tệp trong `runs/m3/` là local. Có thể chạy các workspace bằng ảnh/video người dùng cung cấp khi mẫu local vắng mặt. Sau khi cài backend và checkpoint M2-F đã được phê duyệt, khởi động lại API theo cấu hình runtime của profile mới. UI đọc lại registry và đóng phiên hiện tại khi phát hiện tiến trình hoặc profile đã đổi.
