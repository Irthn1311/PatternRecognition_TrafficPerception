# M3 · Handoff Recognition Application

**M3_H_APPLICATION_READY · FINAL_MODEL_INTEGRATION_PENDING**

Nhánh `feat/m3-recognition-application`. Đặc tả `d314090a1690c7cee672d83148ab70ea126aff24`, parent M2-H `fdd44559fad6aad14dafdb5ef43f11e1fecfedef`. Bản bàn giao được kiểm tra trên Windows laptop RTX 3050 Ti 4 GB, profile `m2h`. Commit nghiệm thu là commit chứa tài liệu này và chỉ mục kết quả đã push trên nhánh.

## Nghiệm thu A–E

| Mốc | Trạng thái | Kiểm tra thực tế |
|---|---|---|
| A · Khôi phục | PASS | Kiểm CRC và SHA-256 của bundle, đối chiếu freeze đã khóa, đủ 5 checkpoint. E3 seed 44 local đã đúng hash, 4 checkpoint M2-H được khôi phục. Đã kiểm PyTorch CUDA/NMS, registry và inference TCP trên GPU Windows. |
| B · REST API | PASS | Swagger, registry, 2 ROI, ảnh và frame có JSON thật. TCP còn kiểm upload hỏng/rỗng/quá giới hạn, EXIF, metadata không hợp lệ, episode/reset, hàng đợi, model thiếu và hash sai. Có smoke CPU riêng. |
| C · Recognition Studio | PASS | Sáu khu vực đã chạy trên Edge. Kiểm box theo pixel ở DPR 1 và 2, inspector/ROI, xuất JSON/PNG, video tuần tự, pause/resume/seek/cancel, JSONL và inference từ bản ghi RGB MetaDrive. |
| D · Notebook / báo cáo | PASS | Notebook chạy 6 ô mã, đọc kết quả lịch sử, tính loss không tối ưu, inference CPU trên frame mô phỏng. Có ma trận yêu cầu và số liệu, sơ đồ, nguồn hình cho báo cáo Word. |
| E · Kiểm thử và hiệu năng | PASS | 51 Python, 5 Vitest, 8 Edge, TypeScript/lint/build và kiểm tra dependency. Benchmark Uvicorn TCP có 12 warm-up + 100 request ảnh. Phép thử renderer và API chạy đồng thời có 4 request thật. |

[Tổng hợp và hash index](../../results/m3/summary.json) · [Restore](../../results/m3/model_restore.json) · [API acceptance](../../results/m3/api_acceptance.json) · [API samples](../../results/m3/api_samples.json) · [Browser](../../results/m3/browser_acceptance.json) · [Notebook](../../results/m3/notebook.json) · [Phép thử renderer/API](../../results/m3/simulator_concurrency.json) · [Ma trận môn học](../M3_COURSE_REQUIREMENT_MATRIX.md).

## Khởi chạy và tái kiểm

Từ gốc checkout Windows, dùng môi trường `.venv-ml` với Python 3.10.21, Torch 2.9.1+cu128, Torchvision 0.24.1+cu128. Nếu checkpoint vắng mặt, chạy helper với bundle do nhóm cung cấp theo hướng dẫn Project 1. Checkpoint phải qua kiểm hash trước khi registry sẵn sàng.

```powershell
# Terminal 1
& .\project1_api\start_m3.ps1 -Device cuda

# Terminal 2
Push-Location project2_ui/frontend
npm.cmd ci
npm.cmd run build
Pop-Location
& .\project2_ui\frontend\start_m3.ps1 -Preview -Port 4173
```

UI ở `http://127.0.0.1:4173`, Swagger ở `http://127.0.0.1:8000/docs`. Nếu local chưa có crop mẫu, chạy `python -m project1_api.m3_samples` trong môi trường dự án. MetaDrive dùng môi trường mô phỏng riêng. [Project 1](../../project1_api/README.md) · [Project 2](../../project2_ui/frontend/README.md) · [Project 3](../../project3_ml/notebooks/README.md).

### Cách đọc số đo và bằng chứng

- [Runtime Windows](../../results/m3/runtime.json) đo sáu ảnh development lặp tuần tự. P50 979 ms, P95 1.154 ms, mean 864 ms, 1,16 request/s. Nạp đến readiness 15,06 s và request lạnh 2,75 s. Peak PyTorch khoảng 526 MiB allocated và 854 MiB reserved. Tổng VRAM chụp qua driver 2.616 MiB, peak RSS tiến trình khoảng 1,52 GiB, CPU trung bình tương đương 1,17 core. Smoke CPU cho một ảnh 6,04 s. H6 desktop có phép đo và thiết bị riêng.
- [Browser acceptance](../../results/m3/browser_acceptance.json) ghi SHA-256 của các ảnh chụp PNG trong `runs/m3/screenshots/`. Tên tệp cho biết góc nhìn và kích thước. Các ảnh có nguồn mẫu lịch sử được giữ trên máy. Playwright cũng lưu JSONL thật của 6 frame trong `runs/m3/video_acceptance.jsonl`. V8 heap chỉ là bộ nhớ JS của trang đo qua CDP.
- Rà soát tương phản từ màu CSS cho các cặp chính cho kết quả 5,18:1 với chữ phụ trên nền workspace, 6,64:1 với nút chính và 7,36:1 với thông báo lỗi. Playwright xác nhận chọn box bằng bàn phím, giữ trong viewport nút xuất video ở 1366×768 và bố cục không tràn ngang ở 1024 px.
- [Simulator recording](../../results/m3/simulator_recording.json) là 32 frame RGB 640×360 từ MetaDrive, mã hóa 10 fps. Lượt chạy đồng thời giữ renderer offscreen hoạt động khi gửi bốn ảnh qua API CUDA, dùng tối đa 3.368 MiB trong các lượt chụp số liệu. Thiết kế M3 dùng bản phát lại và phân tích ngoại tuyến. Webcam, camera live và kiểm soát mô phỏng M4 là NOT_RUN tại M3.
- [Notebook](../../results/m3/notebook.json) lưu hash source/executed và thời gian chạy. Notebook chạy thật, bước huấn luyện đầy đủ để người dùng bật khi chủ động cần. GTSDB H5 có 35 ảnh confirmation; Bosch diagnostic dùng dev, fresh test vẫn bị chặn từ H; COCO H5 500 ảnh còn khoảng cách AP50 với đối chứng external pretrained.

## Tích hợp M2-F sau kiểm định

Lấy commit đã được nhóm phê duyệt vào nhánh/worktree tích hợp riêng, đối chiếu runtime, freeze, checkpoint và schema trước khi chạy. Khởi động lại API, xác nhận `/models` báo profile mới và lặp lại acceptance API/ảnh/video trên model mới. UI dùng registry và DetectionResult, tự đóng phiên cũ khi tiến trình API đổi. Kiểm thử model M2-F thật là NOT_RUN ở mốc này. Báo cáo Word cuối và đóng gói bài nộp thuộc M6.
