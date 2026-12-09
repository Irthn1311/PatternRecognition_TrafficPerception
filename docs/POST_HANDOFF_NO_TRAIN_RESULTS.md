# Nghiệm thu nâng cấp sau bàn giao

Đối chứng là M2-F FP32, trên RTX 3050 Ti Laptop 4 GiB. Worktree xuất phát từ `b903a750edef5cf075e06d0e9ad6a527a582ea30`, kế thừa bản sửa J01 ở `8ef57f3`. Hai bundle gốc qua CRC và SHA-256. Năm trọng số, năm file source đóng băng và các ngưỡng M2-F khớp freeze. Notebook chỉ thực thi inference và bài minh họa forward/loss. Training là `NOT_RUN`. [Môi trường và hash](../results/post_handoff_no_train/preflight/) · [Freeze gốc](../results/m2f/freeze.json).

<!-- GATE_RESULTS -->

## Đo và tái lập

- Hai profile trong mỗi block dùng cùng byte ảnh, resolution, thứ tự, hai thread OMP/MKL, checkpoint, ngưỡng và tracking. Mỗi profile có 12 warm-up và 30 request ở mỗi block AB/BA/AB qua Uvicorn loopback. Video dùng JPEG tại 1,5 s, với SHA khóa trước đo. Các request latency chạy tuần tự. Các hook đồng bộ dùng để định vị điểm nghẽn riêng, không đưa thời gian hook vào P50/P95. Latency từng adapter bao gồm phần chuẩn bị, truyền tensor, forward và hậu xử lý. Client JSON có cột đo riêng. GPU total là mức lấy mẫu toàn thiết bị, khác allocator của tiến trình. [Manifest](../results/post_handoff_no_train/performance/manifest.json) · [Số liệu](../results/post_handoff_no_train/performance/).
- Phép kiểm gallery đối chiếu schema và dự đoán qua bốn endpoint, ghép class + IoU ≥0,5 rồi so nhãn ROI. Gallery là tập demo. COCO confirmation 600 và Bosch development diagnostic 732 của M2-F thiếu cục bộ. AP/F1/recall ghép cặp trong task này là `NOT_RUN`. Không đo lại independent Bosch. [Cohort lịch sử](../results/m2f/confirmation.json).
- C dùng RGB camera cố định 640×360, lens và pose camera/ego, heading làn từ hình học tĩnh. Tia qua tâm và hai mép đáy box giao mặt đường để ra khoảng hở dọc, footprint ngang và độ bất định. Bộ điều khiển nhận track, clock và phép đo từ box. Tiến trình kiểm tra đối chiếu track và độ mới trước khi cho tiến vật lý tối đa ba tick 0,1 s sau mỗi phản hồi. Vị trí động, box chiếu từ actor và Bullet chỉ vào evaluator. Bốn phép phanh từ khoảng 1–4 m/s cho cận thực nghiệm nhỏ nhất 10,835 m/s² theo quãng đường. Cận dùng trong bộ điều khiển là 8,668 m/s². [Manifest cảnh](../results/post_handoff_no_train/control/manifest.json) · [Đo phanh](../results/post_handoff_no_train/control/brake.json).
- Dùng [hướng dẫn Windows](TEAM_START_HERE.md) để khôi phục hai bundle và mở M2-F CUDA TCP. Dùng Python môi trường API có `psutil` và FFmpeg để chạy lệnh performance. Dùng Python môi trường MetaDrive để chạy lệnh control. Đích `runs/` lưu cục bộ. Giữ manifest đã khóa để thử lại cùng input, và đối chiếu output của `--lock` với manifest Git.

```powershell
& $ml -m tools.no_train_profile runs/no-train-profile.json
& $ml -m tools.no_train_benchmark runs/no-train-manifest.json runs/post_handoff_no_train/video_frames --lock
& $ml -m tools.no_train_benchmark results/post_handoff_no_train/performance/manifest.json runs/no-train-lookup --policy fp32-lookup
& $world -m tools.no_train_control results/post_handoff_no_train/control/manifest.json runs/no-train-confirm --set confirmation --brake results/post_handoff_no_train/control/brake.json --api-port 8043
& $ml -m tools.no_train_evaluate outcomes runs/no-train-confirm runs/no-train-outcomes.json
```

## J01 và hồi quy sản phẩm

J01 hiện tại được chạy lại trên cấu hình mặc định sau bản sửa xe đỏ. Cả ba lượt kết thúc `completed` và không ghi va chạm. Quan sát đi 165,107 m trong 78,375 s wall. Đồng bộ lịch gốc đi 165,043 m trong 137,953 s wall. Đồng bộ lệch 59 tick đi 165,248 m trong 153,172 s wall với ngân sách 180 s, ghi 6 quyết định vàng, 18 đỏ và 1 xanh. [Receipt mới](../results/post_handoff_no_train/regression/) · [Bản sửa J01 và kết quả lịch sử](J01_LEAD_CLEARANCE.md).
