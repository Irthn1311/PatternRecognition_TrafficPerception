# Nghiệm thu nâng cấp sau bàn giao

Đối chứng là M2-F FP32, trên RTX 3050 Ti Laptop 4 GiB. Worktree xuất phát từ `b903a750edef5cf075e06d0e9ad6a527a582ea30`, kế thừa bản sửa J01 ở `8ef57f3`. Hai bundle gốc qua CRC và SHA-256. Năm trọng số, năm file source đóng băng và các ngưỡng M2-F khớp freeze. Notebook chỉ thực thi inference và bài minh họa forward/loss. Training là `NOT_RUN`. [Môi trường và hash](../results/post_handoff_no_train/preflight/) · [Freeze gốc](../results/m2f/freeze.json).

## P · Tốc độ nhận dạng · P_PASS

FP32 lookup tái sử dụng giá trị chuẩn hóa RGB 8-bit đã tính trước theo từng kênh. Resize bilinear, canvas, tensor FP32, tile, forward, ngưỡng, decode, NMS và ROI dùng cùng đường xử lý. Kiểm thử đơn vị xác nhận pixel FP32 và layout bộ nhớ bằng đúng bản freeze. Gallery parity khớp 21/21 response đã chuẩn hóa qua bốn endpoint, với IoU thấp nhất 1,0 và sai lệch điểm bằng 0 trên các box ghép được. [Lookup parity](../results/post_handoff_no_train/performance/lookup-tcp/parity.json).

| Đo qua Uvicorn TCP, 90 request mỗi cấu hình trong từng cặp | FP32 gốc | Ứng viên | P50 giảm |
| --- | ---: | ---: | ---: |
| FP32 lookup · P50 / P95 | 496,0 / 546,0 ms | 419,5 / 465,4 ms | **15,43%** |
| FP16 forward · P50 / P95 | 497,6 / 554,5 ms | 512,5 / 579,8 ms | −3,00% |

FP32 lookup tăng thông lượng tuần tự từ 2,01 lên 2,38 request/s. Peak CUDA allocated là 221,88 MiB và reserved là 328,00 MiB ở cả hai nhánh của phép so sánh FP32 lookup. Peak working set Windows trong ba block là 1.465,65 MiB → 1.441,89 MiB. GPU toàn thiết bị lấy mẫu tối đa 2.405 → 2.524 MiB. Cả 90 request nóng ở mỗi nhánh đều thành công. P50 theo block lần lượt giảm 10,83%, 18,59% và 16,26%. Startup và request lạnh lưu theo từng process. Channels-last làm median engine chậm hơn trong phép đo có hook, nên dừng ở profiler. FP16 tiến hành hết phép đo TCP, có sai lệch điểm tối đa 0,000486 trên gallery và không được phát hành. [Lookup](../results/post_handoff_no_train/performance/lookup-summary.json) · [FP16](../results/post_handoff_no_train/performance/fp16-summary.json) · [Profiler](../results/post_handoff_no_train/performance/stage-profile.json).

Khi cần dùng lookup, chạy `.project2_uistart_m4.ps1 -ExecutionPolicy fp32-lookup`. Với API riêng, truyền `-Profile m2f -Device cuda -ExecutionPolicy fp32-lookup` vào `project1_apistart_m3.ps1`. Xem `full_frame.execution.policy` tại `/models`. Launcher mặc định chọn `fp32`. Mỗi episode ghim policy đã chọn cùng model hashes, ngưỡng và instance. Nếu registry đổi, bridge chặn tiến vật lý đồng bộ theo cơ chế mất nhận dạng hiện hành.

## C · Điều khiển theo xe và người đi bộ

**C_PARTIAL · chỉ chẩn đoán.** Trong 16 ảnh hiệu chuẩn 3–15 m, có 9 phép đo hợp lệ, 6 ảnh không ghép được detection và 1 box bị cắt hoặc quá nhỏ. Trên 9 phép đo hợp lệ, sai số tuyệt đối trung vị 0,19 m, P95 1,79 m và bias +0,46 m. 4/4 hộp hợp lệ trong làn và 5/5 hộp ngoài làn được phân loại đúng. Cả bốn detection xe cùng làn ở 3–15 m đều không ghép được đối tượng. Kết quả hình học có điều kiện và số lượng ít. [Hiệu chuẩn chi tiết](../results/post_handoff_no_train/control/calibration-summary.json).

Tập khóa ban đầu chạy đủ 10 lượt policy và hai đối chứng. Policy hoàn thành 5 lượt và va chạm 5 lượt. Cảnh làn kề, xe ngược chiều và người đứng ngoài làn đều hoàn thành với 0 lần phanh khẩn cấp. Cảnh xe dừng, xe chậm, biến thể xe dừng và xe đứng sau đèn xanh đều có va chạm. Ở `C-lead-stop`, controller giảm ga theo box đến tick 48, sau đó box biến mất ở tick 51, 54 và 57. Tại tick 57 khoảng hở dọc do evaluator tính còn 0,81 m. Bullet xác nhận tiếp xúc `journey-car`. Policy ở pha giữ cự ly chưa chuyển sang giữ phanh, nên mất box trả quyền điều khiển về ga theo tuyến. Ở ca mất hiệu chuẩn, ba phản hồi liên tiếp gây phanh giữ; sau khi khôi phục hiệu chuẩn lượt vẫn va chạm. Cảnh đèn xanh có nhãn xanh từ model thật, nhưng không có tổ hợp đèn xanh và phanh hazard thành công. [Từng lượt và ảnh RGB](../results/post_handoff_no_train/control/confirmation/) · [Bảng kết cục và khoảng hở](../results/post_handoff_no_train/control/confirmation-summary.json).

Hai lượt người băng qua ban đầu phát hiện sai chiều trong hình học cảnh: dấu trục ngang của MetaDrive đưa người ra xa làn. Chúng giữ nguyên trong dữ liệu gốc và không được tính là bằng chứng nhường thành công. Manifest bổ sung đổi đúng hướng của người, giữ vị trí xuất phát, thời điểm, tốc độ, policy và trọng số.

- `C-person-cross-direction-check`: đối chứng va chạm với người tại tick 49. Policy có 1 quyết định nhường và 5 phản hồi giữ khi thiếu quan sát đáng tin, sau đó đi hết 28,27 m. Khoảng hở thân xe theo evaluator nhỏ nhất 2,26 m.
- `C-person-cross-new-direction-check`: policy phanh nhường, giữ khoảng hở nhỏ nhất 3,04 m và không va chạm. Policy ghi 34 phản hồi giữ phanh do chưa xác nhận clear cùng track, kể cả sau khi người đã ra khỏi làn. Lượt hết ngân sách tại 12,50 m. Kết quả này chưa đạt tiêu chí đi tiếp sau khi đường đã thoáng.

[Bố trí bổ sung đã khóa](../results/post_handoff_no_train/control/crossing-direction-manifest.json) · [So sánh điều khiển người đi bộ](../results/post_handoff_no_train/control/crossing-direction-summary.json) · [Raw RGB và receipt](../results/post_handoff_no_train/control/crossing-direction/).

Hình học và thời điểm cảnh đã khóa trước khi chạy. Bản đường MetaDrive dùng seed 31 ở cả hai nhãn cấu hình 71/79. Kết luận chỉ bao phủ bố trí và thời điểm đã đo trên bản đồ đó. Các mốc tuyến dài trong trường metadata kế thừa của `ControlCourse` mô tả J01. Dùng manifest cảnh và độ dài `end_m` để đọc tuyến kiểm thử ngắn. Thay đổi điều khiển không được đưa vào Studio, và bốn endpoint giữ hợp đồng khoảng cách của upload thông thường.

## Đo và tái lập

- Hai profile trong mỗi block dùng cùng byte ảnh, resolution, thứ tự, hai thread OMP/MKL, checkpoint, ngưỡng và tracking. Mỗi profile có 12 warm-up và 30 request ở mỗi block AB/BA/AB qua Uvicorn loopback. Video dùng JPEG tại 1,5 s, với SHA khóa trước đo. Các request latency chạy tuần tự. Các hook đồng bộ dùng để định vị điểm nghẽn riêng, không đưa thời gian hook vào P50/P95. Latency từng adapter bao gồm phần chuẩn bị, truyền tensor, forward và hậu xử lý. Client JSON có cột đo riêng. GPU total là mức lấy mẫu toàn thiết bị, khác allocator của tiến trình. [Manifest](../results/post_handoff_no_train/performance/manifest.json) · [Số liệu](../results/post_handoff_no_train/performance/).
- Phép kiểm gallery đối chiếu schema và dự đoán qua bốn endpoint, ghép class + IoU ≥0,5 rồi so nhãn ROI. Gallery là tập demo. COCO confirmation 600 và Bosch development diagnostic 732 của M2-F thiếu cục bộ. AP/F1/recall ghép cặp trong task này là `NOT_RUN`. Không đo lại independent Bosch. [Cohort lịch sử](../results/m2f/confirmation.json).
- C dùng RGB camera cố định 640×360, lens và pose camera/ego, heading làn từ hình học tĩnh. Tia qua tâm và hai mép đáy box giao mặt đường để ra khoảng hở dọc, footprint ngang và độ bất định. Bộ điều khiển nhận track, clock và phép đo từ box. Tiến trình kiểm tra đối chiếu track và độ mới trước khi cho tiến vật lý tối đa ba tick 0,1 s sau mỗi phản hồi. Vị trí động, box chiếu từ actor và Bullet chỉ vào evaluator. Bốn phép phanh từ khoảng 1–4 m/s cho cận thực nghiệm nhỏ nhất 10,835 m/s² theo quãng đường. Cận dùng trong bộ điều khiển là 8,668 m/s². [Manifest cảnh](../results/post_handoff_no_train/control/manifest.json) · [Đo phanh](../results/post_handoff_no_train/control/brake.json).
- Dùng [hướng dẫn Windows](TEAM_START_HERE.md) để khôi phục hai bundle và mở M2-F CUDA TCP. Dùng Python môi trường API có `psutil`. Các JPEG đã khóa được lưu cùng kết quả để tái lập byte đầu vào. Dùng Python môi trường MetaDrive để chạy lệnh control. Đích `runs/` lưu cục bộ. Giữ manifest đã khóa để thử lại cùng input, và đối chiếu output của `--lock` với manifest Git.

```powershell
& $ml -m tools.no_train_profile runs/no-train-profile.json
New-Item -ItemType Directory -Force runs/post_handoff_no_train/video_frames
Copy-Item results/post_handoff_no_train/performance/video_frames/*.jpg runs/post_handoff_no_train/video_frames/
& $ml -m tools.no_train_benchmark results/post_handoff_no_train/performance/manifest.json runs/no-train-lookup --policy fp32-lookup
& $world -m tools.no_train_control results/post_handoff_no_train/control/manifest.json runs/no-train-confirm --set confirmation --brake results/post_handoff_no_train/control/brake.json --api-port 8043
& $ml -m tools.no_train_evaluate outcomes runs/no-train-confirm runs/no-train-outcomes.json
```

## J01 và hồi quy sản phẩm

J01 hiện tại được chạy lại trên cấu hình mặc định sau bản sửa xe đỏ. Cả ba lượt kết thúc `completed` và không ghi va chạm. Quan sát đi 165,107 m trong 78,375 s wall. Đồng bộ lịch gốc đi 165,043 m trong 137,953 s wall. Đồng bộ lệch 59 tick đi 165,248 m trong 153,172 s wall với ngân sách 180 s, ghi 6 quyết định vàng, 18 đỏ và 1 xanh. [Receipt mới](../results/post_handoff_no_train/regression/) · [Bản sửa J01 và kết quả lịch sử](J01_LEAD_CLEARANCE.md).

| J01 | FP32 gốc wall | FP32 lookup wall | Kết cục cả hai |
| --- | ---: | ---: | --- |
| Quan sát | 78,375 s | 75,266 s | Hoàn thành tại tick 429 |
| Đồng bộ lịch gốc | 137,953 s | 121,750 s | Hoàn thành tại tick 502 |
| Đồng bộ lệch 59 tick | 153,172 s | 131,390 s | Hoàn thành tại tick 582 |

Sáu lượt hoàn thành với cùng quãng đường tới sai số dưới 0,01 m trong mỗi cặp. Hai chế độ đồng bộ có cùng số quyết định cho STOP và từng tín hiệu. P95 từ capture đến response của lịch gốc là 563 → 485 ms và của lịch lệch là 579 → 453 ms. Median đọc RGB và mã hóa JPEG của lookup là 47/46/32 ms theo ba lượt. Các thời gian wall J01 là kiểm chứng tích hợp trên laptop với tải nền thực tế. Dùng phép đo TCP ghép cặp ở phần P để định lượng tốc độ. Hai lần khởi tạo renderer đầu của lượt đồng bộ lookup gặp lỗi bộ nhớ host khi các stack kiểm thử còn hoạt động. Hai lượt chạy lại nối tiếp với Uvicorn sản phẩm đều hoàn thành sau khi giải phóng các stack đã kiểm xong. [So sánh J01](../results/post_handoff_no_train/regression/j01-comparison.json) · [Lỗi và lần chạy lại](../results/post_handoff_no_train/regression/j01-runtime-attempts.json).

**Hồi quy sản phẩm.** 92 pytest, 18 Vitest, typecheck, ESLint và build qua. Bốn endpoint và gallery 46 mẫu được đối chiếu qua Uvicorn TCP ở CPU FP32, CUDA FP32 và CUDA FP32 lookup. Edge thử Image Lab, Video Lab, replay, hình học overlay, ROI và bốn góc camera. Launcher lookup chạy thật qua TCP, đồng bộ và dừng tại đúng episode. Trong lúc pause, chuyển góc quan sát giữ nguyên tick và số submit. Notebook 6 cell qua inference CPU. Training được ghi `NOT_RUN`. [Receipt kiểm thử](../results/post_handoff_no_train/regression/) · [Ảnh Edge](../results/post_handoff_no_train/regression/screenshots/).

[Bản tóm tắt máy đọc](../results/post_handoff_no_train/summary.json) · [SHA-256 của bằng chứng](../results/post_handoff_no_train/SHA256SUMS.txt).
