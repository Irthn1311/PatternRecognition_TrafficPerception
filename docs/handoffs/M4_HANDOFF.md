# M4 · Live Traffic World & Perception Integration

Simulation Lab nhận dạng camera RGB MetaDrive qua Project 1 Uvicorn TCP với năm checkpoint M2-F đã phê duyệt. MetaDrive và Torch ở hai tiến trình riêng. Camera hiện tại, ảnh đã phân tích và lịch sử từng packet có danh tính riêng. Bộ điều khiển Level A dùng hình học làn và trạng thái ego. Project 1 API ảnh/video, Project 2 bản ghi RGB và Project 3 notebook cuối kỳ tiếp tục dùng các artifact đã đóng băng.

Khởi chạy `project2_ui/start_m4.ps1`, rồi mở `http://127.0.0.1:4195/#simulation`, chọn **MetaDrive trực tiếp** và bắt đầu S01, S02 hoặc S03. Thêm `-ReuseApi` khi 8043 đã chạy M2-F CUDA. Cầu nối QA dùng 8093; launcher mặc định dùng 8091. [Hướng dẫn và endpoint](../M4_LIVE_STUDIO.md)

## Hồ sơ nghiệm thu

| Mốc | Bằng chứng |
|---|---|
| M4.0 | RTX 3050 Ti 4096 MiB, driver 576.52, i7-12700H, 16.96 GB RAM. Python 3.10.21 ở hai môi trường, Torch 2.9.1+cu128 ở API, renderer báo NVIDIA WGL. Xác minh năm checkpoint, năm mã nguồn khóa, freeze và 11 receipt M3-I. [Môi trường](../../results/m4/environment.json) · [Integrity](../../results/m4/integrity.json) · [Concurrency](../../results/m4/concurrency.json) |
| M4.1 | S01 STOP trên PG S, S02 giao lộ PG X và đèn theo tick, S03 xe con, xe tải, người đi bộ, xe đạp. Đổi màu tại cùng pose làm thay đổi RGB, StateObservation/LiDAR/actor context giữ nguyên. Lặp lại với một actor trong structured observation. [Actor motion](../../results/m4/moving_actors.json) · [Vision-only](../../results/m4/vision_only_paired_actor.json) · [Lifecycle](../../results/m4/lifecycle.json) |
| M4.2 | Một request đang xử lý, một ảnh chờ. Bridge ghép JPEG theo SHA-256 với response và strict session. Giữ nguồn gốc kết quả sau pause, reset hoặc đổi episode. Ảnh live dùng đồng hồ host được kiểm chứng qua TCP. [Timeline](../../results/m4/live_timeline.json) · [Soak](../../results/m4/live_transport.json) · [Resilience](../../results/m4/resilience.json) |
| M4.3 | Chế độ live và bản ghi, hai vùng ảnh đúng nguồn, chọn ROI, PNG, xuất JSON/JSONL, xem lại qua cache, điều khiển bằng bàn phím và layout ba kích thước. [Edge](../../results/m4/browser_acceptance.json) · [Visual audit](../../results/m4/visual_audit.md) |
| M4.4 | 90/90 ảnh, chín episode với ba seed khác phát triển. Chấm theo IoU ≥ 0,50, ghép một-một theo detector score, xác nhận fine label tại match. [Protocol](../M4_EVALUATION_PROTOCOL.md) · [Manifest](../../results/m4/evaluation_manifest.json) · [Metrics theo episode](../../results/m4/evaluation.json) |
| M4.5 | Bộ kiểm thử hồi quy, launch/cleanup, thực nghiệm soak và gói ảnh cục bộ. [Summary](../../results/m4/summary.json) · [Checksums](../../results/m4/SHA256SUMS.txt) |

Bộ hồi quy gồm 77 pytest, 18 Vitest và 18 hành trình Edge. TypeScript, ESLint và Vite production build đều đạt. Thử nghiệm live bao gồm pause, resume, reset, đổi cảnh, stop, reconnect và xem lại đúng JPEG. Kiểm tra HTTP dùng instance header sai, timestamp tương lai, trường GT và API thiếu checkpoint. Kiểm tra lỗi renderer là lỗi được tiêm có chủ đích. Restart API ngay trong một phiên live và tuổi ảnh lúc trình duyệt trình bày chưa được đo trong soak. [Test receipts](../../results/m4/test_results.json) · [Resilience](../../results/m4/resilience.json)

## Hiệu năng và chất lượng

Soak ba cảnh ghi 289 response được chấp nhận trong 129,8 giây hoạt động, tương đương 2,23 kết quả/giây. Camera khoảng 4,91 ảnh/giây. Capture→response P50 563 ms, P95 672 ms; TCP P50 469 ms, P95 516 ms. VRAM toàn thiết bị cao nhất quan sát được 3.751/4.096 MiB. Đối chiếu trên cùng năm JPEG, mỗi điều kiện có năm warm-up và 10 lần đo. P50 500 ms ở cả hai điều kiện. P95 516 ms chỉ API và 532 ms khi cùng render. Tốc độ là số đo trên laptop ở 640×360 và thuộc workload này. Sampling VRAM và peak working set Windows là các phép đo khác nhau.

| Lớp | GT | TP | FP | FN | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| STOP/biển | 60 | 57 | 1 | 3 | 98,3% | 95,0% | 96,6% |
| Đèn giao thông | 30 | 12 | 36 | 18 | 25,0% | 40,0% | 30,8% |
| Xe con | 30 | 21 | 0 | 9 | 100% | 70,0% | 82,4% |
| Xe tải | 30 | 23 | 12 | 7 | 65,7% | 76,7% | 70,8% |
| Người | 30 | 20 | 23 | 10 | 46,5% | 66,7% | 54,8% |
| Xe đạp | 30 | 0 | 0 | 30 | — | 0% | 0% |

Macro F1 55,9% trên sáu lớp có support. STOP có 57/60 đúng end-to-end. Đèn có 12/30 đúng end-to-end, gồm 12/12 xanh, 0/9 đỏ và 0/9 vàng. Ba dự đoán đèn được chấp nhận còn lại không khớp GT; đối chiếu ảnh hỗn hợp cho thấy một số dự đoán đèn nằm trên thân xe. Có ví dụ người đi bộ bị biển che một phần. Hộp GT là proxy phần nhìn thấy, có ghép chiếu và sai khác RGB khi ẩn từng actor. Kết luận giới hạn trong mô phỏng với ba layout mỗi cảnh.

## M5

274/289 kết quả live vượt 350 ms. Track ID chỉ xuất hiện ba lần trong timeline. Bằng chứng hiện tại phù hợp demo quan sát Level A. M5 điều khiển cần một đánh giá riêng về tuổi dữ liệu, nhận dạng đỏ/vàng, quan hệ đèn với stop line và hành vi khi không quan sát được; chưa có căn cứ gắn vào action arbitration hoặc supervisor 250 ms.

## Bằng chứng cục bộ

`runs/m4/evaluation` chứa 90 JPEG, annotation và raw predictions đã ghép theo SHA-256. `runs/m4/soak` chứa JPEG và JSON cùng packet. ZIP kiểm định visual đặt cạnh repository, gồm ảnh Edge ở 1024/1366/1920 DPR2, ảnh RGB, các audit sheet và đoạn xem lại được tạo từ frame đã phân tích. Tệp lớn và checkpoint tiếp tục lưu cục bộ. [Chỉ mục và kết quả kiểm định ZIP](../../results/m4/visual_archive.json)
