# M3-R · Handoff Application Quality & Integration Readiness

**M3_R_APPLICATION_READY · FINAL_MODEL_INTEGRATION_PENDING**

Nhánh `feat/m3-r-product-polish`, đặc tả `db87e3337036f429f909a7652365bdc7a2431f27`, baseline M3 `f3b9e04d7efdc41c21b43f7e15de5e023d6d09e0`. M3-R được kiểm tra trên Windows bằng Edge, Uvicorn TCP và RTX 3050 Ti 4 GB. Handoff và kết quả thực nghiệm M3 giữ làm baseline.

| Mốc | Kiểm tra |
|---|---|
| R0 · Baseline | Đối chiếu 8 PNG M3, chụp bổ sung 4 trạng thái ở 1024 px, xem ảnh và đóng ZIP baseline riêng. |
| R1 · Workspace | Registry chấp nhận hash null cho model thiếu hoặc lỗi. Tách ngoại tuyến, sai schema và sẵn sàng một phần. Kiểm nghiệm SignCNN thiếu/sai và LightCNN độc lập. Workspace giữ media/kết quả qua lần poll lỗi; response gắn với instance, model và checkpoint lúc gửi. |
| R2 · Video | Chế độ strict xử lý TTL/eviction, trùng frame và thay đổi clock domain, với kiểm tra session lại khi nhận kết quả inference. Client cũ tiếp tục dùng giao thức trước. Replay dùng JPEG thật đã gửi, cache 64 MiB JPEG hoặc 300 frame trong một lượt. |
| R3 · Hiển thị | Nhãn fine và trạng thái trên overlay, D/C riêng, ROI đúng frame và track. PNG giữ lớp/bộ lọc hiển thị; JSON gốc giữ tất cả detection. Kiểm tra trực quan 1366, 1920 và 1024 px. |
| R4 · Tích hợp | Launcher có `-Profile`, registry có trạng thái từng model. Receipt đang chạy đối chiếu hash freeze và registry. Nghiên cứu giữ metric lịch sử theo cohort và thiết bị. Môi trường Windows mới qua `uv pip check`, inference CPU và kiểm tra restart thật. |
| R5 · Hồi quy | 56 Python, 18 Vitest và 15 kịch bản Edge trên Uvicorn TCP đều qua. Build, typecheck và lint qua. 5/5 checkpoint khớp SHA-256. Đối chiếu 8 input CUDA với M3. |

[Tổng hợp mốc và hash](../../results/m3r/summary.json) · [TCP/parity](../../results/m3r/api_acceptance.json) · [Browser](../../results/m3r/browser_acceptance.json) · [Visual audit](../../results/m3r/visual_audit.md) · [Ma trận môn học](../M3_COURSE_REQUIREMENT_MATRIX.md).

## Chạy lại

Đọc cài đặt Windows và sample JSON trong Project 1. Profile M2-H dùng bundle local và năm hash đã đóng băng. Cài UI theo npm lockfile, chạy API và frontend qua hai terminal. [Project 1](../../project1_api/README.md) · [Project 2](../../project2_ui/frontend/README.md) · [Project 3](../../project3_ml/notebooks/README.md).

Video phân biệt vị trí media nguồn và mốc tua của JPEG đã gửi. Track ID chỉ có ý nghĩa trong episode và tiến trình đã tạo nó. Nếu POST thành công không chắc chắn vì cancel, network hoặc timeout, lần chạy tiếp bắt đầu episode mới từ mẫu tiếp theo chưa nhận. Khi tiến trình hoặc profile đổi, lượt cũ dừng và vẫn có thể replay/xuất kết quả với provenance ban đầu. Khi chỉ ngắt poll mà phiên thực tế còn hợp lệ, lượt paused có thể tiếp tục cùng episode.

Phép đo latency ngắn trên sáu ảnh development dùng một warm-up mỗi ảnh. Median TCP là 972 ms ở baseline thu trong M3-R và 1.118 ms ở lượt M3-R. Đây là mẫu ngắn trên Windows, có thể dao động theo tải máy và cache. Benchmark 100 request công bố ở M3 được giữ riêng. Các giá trị timing và ID sinh mới được loại khỏi so sánh parity; nhãn, box, score và phiên bản model được đối chiếu. [Parity](../../results/m3r/api_acceptance.json) · [Môi trường mới](../../results/m3r/fresh_install.json).

## Phạm vi còn lại

Tích hợp M2-F cần commit đã duyệt, runtime thật, manifest và checkpoint đúng hash. Đưa chúng qua nhánh tích hợp riêng, đăng ký profile và receipt với đường dẫn đã duyệt, rồi chạy lại API, video, notebook và parity theo contract mới. M3-R chưa chạy bundle M2-F. Live webcam, M4, huấn luyện mới và bài Word/ZIP nộp chính thức nằm ngoài nghiệm thu lần này.

ZIP kiểm định lưu local, gồm 12 ảnh before, 17 ảnh after, visual audit và manifest. Đã đọc lại CRC và SHA-256 từng thành phần trong ZIP. Bằng chứng fault injection trong Edge chỉ dùng để kích hoạt lỗi kết nối, contract và hàng đợi có kiểm soát. TTL, checkpoint thiếu/sai, parity và dự đoán chạy trên backend thật. [Chỉ mục ZIP](../../results/m3r/visual_package.json).
