# Bàn giao TrafficPerception

Nhánh `feat/product-demo-final`, điểm bắt đầu `3c6f8874cdcf8732d33ac4496699fa5c098c2e99`, bản ứng dụng kiểm thử `df536ea8f55800badba83a6e188e93c7565708c0`. Bản `948fe7e` bổ sung đổi camera khi tuyến đã kết thúc, được kiểm riêng bằng MetaDrive TCP. GitHub chứa source, notebook, mẫu và bằng chứng được phép công bố. Thành viên nhận bàn giao khôi phục hai bundle M2-F gốc theo [Start Here](../TEAM_START_HERE.md). [Summary xác minh](../../results/product_demo/summary.json) · [Thử camera sau khi kết thúc](../../results/product_demo/journey-terminal-view.json).

| Giai đoạn | Kết quả và bằng chứng |
|---|---|
| A · khảo sát và pilot | Soát 6 workspace ở 3 kích thước, giữ ảnh gốc. 7 khung development kiểm M2-F TCP CUDA và ROI chẩn đoán, tách lỗi detection đèn đỏ/vàng và crop. [Visual audit](../../results/product_demo/visual-audit.md) · [Pilot](../../results/product_demo/feasibility.json). |
| B · tuyến và điều khiển | Cảnh J01 liên tục 165 m với hai giao lộ, typed transport, hai pane, ba view RGB và overhead CPU. A0 và ba lượt B đã khóa cho thấy STOP, xanh và ở B2 có đỏ/vàng; ba lượt va chạm, B2 hết ngân sách thời gian. [Protocol](../PRODUCT_JOURNEY_PROTOCOL.md) · [Evaluator](../../results/product_demo/journey-metrics.json) · [Các lượt đầy đủ](../../results/product_demo/journey/) · [API offline](../../results/product_demo/journey-offline.json). |
| C · Recognition Studio | Sáu workspace, 46 mục gallery có provenance, thumbnail và nhóm tìm kiếm, nhãn gọn, toggle điểm, ROI, PNG/JSON và replay chính xác. [Gallery](../../demo_gallery/README.md) · [Browser](../../results/product_demo/browser-product.json) · [Ảnh tương tác](../../results/product_demo/screenshots/interaction/). |
| D · ba project và nguồn học thuật | API CPU/CUDA phục vụ bằng năm trọng số M2-F đúng hash. Notebook CPU dựng mô hình, gán mục tiêu, tính loss và chạy inference. Tái hiện bảng/curve lịch sử bằng các receipt đã kiểm. [API](../API.md) · [Notebook đã chạy](../../results/product_demo/notebook/final_product_recognition.executed.ipynb) · [Nguồn viết](../TEAM_REPORT_SOURCE.md). |
| E · đóng lần nghiệm thu | Worktree Windows mới, cài lại UI với lock, dùng các Python env đã xác minh trên laptop, khôi phục hai bundle và fetch một ảnh TRAIN từ upstream. Có kiểm hồi quy và Edge Uvicorn TCP. [Bundle restore](../../results/product_demo/bundle-restore.json) · [Test results](../../results/product_demo/tests.json) · [Integrity](../../results/product_demo/integrity.json) · [SHA-256](../../results/product_demo/SHA256SUMS.txt). |

## Hành vi J01

Cập nhật trên `main`: xe đỏ chuyển sang làn cùng chiều kế bên trước điểm dừng. Sau sửa, ba lượt mới đều qua mốc 165 m mà không va chạm, gồm một lượt quan sát và hai lượt đồng bộ M2-F. Lượt lệch pha cần 148,7 s wall với giới hạn mới 180 s. Bảng bên dưới ghi bốn lượt nghiệm thu ban đầu. [Báo cáo J01](../J01_LEAD_CLEARANCE.md) · [Kết quả sau sửa](../../results/j01_lead_clearance/summary.json).

| Hành vi | Trạng thái | Giới hạn |
|---|---|---|
| STOP theo nhãn | PASS | 3/3 lượt đồng bộ dừng trước vạch, nhả ở 3,58 m và 0,0031 m/s sau bốn quyết định dừng liên tiếp. |
| Giữ vì đèn vàng và đỏ | PASS trong B2 | 6 quyết định vàng, 18 đỏ, đều đối chiếu đúng pha và ga/phanh âm trước vạch. Tính lặp lại trên nhiều bố trí chưa được xác nhận. |
| Đi theo xanh | PASS trong J01 | 3/3 lượt đồng bộ quyết định đi tiếp từ nhãn xanh đã liên kết, ở khoảng 3,57–3,72 m trước vạch. |
| Mất API | PASS trong thử TCP offline | Tick đứng tại 0 trong thử 5 s, camera quan sát vẫn có ảnh, 0 inference. Thử restart của client ảnh/video ghi trong hồi quy. |
| Người đi bộ và xe trước | BLOCKED cho điều khiển | Chưa có khoảng cách/cùng làn đã hiệu chuẩn. Vẫn hiển thị detection và track khi có. |
| Hoàn thành liên tục | FAIL | A0, B0 và B1 va chạm ở ~164,6 m. B2 đi 154,4 m và kết thúc tại giới hạn wall-time. |

Mỗi quyết định đồng bộ lưu tick, hash, API instance, action và pose; chỉ tiến tối đa 0,3 s sim. Các lượt B có P50 chụp → phản hồi 485–500 ms, P95 547–610 ms, wall/sim khoảng 2,55–2,64. Peak lấy mẫu GPU toàn thiết bị 3.587/4.096 MiB trong A0 khi chạy cùng thu gallery, không gặp OOM. CPU chạy ảnh/video/notebook và bản ghi RGB. Windows 11 và RTX 3050 Ti là môi trường nghiệm thu. Máy của hai thành viên tiếp nhận chưa được chạy.

Hồi quy ghi 80 pytest, 18 Vitest và 19 Edge legacy PASS. Test Edge thứ 20 của 05R giả định gallery cũ bốn mục. Kịch bản CPU cho bản này thay phần kiểm tương đương, sử dụng gallery mới, inference ROI và ảnh, replay không phát sinh request, JSONL và Research từ Uvicorn TCP. [Browser CPU](../../results/product_demo/browser-cpu.json) · [Kiểm thử](../../results/product_demo/tests.json).

## Tiếp quản

1. Khôi phục hai bundle, mở `/models` rồi demo ba project theo [Start Here](../TEAM_START_HERE.md).
2. Dùng [nguồn báo cáo](../TEAM_REPORT_SOURCE.md), [ma trận](../M3_COURSE_REQUIREMENT_MATRIX.md) và [bảng thực nghiệm](../EXPERIMENTS.md) khi làm phần nộp bài.
3. Giữ [các vấn đề mở](../OPEN_ISSUES_AND_NEXT_STEPS.md) làm phạm vi phát triển của nhóm nhận. Khi cần bản mốc cũ, dùng [05R tại 5bcbe817](https://github.com/Irthn1311/PatternRecognition_TrafficPerception/tree/5bcbe817) với tài nguyên đã chuyển giao lúc đó.

**STOP_FOR_TEAM_TRANSFER**.

## Kiểm tra sau bàn giao

Đợt không huấn luyện có benchmark mới, kiểm định điều khiển dựa trên RGB và chạy lại J01 sau bản sửa xe đỏ. Điểm đóng băng và các bảng nghiệm thu lịch sử ở trên dùng để đối chứng. [Báo cáo bổ sung](../POST_HANDOFF_NO_TRAIN_RESULTS.md) · [Bằng chứng](../../results/post_handoff_no_train/).
