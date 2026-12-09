# M4 · Bàn giao kỹ thuật cho nhóm

**STOP_FOR_FINAL_HANDOFF**. Xem trạng thái từng mốc, commit đã thử, kiểm thử và chỉ mục file trong summary. ZIP riêng là bản giao cho hai thành viên; GitHub giữ source, tài liệu và receipt. [Summary](../../results/m4handoff/summary.json) · [Hướng dẫn từ ZIP](../TEAM_START_HERE.md) · [Nguồn báo cáo/slides](../TEAM_REPORT_SOURCE.md)

Sản phẩm gồm REST API M2-F, Recognition Studio, notebook và MetaDrive Level A. Chạy demo tại project bằng `.project2_uistart_m4.ps1` sau khi cài hai môi trường và build UI. CPU có quy trình dùng ảnh và video bản ghi riêng. M4 giữ camera mới và ảnh đã phân tích riêng, đồng thời ghi stale khi quá 350 ms. M5 chưa triển khai. Nội dung chính thức cho báo cáo và slides thuộc phần việc của nhóm nhận bàn giao.

Ảnh mô phỏng dùng cho demo được đánh dấu provenance. Notebook bàn giao giữ kiến trúc/loss và dùng đúng GTSDB TRAIN 00000 từ nhà phát hành. Năm checkpoint và receipt cấu hình gốc đã được kiểm. Gói có tên nguồn và hash đối với dữ liệu lịch sử ngoài gói. Kho Git giữ nguyên notebook lịch sử.

Nghiệm thu recipient dùng thư mục giải nén mới có dấu cách trên cùng máy Windows. Kết quả mức máy khác chưa đo. Ý nghĩa kết quả H0–H3, giới hạn của simulator và những phần cần lấy từ upstream được liệt kê trong biên bản. [M4 trước closeout](M4_HANDOFF.md) · [M2-F freeze](../../results/m2f/freeze.json)

- **H0:** Standalone đã chạy S01–S03 ở gốc repo và từ thư mục khác có dấu cách. `-ReuseApi` giữ đúng instance CUDA. Probe thứ hai dừng Uvicorn trong lúc có request live và khởi động tiến trình mới. Bridge giữ nguyên JPEG và JSON cũ, rồi mở strict session mới. [Launcher](../../results/m4handoff/launcher.json) · [Restart](../../results/m4handoff/restart.json)
- **H1:** Có năm checkpoint, receipt huấn luyện F2/F3, bốn đầu vào demo và manifest. Ảnh GTSDB TRAIN lấy riêng có kiểm hash. Torch CUDA, Torch CPU và world cài fresh; sản phẩm không cần checkout cũ khi chạy. [Fresh install](../../results/m4handoff/fresh_install.json) · [Notebook](../../results/m4handoff/notebook.json)
- **H2:** Gói chứa source pin, bằng chứng M2-F, 90 mẫu mô phỏng đã thu ở M4 và nguồn chuẩn bị báo cáo. Quyền ảnh COCO/GTSDB/Bosch và các artifact phải lấy từ nhà phát hành được ghi trong hướng dẫn. [Manifest gói](../../results/m4handoff/release_archive.json)
- **H3:** Bốn endpoint chạy qua Uvicorn thực trên cả hai bản Torch. Edge chạy các luồng CPU, live và hồi quy. [Kiểm thử](../../results/m4handoff/tests.json) · [API CUDA](../../results/m4handoff/api-cuda.json) · [API CPU](../../results/m4handoff/api-cpu.json)

Đo thời gian tại Edge đối chiếu được đúng JPEG và canh khoảng thời gian với đồng hồ bridge. Receipt ghi mẫu replay đã dừng nên khoảng capture→RAF bao gồm thao tác QA. Thời gian hiển thị vật lý chưa đo, và benchmark M4 lịch sử giữ nguyên. Các số 0 trong trường max theo cảnh lịch sử là chênh lệch giữa các giá trị cực đại tích lũy; kiểm toán xác nhận mỗi cảnh có tối đa một ảnh chờ và một request đang gửi. [Timing](../../results/m4handoff/timing.json) · [Đính chính cách đọc M4](../../results/m4handoff/historical_scope.json)
