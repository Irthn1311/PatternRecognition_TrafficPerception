# TrafficPerception

**Bản bàn giao sản phẩm** nằm trên nhánh `main` (bản đã nghiệm thu tại `3e6dae89e9458c5d94a781ea53df5862db592ddc`, giữ nguyên nhánh lịch sử `feat/product-demo-final`). Từ bản clone mới, khôi phục hai bundle M2-F đã phát hành, rồi chạy API, Recognition Studio hoặc notebook. [Bắt đầu](docs/TEAM_START_HERE.md) · [Handoff](docs/handoffs/FINAL_PRODUCT_HANDOFF.md) · [Nguồn báo cáo](docs/TEAM_REPORT_SOURCE.md) · [Giới hạn và việc tiếp nối](docs/OPEN_ISSUES_AND_NEXT_STEPS.md).

**Simulation Lab** giữ các cảnh Level A và thêm hành trình J01 hai giao lộ với bốn góc quan sát. Chế độ đồng bộ chờ nhận dạng M2-F CUDA tại tick hiện tại rồi mới tiến vật lý, với phạm vi điều khiển giới hạn. CPU chạy phân loại, ảnh, bản ghi và notebook. [Giao thức J01](docs/PRODUCT_JOURNEY_PROTOCOL.md) · [Thư viện mẫu](demo_gallery/README.md).

**Demo online trên AWS EC2** dùng Docker Compose cho Recognition Studio và API M2-F. [Hướng dẫn triển khai](deploy/ec2/README.md).

**Đồ án cuối kỳ — Phân tích và Nhận dạng mẫu, Đại học Sài Gòn**

Xây dựng hệ thống nhận thức môi trường giao thông hỗ trợ xe tự hành bằng Deep Learning.

TrafficPerception là dự án độc lập, perception-first: nhận ảnh RGB từ ảnh tĩnh, video hoặc mô phỏng; phát hiện phương tiện, người đi bộ, biển báo, đèn giao thông; phân loại chi tiết bằng mô hình do nhóm huấn luyện; tổng hợp ngữ cảnh và hỗ trợ điều khiển trong mô phỏng nếu phù hợp. Trọng tâm nghiên cứu hiện tại: TPNet tự thiết kế và huấn luyện từ trọng số ngẫu nhiên; detector pretrained chỉ làm đối chứng.

## Mục tiêu bàn giao

| Thành phần | Nội dung |
|---|---|
| Project 3 | Notebook, Python training, tối thiểu 3 thử nghiệm so sánh, checkpoint |
| Project 1 | REST API Python nhận mẫu và trả JSON từ model thật |
| Project 2 | Giao diện tương tác sử dụng REST API, tích hợp mô phỏng |
| Mức A | Nhận dạng độc lập và demo song song controller |
| Mức B | Mở rộng sau khi có bằng chứng nhận dạng đủ tốt: perception-aware Supervisor, không huấn luyện lại SAC |
| Mức C | Ngoài phạm vi: RL đa phương thức |

Chỉ nghiên cứu trong mô phỏng; không phải hệ thống điều khiển xe thực tế hoặc chứng nhận an toàn.

## Bắt đầu từ đây

1. [Master plan — phạm vi, ưu tiên, roadmap](docs/MASTER_PLAN.md)
2. [Kiến trúc và contract](docs/ARCHITECTURE_AND_CONTRACTS.md)
3. [Giao thức thực nghiệm](docs/EXPERIMENT_PROTOCOL.md)
4. [Danh mục dataset](datasets/README.md)
5. [Nguồn tham khảo và kế thừa](docs/REFERENCES_AND_REUSE.md)
6. [M0 — task bootstrap và kiểm chứng khả thi](docs/tasks/M0_BOOTSTRAP.md)
7. [M1 — task nghiên cứu phân loại biển báo](docs/tasks/M1_SIGN_RECOGNITION.md)

**M3-I · Recognition Studio với profile M2-F.** [Handoff M3-I](docs/handoffs/M3_I_HANDOFF.md) · [Đặc tả](docs/tasks/M3_I_FINAL_MODEL_INTEGRATION.md) · [Handoff M2-F](docs/handoffs/M2_F_HANDOFF.md) · [Ma trận môn học](docs/M3_COURSE_REQUIREMENT_MATRIX.md).

[Execution profile — Windows application / Linux training](docs/EXECUTION_PROFILE.md).

- [Project 1 · Python REST API](docs/API.md)
- [Project 2 · Recognition Studio](project2_ui/frontend/README.md)
- [Project 3 · Notebook cuối](project3_ml/notebooks/final_product_recognition.ipynb)
