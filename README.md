# TrafficPerception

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

**Trạng thái nhánh: M3_READY_TO_START — M2-H model bundle trên laptop, M2-F huấn luyện song song trên desktop.** [TASK-04 / M3](docs/tasks/M3_RECOGNITION_APPLICATION.md) · [Thiết kế sản phẩm](docs/M3_PRODUCT_DESIGN.md) · [M2-H handoff](docs/handoffs/M2_H_HANDOFF.md).

[Execution profile — Linux desktop RTX 5060 Ti 16 GB](docs/EXECUTION_PROFILE.md).

M3 trên laptop: khôi phục bộ model M2-H, Project1 REST API thật, Project2 Recognition Application, Project3 notebook và bằng chứng báo cáo. M2-F chạy độc lập trên nhánh riêng, tích hợp sau nghiệm thu. M4/M5 mở rộng mô phỏng. Không merge main hoặc nhánh training.
