# TrafficPerception

**Đồ án cuối kỳ — Phân tích và Nhận dạng mẫu, Đại học Sài Gòn**

Xây dựng hệ thống nhận thức môi trường giao thông hỗ trợ xe tự hành bằng Deep Learning.

TrafficPerception là dự án độc lập, perception-first: nhận ảnh RGB từ ảnh tĩnh, video hoặc mô phỏng; phát hiện phương tiện, người đi bộ, biển báo, đèn giao thông; phân loại chi tiết bằng mô hình do nhóm huấn luyện; tổng hợp ngữ cảnh và hỗ trợ điều khiển trong mô phỏng.

## Mục tiêu bàn giao

| Thành phần | Nội dung |
|---|---|
| Project 3 | Notebook, Python training, tối thiểu 3 thử nghiệm so sánh, checkpoint |
| Project 1 | REST API Python nhận mẫu và trả JSON từ model thật |
| Project 2 | Giao diện tương tác sử dụng REST API, tích hợp mô phỏng |
| Mức A | Nhận dạng độc lập và demo song song controller |
| Mức B | Mục tiêu cuối kỳ: perception-aware Supervisor, không huấn luyện lại SAC |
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

**Trạng thái nhánh: M0_ACCEPTED_SCOPED — M1_READY_TO_START.** [M0 handoff](docs/handoffs/M0_HANDOFF.md) · [Kiểm định độc lập M0](docs/reviews/M0_INDEPENDENT_REVIEW.md) · [TASK-02 / M1](docs/tasks/M1_SIGN_RECOGNITION.md). Main và nhánh M0 giữ nguyên; M1 chưa huấn luyện.

[Execution profile — laptop first, desktop fallback](docs/EXECUTION_PROFILE.md).

Ba nhánh Traffic World, Data & ML, API/UI có thể triển khai song song. Giữ scope perception-first, không bê nguyên hạ tầng RL cũ.
