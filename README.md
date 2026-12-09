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

**Trạng thái nhánh: M2_H_RESEARCH_ACCEPTED_SCOPED — QUALITY_PARTIAL — M2_F_READY_TO_START.** [TASK-03F / Final Model Optimization](docs/tasks/M2_F_FINAL_MODEL.md) · [Kiểm định M2-H](docs/reviews/M2_H_INDEPENDENT_REVIEW.md) · [M2-H handoff](docs/handoffs/M2_H_HANDOFF.md) · [TASK-03H lịch sử](docs/tasks/M2_H_TPNET.md).

[Execution profile — Linux desktop RTX 5060 Ti 16 GB](docs/EXECUTION_PROFILE.md).

Mốc hiện hành F0–F5: tối ưu pipeline trên desktop, mở rộng dữ liệu, huấn luyện final TPNet-M General/Light và LightCNN từ checkpoint tự train, kiểm chứng độc lập, tích hợp API và notebook. Giữ nguyên hai mô hình biển báo. Không đa seed/ablation mới. Sau M2-F chuyển sang M3; M4–M5 mô phỏng mở rộng. Main và mọi nhánh cũ giữ nguyên.
