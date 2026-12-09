# TrafficPerception

**Bản kỹ thuật cuối của nhóm** dùng nhánh `feat/m4-final-handoff` và ZIP riêng `TrafficPerception_FINAL_TEAM_HANDOFF.zip`. Bản này có REST API M2-F, Recognition Studio, notebook và MetaDrive Level A. M5 được hoãn. Thành viên nhận bàn giao sẽ soạn báo cáo và slides của môn học. [Hướng dẫn bắt đầu](docs/TEAM_START_HERE.md) · [Handoff cuối](docs/handoffs/M4_FINAL_TEAM_HANDOFF.md)

**Simulation Lab M4** chạy nhận dạng trực tiếp trên ảnh RGB MetaDrive qua API M2-F CUDA. Studio giữ camera hiện tại và kết quả trên hai khung riêng; bộ điều khiển Level A chỉ đọc hình học làn và trạng thái ego. [Chạy live trên Windows](docs/M4_LIVE_STUDIO.md) · [Handoff M4](docs/handoffs/M4_HANDOFF.md)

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

- [Project 1 · Python REST API](project1_api/README.md)
- [Project 2 · Recognition Studio](project2_ui/frontend/README.md)
- [Project 3 · Notebook và training](project3_ml/notebooks/README.md)
