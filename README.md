# TrafficPerception

**Đồ án cuối kỳ — Phân tích và Nhận dạng mẫu, Đại học Sài Gòn**

Xây dựng hệ thống nhận thức môi trường giao thông hỗ trợ xe tự hành bằng Deep Learning.

TrafficPerception là dự án độc lập, perception-first. Hệ thống nhận ảnh RGB từ ảnh tĩnh, video hoặc mô phỏng; phát hiện phương tiện, người đi bộ, biển báo và đèn giao thông; phân loại chi tiết bằng mô hình do nhóm huấn luyện; tổng hợp ngữ cảnh và hỗ trợ điều khiển trong mô phỏng.

## Phạm vi

- Project 3: nghiên cứu ML (Notebook + module Python, tối thiểu ba thử nghiệm so sánh cùng bài toán, xuất checkpoint).
- Project 1: Python REST API, nhận mẫu và trả JSON từ checkpoint thật.
- Project 2: giao diện tương tác sử dụng API; tích hợp môi trường giao thông mô phỏng.
- Mức A: nhận dạng độc lập và trình diễn cùng controller.
- Mức B (mục tiêu cuối kỳ): Supervisor sử dụng dự đoán và ngữ cảnh để điều chỉnh hành động, không sửa trọng số SAC.
- Mức C (ngoài phạm vi): học lại policy RL đa phương thức.

Mô phỏng nghiên cứu, không phải hệ thống điều khiển xe ngoài đời hoặc bảo đảm an toàn đã chứng minh.

## Trạng thái

**DESIGN_BOOTSTRAP** — chưa có model huấn luyện, dataset tải về, API chạy, môi trường render hay kết quả thực nghiệm được xác nhận.

Không cần chờ checkpoint SAC mới. Không chỉnh sửa repository AI nâng cao. Chỉ tiếp nhận các thành phần tương thích và được phép tái sử dụng.

## Quy trình

Data & ML, Traffic World và API/UI triển khai song song sau khi thống nhất contract tối thiểu. Ưu tiên bằng chứng chạy được, tránh mở rộng hạ tầng không phục vụ mục tiêu môn học. Test set không dùng để chọn model.

Tài liệu đặc tả triển khai sẽ được tổ chức trong `docs/`; mọi kết quả thực nghiệm cần có nguồn dữ liệu, cấu hình, seed, checkpoint và cách tái lập.
