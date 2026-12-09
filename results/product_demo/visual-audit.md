# Kiểm giao diện từ góc nhìn người chấm

Edge trên Windows. [Ảnh trước](screenshots/before/) là bản 05R tại điểm bắt đầu. [Ảnh sau](screenshots/after/) chụp bản bàn giao trên CPU sau khi dữ liệu Research tải xong. Các thư mục ghi sáu workspace tại 1366×768, 1920×1080 và 1024×768, kèm JSON kích thước trang. Bộ ảnh [tương tác](screenshots/interaction/) dùng input và response CUDA thật, gồm camera và replay.

| Workspace | Vấn đề nhìn thấy trước nâng cấp | Thay đổi kiểm chứng trên giao diện |
|---|---|---|
| Tổng quan | Hành động đầu tiên chỉ dẫn sang Image Lab. Viewport đầu có nhiều diện tích ở hero nhưng ít bối cảnh về demo mô phỏng. | Hai đường vào rõ, ảnh RGB tuyến hai giao lộ, ba project liên kết. |
| Phân loại | Bộ mẫu ROI hẹp, thiếu trường hợp so sánh trạng thái. | Gallery 19 biển và 9 đèn, điểm từ API, filter tách theo nhóm. Edge lần đầu phát hiện từ khóa STOP tồn tại khi đổi sang tab đèn; remount gallery theo loại và chạy lại. |
| Ảnh toàn cảnh | Ảnh mẫu lẫn nguồn và phần tìm sample nằm sau khung trống. Ở 1024 px chưa thấy thumbnail phía trên fold. | Giữ khung quan sát lớn, thêm nút đưa focus đến thư viện. Inspector hiển thị loại và ROI. Nhãn gọn, điểm D/C tùy chọn và PNG cùng overlay. |
| Video | Một shortcut cho sample MetaDrive. | Bốn bản ghi có tên và thumbnail. Nguồn và replay vẫn tách; JSONL và snapshot theo frame đã xử lý. |
| Mô phỏng | Hai view cũ lệch diện tích, chưa có tuyến mở rộng hoặc đổi góc. | J01 dùng hai pane cân bằng, camera đã phân tích bên trái, spectator bên phải, có tiến trình và lý do. Giữ các cảnh cũ để đối chiếu. |
| Nghiên cứu | Nhiều bảng kết quả nhưng điểm vào notebook và giao thức chưa gần đầu trang. | Nối trực tiếp notebook/các phương pháp, giữ cohort/registry và curves phân biệt model lịch sử/đang phục vụ. |

Thanh điều hướng giữ nhãn ở 1366/1920, thu thành icon có tên truy cập tại 1024. Ảnh classification và image được xem cả trong trạng thái có kết quả. Từ gallery vào ảnh chọn, chuyển bằng bàn phím sang checkbox điểm và box ROI, rồi xuất PNG. Ảnh 1024 có thể cần cuộn dọc để xem cả thư viện mẫu và Inspector.
