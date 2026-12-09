# Kiểm tra giao diện M3-R

## M3 trước thay đổi

Đã đối chiếu và xem tám PNG từ M3, bổ sung bốn ảnh trực tiếp ở 1024×768. Bố cục ba cột, màu nền trung tính và vùng xem tối tạo được phân cấp rõ ràng; giữ điều hướng và tông màu. Hiển thị 1920 có đủ khoảng trống cho inspector và ảnh. Ở chiều rộng 1024, thanh điều hướng icon giải phóng chỗ cho canvas. Giữ tooltip và tên điều khiển cho người dùng bàn phím.

| Màn hình | Quan sát trực tiếp | Thay đổi có lý do |
|---|---|---|
| Tổng quan | Ảnh COCO và đường dẫn vào lab nổi bật. Dòng Runtime gọn. | Giữ cấu trúc; phân biệt trạng thái đang chạy và registry lần trước. |
| Phân loại | STOP rõ và đủ chỗ. Các score top-k có cùng cấp thị giác, còn ảnh crop đèn có độ tương phản thấp ngay trong dữ liệu đầu vào. | Làm nổi bật ứng viên đầu; giữ pixel và độ sáng ảnh; gọi tên score mô hình. |
| Ảnh | Box ở đúng vùng xe/biển. Một số nhãn ghép sát nhau; nhãn biển trên canvas chỉ có coarse class. Bộ lọc, legend và danh sách đẩy thông tin ROI xuống dưới fold ở 1366. | Dùng nhãn fine có trạng thái, rút gọn nhãn cạnh ảnh và đặt ROI đã chọn ngay sau metadata/danh sách ngắn. |
| Video và mô phỏng | Frame cuối đã khớp với ROI. Thanh thời gian nguồn cạnh frame kết quả nên người xem khó phân biệt hai chế độ. | Đặt kết quả vào timeline replay riêng. Chỉ vẽ box trên đúng JPEG đã nhận dạng. |
| Nghiên cứu | Cấu trúc biểu đồ và bảng phù hợp; provenance dài và công bố lịch sử dễ nhầm với phiên đang phục vụ. | Giữ số liệu và tách registry trực tiếp, lịch sử, trạng thái profile và scope benchmark. |
| Empty/lỗi ở 1024 | Thông báo file hỏng có vị trí ổn định, inspector vẫn hiện trạng thái chưa có kết quả. | Thêm trạng thái hợp đồng/offline và reconnect riêng để giữ nguyên workspace đang làm. |

Ảnh M3 gốc được lưu riêng. Các ảnh từ dữ liệu mẫu dùng cho review local.

## M3-R sau thay đổi

- Khung nhận dạng vẫn dùng bố cục và kích thước M3. Kiểm tra ảnh bus ở 1366×768 và 1920×1080 DPR 2; cơ chế zoom, orientation và detector box vẫn cùng tọa độ ảnh. Biển bị từ chối có trạng thái trực tiếp trên overlay, không có nhãn fine suy đoán.
- Video MetaDrive hiển thị biển STOP đã nhận dạng, hai score D/C và track trong inspector. Thanh replay riêng, nút JSONL và điều khiển lấy mẫu hiện cùng vùng làm việc ở 1366×768. Nhãn hiện tại có thể che một vùng nhỏ sát box; ưu tiên tag ngắn và giới hạn theo kích thước ảnh.
- Ở 1024×768, khi cố ý ngắt GET registry, ảnh bus, bộ lọc, object đang chọn và ROI còn nguyên. Thông báo và nút kết nối lại nằm trên toolbar. Ảnh lỗi hợp đồng và trạng thái partial dùng model thật cho các phần còn khả dụng. Hai lỗi mạng/hợp đồng được tiêm có kiểm soát riêng trong test.
- Classification nhấn mạnh điểm ứng viên hạng đầu. Sau lượt xem đầu tiên đã sửa hàng top-k để số điểm canh phải rõ ràng cạnh tên lớp. Nghiên cứu giữ dữ liệu lịch sử, hiển thị trạng thái profile độc lập và tách runtime desktop/laptop. Source và hash vẫn xem được từ tab nghiên cứu.
