# Tích hợp EDA vào báo cáo và bài trình bày

Đặt mục **Phân tích khám phá dữ liệu** sau phần nguồn, ontology và cách chia tập, trước khi trình bày các thử nghiệm xây dựng mô hình. Số liệu trình bày kèm đơn vị, mẫu số và phạm vi cohort.

| Phần | Hình hoặc bảng | Caption đề xuất |
|---|---|---|
| Tổng quan | `preflight/inventory.csv` và `statistics/receipt_cohorts.csv` | Phạm vi annotation và pixel. Số liệu từ biên bản lịch sử được ghi theo tập đã sử dụng. |
| Mất cân bằng ROI | Hình 01 và 05 | Phân bố 43 lớp biển báo theo ID và năm lớp ROI đèn từ CARLA, mỗi cột đếm số ROI của split. |
| Mất cân bằng detection | Hình 02–04 | Số box biển báo, sáu lớp giao thông và trạng thái đèn. COCO 12.000 ảnh là tập con của 29.400 ảnh. Bosch dev là bộ kiểm tra phát triển. |
| Hình học và mật độ | Hình 06–08 | CDF cạnh ngắn trước/sau letterbox, tâm chuẩn hóa, số box mỗi ảnh và tỷ lệ ảnh có ít nhất một cặp chồng lấp. |
| Thiết kế TPNet | Hình 09 và `statistics/assignment_levels.csv` | Độ phủ theo quy tắc gán hình học trên cùng mẫu. Các số dương và va chạm ô lưới có đơn vị riêng. |
| Thị giác | Hình 10 và `statistics/pixels.csv` | Trung vị và IQR đặc trưng ROI đèn từ ảnh thật và mô phỏng, với mẫu số theo nguồn. |

## Gợi ý bốn slide

1. **Năm nguồn và đơn vị phân tích.** Dùng bảng rút gọn từ inventory. Ghi rõ bộ dữ liệu phân loại ROI và bộ dữ liệu detection. Đặt COCO/Bosch của tập cuối vào hàng audit lịch sử.
2. **Mất cân bằng và kích thước đối tượng.** Dùng một panel phân bố lớp và Hình 06. Giải thích cạnh ngắn sau resize bằng pixel, cùng các ngưỡng 4, 8 và 16 px.
3. **Từ hộp nhỏ đến thiết kế gán mẫu.** Dùng Hình 09, thêm cột GT không được gán và tách riêng bảng AP50 ablation lịch sử. Nêu giới hạn về tập ảnh và liên hệ có điều kiện với FPN, gán nhiều điểm và tile đèn.
4. **Mẫu ảnh và giới hạn kiểm chứng.** Dùng Hình 10 và một dòng cho từng dữ liệu còn thiếu. Nêu khác biệt về thành phần lớp giữa ROI thật và mô phỏng. Nếu cần ảnh minh họa trong bài nộp, dùng ID trong manifest local và kiểm tra quyền sử dụng từng ảnh.

Ưu tiên SVG khi công cụ trình bày hỗ trợ và PNG 330 DPI khi cần nhúng raster. Các hình đều dùng bảng màu xám, kiểu đường và họa tiết. Các ảnh thật chỉ được đọc tại máy có dữ liệu; báo cáo trao đổi dùng biểu đồ tổng hợp.
