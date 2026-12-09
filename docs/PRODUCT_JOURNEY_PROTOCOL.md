# Giao thức kiểm tích hợp hành trình J01

Trước khi chạy inference J01 để nghiệm thu, khóa tuyến PG XX, seed 31, tuyến thẳng qua hai giao lộ, camera xử lý 640×360 và spectator 480×270. Chế độ quan sát dùng cùng vật lý và hình học. Mỗi bước vật lý ứng dụng là 0,1 s mô phỏng; ở chế độ đồng bộ, mỗi ảnh hợp lệ cấp quyền tối đa ba bước. Camera spectator không cấp quyền điều khiển.

| Lượt | Chế độ | Dịch lịch kích hoạt màu/người | Điểm kết thúc |
|---|---|---:|---|
| A0 | Quan sát | 0 tick | Kết thúc tự nhiên hoặc 130 s wall |
| B0 | Đồng bộ | 0 tick | Kết thúc tự nhiên, hoặc 16 s sim sau khi bắt đầu giữ ở giao lộ đèn, hoặc 145 s wall |
| B1 | Đồng bộ | 27 tick | Như B0 |
| B2 | Đồng bộ | 59 tick | Như B0 |

Nếu xe đứng trước STOP quá 6 s sim mà chưa giải phóng, ghi đúng nguyên nhân và dừng lượt đó. Không bỏ lượt va chạm hoặc thiếu nhận dạng. Pose ego và các vạch tĩnh được ghi riêng. Vị trí actor, màu tín hiệu thực và lịch thuộc mô phỏng, không truyền vào perception/supervisor. Trạng thái đèn và biển phải đến từ API đầy đủ trên chính ảnh đã chụp, không thay đổi trọng số, ngưỡng hoặc precision. Phép đối chiếu A0/B0 chỉ diễn giải theo điểm hành vi với cùng tuyến và lịch, không giả định các pose theo wall-time trùng nhau.

STOP đạt theo lượt khi hội đủ accepted label phù hợp vùng chiếu, action phanh, tốc độ dưới 0,15 m/s trước vạch và có lệnh tiếp tục sau bốn quyết định dừng liên tiếp. Với đèn, quan sát màu hợp lệ và giữ khi đỏ/vàng là kết quả riêng với giữ an toàn vì chưa có nhãn. Tiếp tục theo xanh phải có label known phù hợp vùng chiếu. Người đi bộ và xe trước chỉ hiển thị detection. Chưa có khoảng cách và quan hệ cùng làn được cân chỉnh để dùng cho điều khiển.

Ghi đúng ảnh và hash, nguyên nhân, action áp dụng, stop-line offset, tốc độ, collision/completion, thời gian mô phỏng và wall. Nếu một hành vi không được kích hoạt trong các lượt đã khóa, ghi giới hạn và dừng chiến dịch tại đó. Các thử lỗi chạy riêng để xác định pause khi mất API. Phép thử dùng frozen M2-F, chỉ đánh giá tích hợp trong mô phỏng.
