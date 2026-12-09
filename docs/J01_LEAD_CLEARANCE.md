# Va chạm cuối tuyến J01

## Tái hiện

Trên bố trí ở `cf5a690`, xe đỏ `journey-lead` xuất phát ở `(156, 3,5)` m. Từ tick 190, môi trường đặt vận tốc 3,5 m/s theo hướng +x cho đến khi tâm xe qua `finish + 4`. Xe dừng ở tâm `x ≈ 174,12` m, cùng làn với ego (`y = 3,5` m). Hai xe đều dài 4,515 m. Khi ego chưa đưa tâm tới vạch đích `x = 170` m, đầu xe đã chạm đuôi xe phía trước.

Ở chế độ quan sát, Bullet ghi tiếp xúc trực tiếp với rigid body của `journey-lead` tại tick 428 (42,8 s mô phỏng). Ego có tâm `(169,665; 3,500)` m, đã đi 164,665/165 m. Điểm tiếp xúc theo trục x khoảng 171,96 m. Cờ `crash_vehicle` bật. [Vết Bullet và tọa độ](../results/j01_lead_clearance/before-observe/receipt.json) · [Ảnh tại tick va chạm](../results/j01_lead_clearance/before-observe/terminal-chase.jpg).

Ở chế độ đồng bộ với lịch gốc, Bullet cũng ghi nhận `journey-lead` tại tick 501 (50,1 s mô phỏng), khi ego đã đi 164,643 m. Lượt có 167 phản hồi hợp lệ từ M2-F, gồm hành vi dừng rồi đi qua STOP và tiếp tục theo đèn xanh. [Đối chứng đồng bộ](../results/j01_lead_clearance/before-sync/receipt.json).

Nguyên nhân trực tiếp là điểm dừng của actor cùng làn. Chế độ quan sát giữ làn và tốc độ theo hình học; chế độ đồng bộ chỉ bổ sung dừng và đi theo biển STOP và đèn tín hiệu. Phát hiện ô tô của M2-F chưa cung cấp khoảng cách và liên kết cùng làn đã hiệu chuẩn cho ga/phanh, vì vậy nhận dạng ô tô cũng chưa kích hoạt một hành động tránh xe. [Bộ điều khiển](../project2_ui/simulator/journey_control.py).

## Thay đổi trong môi trường

Giữ xe đỏ ở vị trí ban đầu và giữ thời điểm khởi hành. Xe chuyển dần sang làn cùng chiều kế bên theo quỹ đạo kịch bản bằng vận tốc vật lý, rồi dừng ở tâm mục tiêu `(171,5; 0)` m. Ego vẫn đi làn `y = 3,5` m và phải tới `x = 170` m. Cấu hình collider, thứ tự xử lý va chạm/về đích, bộ điều khiển và checkpoint M2-F giữ nguyên. Quỹ đạo của xe đỏ là một phần bố trí cảnh, không đọc đầu ra nhận dạng hay vị trí ego. [Mã môi trường](../project2_ui/simulator/journey_world.py).

Trong lượt quan sát sau sửa, xe đỏ đã tới gần tâm làn kế bên ở tick 240, tại `(169,957; 0,001)` m, khi ego mới ở `x = 94,505` m. Ảnh cuối tuyến ghi cả hai xe ở hai làn riêng. [Quỹ đạo](../results/j01_lead_clearance/after-observe/receipt.json) · [Ảnh sau sửa](../results/j01_lead_clearance/after-observe/terminal-chase.jpg).

## Kiểm chứng riêng

Chạy lại J01 seed 31, dùng production `Owner`, MetaDrive và REST API M2-F FP32 CUDA qua TCP. Phần đo chỉ đọc trạng thái xe và contact Bullet. Lượt quan sát dùng giới hạn 130 giây wall. Lượt đồng bộ dùng 180 giây wall để quan sát đến kết cục; giới hạn 145 giây của lượt B2 lịch sử giữ nguyên trong hồ sơ gốc. Mốc đích, camera, bước vật lý và ngưỡng nhận dạng giữ nguyên.

Phiên bản đầu của công cụ ghi `source_commit` khi kết thúc. Ở lượt `before-sync`, HEAD đã tiến lên bản sửa trong khi tiến trình Python vẫn chạy module bố trí cũ đã import từ trước. Receipt gốc giữ nguyên giá trị đó. Chỉ mục kết quả ghi riêng phiên bản bố trí thực tế. Công cụ hiện chụp HEAD và SHA-256 file môi trường ngay khi bắt đầu lượt.

| Lượt sau sửa | Kết cục | Quãng đường (m) | Thời gian mô phỏng / wall (s) | Phản hồi M2-F được chấp nhận |
|---|---|---:|---:|---:|
| Quan sát, lịch gốc | Về đích | 165,107 | 42,9 / 74,8 | 121 |
| Đồng bộ, lịch gốc | Về đích | 165,043 | 50,2 / 132,7 | 168 |
| Đồng bộ, lệch 59 tick | Về đích | 165,248 | 58,2 / 148,7 | 194 |

Cả ba lượt đều vượt vạch đích bằng vật lý mô phỏng với các cờ va chạm tắt và không có tiếp xúc Bullet ở thời điểm kết thúc. Khoảng hở ngang giữa hai thân xe tại đích xấp xỉ 1,65 m. Lượt lệch pha ghi nhận 6 quyết định giữ theo vàng, 18 theo đỏ rồi tiếp tục theo xanh. Thời gian 148,7 s của lượt này vượt giới hạn 145 s lịch sử. Hồi quy đạt 80 pytest và 18 Vitest, production build thành công.

Chạy tại gốc repo với môi trường MetaDrive đã cài và API CUDA trên cổng 8043:

```powershell
& .\.venv-world\Scripts\python.exe -m tools.audit_j01_contact observe runs/j01_lead/check-observe --timeout 130
& .\.venv-world\Scripts\python.exe -m tools.audit_j01_contact synchronous runs/j01_lead/check-sync --timeout 180
& .\.venv-world\Scripts\python.exe -m tools.audit_j01_contact synchronous runs/j01_lead/check-sync-delayed --variant 2 --timeout 180
```

[Kết quả kiểm chứng riêng](../results/j01_lead_clearance/summary.json) · [Bốn lượt thử lịch sử](../results/product_demo/journey/) · [Các giới hạn còn lại](OPEN_ISSUES_AND_NEXT_STEPS.md).
