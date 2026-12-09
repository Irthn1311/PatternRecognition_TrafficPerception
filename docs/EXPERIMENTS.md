# Thực nghiệm và lựa chọn model

## 1. Phân loại ROI biển báo

GTSRB 43 lớp, validation với seed 42, 43, 44. Macro F1 trung bình theo lớp rồi theo seed. SD tính theo điểm phần trăm.

| Biến thể | Ý tưởng | Validation macro F1 (%) |
|---|---|---:|
| E1 | CNN cơ sở | 87,6623 ± 0,2798 |
| E2 | Cùng CNN, thêm augmentation | 90,4672 ± 1,0478 |
| E3 | CNN residual | 98,0365 ± 0,2552 |

Chọn E3 seed 44 bằng validation. Official test ROI accuracy 98,3848%, macro F1 97,2044%. Các số này đo phân loại crop và không đại diện cho phát hiện biển báo trong ảnh toàn cảnh. E0 HOG/SVM là đối chứng bổ sung. [M1 summary](../results/m1/summary.json) · [M1 handoff](handoffs/M1_HANDOFF.md).

## 2. Gán mục tiêu và FPN

H3 giữ cùng 4.000 COCO train và 1.000 dev, TPNet-S 640×384, 40 epoch, batch 32, LR 0,0015. Screening chỉ dùng seed 42.

| Biến thể | Thay đổi | Dev macro AP50 (%) |
|---|---|---:|
| T0 | Chỉ P2 | 8,927 |
| T1 | FPN P2–P5 | 22,785 |
| T2 | Chọn tầng theo cạnh ngắn của box | 23,572 |
| T3 | Overlap giữa tầng và positive assignment | 26,706 |

T0 và T3 kiểm ba seed riêng, lần lượt 9,450 ± 0,454 và 27,361 ± 0,576 điểm phần trăm. H4 chọn TPNet-M 960×576 trên COCO 12k. F2 dùng Quality Head học IoU và xếp hạng bằng `p × q`, F3 áp dụng detector đèn chuyên biệt và thích nghi LightCNN với ROI detector cùng hard negatives. [H3](../results/m2h/h3_ablation.json) · [H4](../results/m2h/h4_results.json) · [F2](../results/m2f/f2_general_results.json) · [F3](../results/m2f/f3_light_results.json).

## 3. So sánh M2-H → M2-F theo cặp

600 ảnh COCO confirmation từ train2017, ID rời 29.400 train và 1.000 dev. Tập H 12k nằm trong train F. Các phần trăm dưới đây tính macro theo lớp. True macro F1 lấy trung bình F1 từng lớp, dùng mẫu và ngưỡng trong cohort đã khóa. Trung bình điều hòa của macro precision và macro recall là phép tính khác.

| Metric | M2-H (%) | M2-F (%) |
|---|---:|---:|
| AP50 | 51,42 | 53,76 |
| Precision | 49,17 | 64,83 |
| Recall | 55,38 | 50,01 |
| F1 | 51,57 | 55,72 |

Bosch **732 ảnh development diagnostic**, E2E recall 60,31 → 64,51%; precision 62,58 → 56,04%. Independent Bosch test trả HTTP 403. Hai checkpoint biển báo giữ nguyên. Chọn profile F vì AP50, precision và true macro F1 ở cohort COCO; đánh đổi recall và false positive ở miền khác vẫn cần báo cáo.

[Đối chiếu H/F](../results/m2f/confirmation.json) · [Audit cohort](../results/m2f/f1_dataset_audit.json) · [Learning curves tổng quát](../results/m2f/f2_general_curves.csv) · [Learning curves đèn](../results/m2f/f3_light_curves.csv).

## 4. Thử tích hợp sản phẩm

M4 dùng 90 ảnh, chín episode, IoU ≥ 0,5 ghép một-một. Macro F1 sáu lớp 55,88%, STOP đúng qua pipeline 57/60, xanh 12/12, vàng 0/9, đỏ 0/9, bicycle 0/30. J01 kiểm hành vi tích hợp trên cảnh cố định, ghi riêng kết quả nhận dạng, action, dừng do unknown, và va chạm; vẫn là đánh giá ứng dụng. Thư viện demo và mẫu notebook không tham gia chọn checkpoint. Benchmark [RTX 5060 Ti Linux](../results/m2f/runtime.json), [RTX 3050 Ti Windows M3-I](../results/m3i/runtime.json) và [laptop live](../results/m4/live_transport.json) dùng workload khác nhau.

[M4 evaluation](../results/m4/evaluation.json) · [Giao thức J01](PRODUCT_JOURNEY_PROTOCOL.md) · [Nghiệm thu cuối](../results/product_demo/summary.json) · [Giới hạn và việc tiếp nối](OPEN_ISSUES_AND_NEXT_STEPS.md).

Va chạm gần đích J01 được tái hiện với tiếp xúc Bullet ghi danh actor. Sau khi chỉnh quỹ đạo actor, 1/1 lượt quan sát và 2/2 lượt đồng bộ qua mốc 165 m mà không va chạm. Lượt lệch pha hoàn thành trong 148,7 s wall với giới hạn 180 s của lần kiểm này. [Phân tích va chạm](J01_LEAD_CLEARANCE.md) · [Kết quả kiểm chứng](../results/j01_lead_clearance/summary.json).
