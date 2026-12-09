# Nguồn nội dung cho báo cáo và slides

Python REST API xử lý RGB với TPNet-M Quality sáu lớp người/phương tiện, detector biển và detector đèn. ROI dùng SignCNN E3 seed 44 và LightCNN F3. Recognition Studio hiển thị prediction theo tọa độ ảnh gốc. Notebook giải thích target, loss, chất lượng và lựa chọn model. M4 tách renderer MetaDrive khỏi Torch, ghép JPEG với response theo packet/SHA. Level A điều khiển xe bằng làn đường và trạng thái ego.

| Nội dung | Nguồn chuẩn và cách đọc |
|---|---|
| Project 1 | project/project1_api/README.md, Swagger /docs, project/results/m3i/api_samples.json và evidence/recipient/api-cuda.json, api-cpu.json. Phân biệt detector score với classifier score. |
| Project 2 | project/docs/M4_LIVE_STUDIO.md, evidence/m4_visual. Hình mixed inspector cho thấy camera hiện tại, ảnh đã phân tích và ROI. Video xem lại dùng 2 FPS playback. |
| Project 3 | project/project3_ml/notebooks/team_handoff_recognition.ipynb và evidence/recipient/notebook. Learning curves lấy từ receipt. GTSDB TRAIN 0 dùng minh họa target/loss; inference MetaDrive development chạy CPU. |
| GTSRB | project/results/m1/summary.json và handoff M1. E1/E2/E3 trên validation; official test trình bày riêng. Chọn E3 seed 44. Phân loại ROI 43 lớp. |
| TPNet ablation | project/results/m2h/h3_ablation.json và h4_results.json. T0–T3 screening seed 42, mục các seed riêng. So sánh trên cùng split. |
| General H/F | project/results/m2f/f1_dataset_audit.json, f2_general_results.json, confirmation.json và f2_general_curves.csv. 29.400 COCO train, 1.000 dev, 600 confirmation rời rạc từ train2017. H 12k là tập con train F. Trên đúng 600 ảnh, macro AP50 51,42→53,76%, precision 49,17→64,83%, recall 55,38→50,01%. |
| Đèn M2-F | project/results/m2f/f3_light_results.json, confirmation.json và f3_light_curves.csv. Bosch 732 ảnh development là diagnostic, test độc lập HTTP 403. E2E recall 60,31→64,51%, precision 62,58→56,04%. Giữ hai model biển. |
| Hiệu năng | project/results/m2f/runtime.json là Linux desktop RTX 5060 Ti. project/results/m3i/runtime.json là Windows RTX 3050 Ti, sáu ảnh development. project/results/m4/live_transport.json là soak Windows live 640×360. Tách thiết bị, workload và warm-up. |
| Miền mô phỏng | project/results/m4/evaluation.json, project/docs/M4_EVALUATION_PROTOCOL.md và evidence/m4/evaluation. 90 ảnh, chín episode. IoU ≥0,5, ghép một-một; macro F1 55,88% là trung bình F1 sáu lớp. STOP 57/60, xanh 12/12, đỏ 0/9, vàng 0/9, bicycle 0/30. |
| Giới hạn M4 | 289 kết quả trong 129,813 s, P50/P95 563/672 ms, 274/289 stale theo 350 ms. Không có đánh giá điều khiển kín. |

COCO train2017 dùng cho TPNet-M general, 960×576, seed 42. TPNet Sign dùng GTSDB; SignCNN dùng GTSRB. TPNet Light dùng Bosch train. LightCNN F3 dùng Bosch ROI/hard negatives và kiểm retention CARLA. Mã, công thức và lệnh thí nghiệm trong notebook và handoff M2-H/M2-F. Full training cohort và checkpoint để retrain lưu bên ngoài bản trình diễn.

## Nguồn mẫu và quyền chia sẻ

- Mẫu gói là RGB development MetaDrive và ROI từ ảnh đó. Raw asset cài trực tiếp từ upstream. Pedestrian “Nathan Animated 003” của Renderpeople và bicycle “Old Bicycle” của Tidominer theo CC BY 4.0. [MetaDrive upstream](https://github.com/metadriverse/metadrive/blob/85e5dadc6c7436d324348f6e3d8f8e680c06b4db/LICENSE.txt) · [Attribution gốc](../results/m0/asset_catalog.json)
- GTSDB/GTSRB dùng qua nhà phát hành. Không kèm ảnh benchmark trong ZIP. GTSDB TRAIN FullIJCNN2013/00000.ppm lấy qua lệnh fetch-train và kiểm SHA. [Nhà phát hành](https://github.com/houbensebastian/GermanTrafficSignBenchmarks)
- Quyền COCO tùy từng ảnh. Bosch có giấy phép riêng phi thương mại. Giữ JSON/metrics, hash và danh tính mẫu lịch sử. Loại ảnh, crop, visual M3-I và notebook M3-I đã chạy có ảnh nhúng. Giữ learning curve từ bản cũ và notebook bàn giao thực thi bằng đầu vào được ghi rõ. [COCO terms](https://cocodataset.org/dataset/termsofuse.htm) · [Bosch BSTLD](https://zenodo.org/records/12706046)
- CARLA là nguồn crop lịch sử, tải từ nhà phát hành nếu tái lập. Model đóng băng gồm năm trọng số tự huấn luyện, không external pretrained. [CARLA Light](https://zenodo.org/records/20575485) · [Handoff M2-F](handoffs/M2_F_HANDOFF.md)
