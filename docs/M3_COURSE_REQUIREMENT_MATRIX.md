# M3 · Ma trận yêu cầu môn học

## Bản sản phẩm bàn giao

| Yêu cầu | Điểm vào hiện hành |
|---|---|
| Project 1 | [REST API, input và JSON thật](API.md) |
| Project 2 | [Demo Studio, thử ảnh, replay và J01](TEAM_START_HERE.md) · [Nghiệm thu](../results/product_demo/summary.json) |
| Project 3 | [Notebook cuối](../project3_ml/notebooks/final_product_recognition.ipynb) · [Ba chuỗi thực nghiệm](EXPERIMENTS.md) |
| Năm phần báo cáo | [Sơ đồ, dataset, bảng, code và ảnh nguồn](TEAM_REPORT_SOURCE.md) |
| Rủi ro và phạm vi | [Giới hạn nhận dạng và điều khiển](OPEN_ISSUES_AND_NEXT_STEPS.md) |

## Bàn giao M3-I · Model cuối

| Thành phần | Bằng chứng |
|---|---|
| Project 1 · API thực | [Swagger, lệnh curl](../project1_api/README.md) · [4 response M2-F từ Uvicorn TCP](../results/m3i/api_samples.json) · [Đối chiếu trực tiếp engine và API](../results/m3i/api_acceptance.json) |
| Project 2 · Sản phẩm nhận dạng | [Recognition Studio và quy trình replay](../project2_ui/frontend/README.md) · [Edge M3-I](../results/m3i/browser_acceptance.json) · [Simulation Lab live M4](M4_LIVE_STUDIO.md) · [Edge M4](../results/m4/browser_acceptance.json) |
| Project 3 · Notebook xây dựng, huấn luyện và chọn model | [Notebook cuối kỳ](../project3_ml/notebooks/final_course_recognition.ipynb) · [Receipt Windows](../results/m3i/notebook.json) · [Cấu hình, cohort và nguồn metrics F](handoffs/M2_F_HANDOFF.md) |
| Ít nhất ba thực nghiệm có so sánh | GTSRB E1–E3, TPNet T0–T3 và đánh giá ghép cặp M2-H/M2-F. [GTSRB](../results/m1/summary.json) · [TPNet H3](../results/m2h/h3_ablation.json) · [Kết quả F](../results/m2f/confirmation.json) |
| Model được chọn đưa vào sản phẩm | [Freeze F](../results/m2f/freeze.json) · [5 checkpoint và SHA-256](../results/m3i/registry_m2f.json) |

Sơ đồ triển khai dùng cho báo cáo.

```mermaid
flowchart LR
    A["Project 3 · TPNet Quality, SignCNN và LightCNN"] --> B["Freeze M2-F · 5 checkpoint tự huấn luyện"]
    B --> C["Project 1 · FastAPI và DetectionResult"]
    C <-->|"RGB hoặc ROI, JSON và registry"| D["Project 2 · Recognition Studio"]
```

**So sánh ghép cặp.** 600 ảnh COCO confirmation từ train2017 được khóa riêng với 29.400 ảnh train và 1.000 ảnh dev. Train M2-H 12k là tập con của train M2-F. Bosch dùng 732 ảnh development chạy chẩn đoán; test độc lập bị chặn HTTP 403. [Cohort](../results/m2f/f1_dataset_audit.json) · [Confirmation](../results/m2f/confirmation.json).

| Chỉ số | M2-H | M2-F |
|---|---:|---:|
| Macro AP50 COCO | 51,42% | 53,76% |
| Macro AP50:95 COCO | 29,14% | 31,61% |
| Macro precision COCO | 49,17% | 64,83% |
| Macro recall COCO | 55,38% | 50,01% |
| Macro F1 COCO, trung bình F1 từng lớp | 51,57% | 55,72% |
| Bosch development · recall đầu-cuối | 60,31% | 64,51% |
| Bosch development · precision đầu-cuối | 62,58% | 56,04% |

M2-F tăng AP và precision COCO khi đánh đổi recall. Learning curves được vẽ từ CSV gốc, với checkpoint general ở epoch 15, đèn ở epoch 3. Hai checkpoint biển báo giữ nguyên. Mốc M6 sẽ dùng ảnh giao diện thật từ local và báo cáo thời gian theo từng thiết bị. [General curves](../results/m2f/f2_general_curves.csv) · [Light curves](../results/m2f/f3_light_curves.csv) · [Benchmark laptop](../results/m3i/runtime.json) · [Benchmark desktop](../results/m2f/runtime.json).

## Bổ sung M3-R

| Thành phần | Bằng chứng bổ sung |
|---|---|
| Project 1 | [Cài đặt, mẫu đầu vào và contract](../project1_api/README.md) · [Response CUDA cho ảnh STOP](../results/m3r/api_sample.json) · [Parity và lỗi từng model](../results/m3r/api_acceptance.json) |
| Project 2 | [Hướng dẫn replay, export và phục hồi kết nối](../project2_ui/frontend/README.md) · [Visual audit](../results/m3r/visual_audit.md) |
| Project 3 | [Notebook và cách khởi chạy](../project3_ml/notebooks/README.md) · [Kết quả thực thi đã khóa](../results/m3/notebook.json) |

Trạng thái bài nộp cuối và kết quả M2-F vẫn chờ tích hợp riêng. [Handoff M3-R](handoffs/M3_R_HANDOFF.md).

## Yêu cầu và thực nghiệm M3

| Yêu cầu | Trạng thái | Bằng chứng |
|---|---|---|
| Project 1 · REST API nhận mẫu thật, gọi model nhóm huấn luyện và trả JSON | PASS | [Endpoint, Swagger và curl](../project1_api/README.md) · [Response CUDA thật](../results/m3/api_samples.json) · [Nghiệm thu TCP](../results/m3/api_acceptance.json) |
| Project 2 · Ứng dụng gọi Project 1, nhận dạng ảnh, ROI, video và RGB mô phỏng | PASS | [Cách chạy Recognition Studio](../project2_ui/frontend/README.md) · [Kiểm thử Edge và danh mục ảnh](../results/m3/browser_acceptance.json) |
| Project 3 · Dữ liệu, preprocess, kiến trúc, loss và full training entry point | PASS | [Notebook và hướng dẫn](../project3_ml/notebooks/README.md) · [Kết quả thực thi](../results/m3/notebook.json) |
| Ít nhất ba thực nghiệm thực hiện và tiêu chí chọn model | PASS | [M1 E1–E3](../results/m1/summary.json) · [H3 T0–T3](../results/m2h/h3_ablation.json) · [H4 scaling](../results/m2h/h4_results.json) |
| Checkpoint đã chọn được dùng trong ứng dụng | PASS | [Freeze M2-H](../results/m2h/freeze.json) · [Restore và SHA-256](../results/m3/model_restore.json) · [Registry trong API sample](../results/m3/api_samples.json) |
| Bằng chứng để viết báo cáo Word | PASS ở M3 | Thiết kế và số liệu bên dưới, [handoff](handoffs/M3_HANDOFF.md), ảnh chụp local có danh mục và hash |
| Model và báo cáo nộp chính thức | PENDING | M2-F chờ tích hợp và kiểm định riêng. M6 hoàn thiện báo cáo Word và quy cách nộp theo thông báo của giảng viên. |

## Nội dung cho báo cáo

**Bài toán.** Phát hiện người, phương tiện, biển báo và đèn giao thông từ ảnh RGB. Khi detector trả vùng biển hoặc đèn, classifier nhận dạng chi tiết nếu đạt điều kiện chấp nhận. Video lấy mẫu theo đồng hồ media, dùng tracking của backend và giữ nguyên snapshot tương ứng để kiểm tra box.

```mermaid
flowchart LR
    A["Project 3 · Tạo, huấn luyện và đánh giá"] --> B["Checkpoint M2-H đã khóa"]
    B --> C["Project 1 · FastAPI + TPNet + SignCNN + LightCNN"]
    C -->|"DetectionResult và model registry"| D["Project 2 · React Recognition Studio"]
    D -->|"Ảnh RGB hoặc snapshot video"| C
```

**Dữ liệu và thuật toán.** GTSRB dùng cho phân loại 43 lớp biển Đức, GTSDB cho định vị biển, COCO cho detector 6 lớp phương tiện/người, Bosch và CARLA Traffic Light cho bài toán đèn thật/mô phỏng. TPNet khởi tạo ngẫu nhiên, dùng residual backbone, FPN P2–P5, gán target có nhiều điểm dương và box loss; detector biển/đèn chuyên biệt cung cấp ROI cho classifier. Trích nguồn, split, số ảnh và điều kiện sử dụng từ audit trước khi đính kèm dữ liệu. [Dữ liệu và nguồn](../datasets/README.md) · [H1 audit](../results/m2h/h1_dataset_audit.json) · [Kiến trúc](ARCHITECTURE_AND_CONTRACTS.md).

**Thực nghiệm so sánh.** H3 dùng 4.000 ảnh train và 1.000 ảnh COCO development, TPNet-S, 640×384, seed 42 đối với lượt screening. H3 có kiểm tra 3 seed cho T0 và T3.

| Thử nghiệm | Thay đổi | Macro AP50 development |
|---|---|---:|
| T0 | Chỉ P2 | 8,927% |
| T1 | Đa tỉ lệ P2–P5 | 22,785% |
| T2 | Chọn level theo cạnh ngắn | 23,572% |
| T3 | Cho phép level chồng lấn và nhiều điểm dương | 26,706% |

T3 được chọn để phát triển H4. Detector tổng quát sản phẩm dùng TPNet-M COCO 12k 960 (T6); detector biển 1280 và detector đèn tiled đi cùng SignCNN E3 seed 44 và LightCNN H4. Notebook tái tạo biểu đồ từ receipt có hash. [H3](../results/m2h/h3_ablation.json) · [H4](../results/m2h/h4_results.json) · [Freeze](../results/m2h/freeze.json).

**Giới hạn.** H5 báo cáo AP50 biển 99,55% và recall E2E 94,59% trên 35 ảnh GTSDB mới. Macro AP50 COCO là 49,49% trên 500 ảnh cho 6 lớp. Recall E2E đèn trên Bosch development là 60,31%; test Bosch mới bị chặn. Dùng từng kết quả với đúng cohort và đơn vị. Đo laptop qua TCP cho thấy nên dùng demo lấy mẫu ngoại tuyến. Ứng dụng M3 chưa điều khiển xe; ghi RGB và inference từ bản ghi đã được kiểm chứng. [H5](../results/m2h/summary.json) · [Benchmark Windows](../results/m3/runtime.json).
