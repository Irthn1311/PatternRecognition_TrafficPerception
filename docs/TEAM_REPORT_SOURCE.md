# Nguồn viết báo cáo và slides

| Phần bài nộp | Tư liệu nhóm dùng để viết |
|---|---|
| 1. Vấn đề và yêu cầu | Nhận dạng giao thông trên ROI, ảnh, video và sự khác biệt miền mô phỏng. [README](../README.md) · [Các giới hạn](OPEN_ISSUES_AND_NEXT_STEPS.md). |
| 2. Dữ liệu và preprocessing | Nguồn, version, split, class, giấy phép; hình gallery riêng với benchmark. [Dataset registry](../datasets/README.md) · [Audit COCO](../results/m2f/f1_dataset_audit.json). |
| 3. Thiết kế và triển khai | Kiến trúc dưới đây; API multipart, hai nơi dùng crop, Quality Head, tọa độ theo pixel gốc, clocks và tracking. [API](API.md) · [Contract](ARCHITECTURE_AND_CONTRACTS.md) · [Mã TPNet](../project3_ml/m2f/model_f.py) · [Loss](../project3_ml/m2f/fast_loss.py). |
| 4. Thực nghiệm | E1–E3 (ROI), H3 (design), H/F (cùng COCO confirmation); development Bosch, M4, tích hợp J01 tách riêng. [Bảng và giao thức](EXPERIMENTS.md) · [M4](../results/m4/evaluation.json) · [J01](PRODUCT_JOURNEY_PROTOCOL.md). |
| 5. Minh chứng sản phẩm và giới hạn | Ba project, ảnh Edge với ROI hoặc replay, response Uvicorn thật, notebook/learning curves. [Nguồn theo project](M3_COURSE_REQUIREMENT_MATRIX.md) · [Chỉ mục nghiệm thu](../results/product_demo/summary.json) · [Hướng tiếp nối](OPEN_ISSUES_AND_NEXT_STEPS.md). |

```mermaid
flowchart LR
    A["RGB: ảnh, frame video hoặc camera MetaDrive"] --> B["REST API: decode RGB, letterbox"]
    B --> C["TPNet-M Quality (6 lớp)"]
    B --> D["TPNet biển / TPNet Light Quality"]
    D --> E["ROI: SignCNN E3 / LightCNN F3"]
    C --> F["Box theo pixels ảnh gốc và JSON"]
    E --> F
    F --> G["Tracking theo episode và clock"]
    G --> H["Studio: box, ROI, replay, JSON"]
    G --> I["J01 đồng bộ: tick đã kiểm, ga/phanh"]
    J["Notebook: target, loss, chọn checkpoint"] --> B
```

Khi đưa số vào báo cáo, ghi đơn vị, cohort, kiểu trung bình và mốc validation/test. Thời gian GPU desktop và laptop cần bảng riêng. J01 cho thấy tác động của một dự đoán vào ga/phanh trong mô phỏng và ghi cả va chạm. [So sánh model](EXPERIMENTS.md) · [Nghiệm thu J01](handoffs/FINAL_PRODUCT_HANDOFF.md).

Đợt sau bàn giao có benchmark ghép cặp trên RTX 3050 Ti và các cảnh kiểm chứng lead/người đi bộ riêng. Dùng phần performance cho latency và parity trên gallery. Dùng phần control cho sai số có điều kiện, lượt mất detection, hành vi phanh, kết cục và giới hạn trong mô phỏng. [Phương pháp và bằng chứng](POST_HANDOFF_NO_TRAIN_RESULTS.md).
