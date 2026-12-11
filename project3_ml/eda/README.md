# Đọc trước · TrafficPerception EDA

Mở [báo cáo EDA](../../docs/EDA_REPORT.md) để xem kết quả và [dàn ý tích hợp](../../docs/EDA_REPORT_INTEGRATION.md) để lấy caption, bảng và các ý trình bày. [Inventory](../../results/eda/preflight/inventory.csv) ghi cohort, số file tìm thấy và số đọc được. [Discrepancy](../../results/eda/preflight/discrepancy.csv) ghi phần thiếu. [Evidence map](../../results/eda/evidence_map.csv) truy ngược từng bảng đến nguồn.

## Notebook và kết quả đã công bố

Mở `project3_ml/notebooks/dataset_eda.ipynb` và Run All bằng một kernel Python 3 có IPython. Notebook tìm thư mục gốc từ thư mục làm việc và đọc `results/eda`. Có thể chạy từ Git checkout hoặc từ ZIP khi giữ nguyên cấu trúc thư mục. Xem `results/eda/notebook/receipt.json` để xác minh lần thực thi đã bàn giao.

Biểu đồ dùng SVG hoặc PNG 330 DPI, có định dạng phù hợp bản in đen trắng. Các bảng dùng hàng tổng hợp. Bảng định danh mẫu đọc được, danh sách file cục bộ và tài liệu nguồn chứa annotation được giữ ở nơi lưu dữ liệu của nhóm.

## Chạy phép đo từ dữ liệu gốc

Từ Git checkout, dùng môi trường CPU tương thích với NumPy, Pillow, SciPy, PyYAML, Matplotlib, PyTorch và torchvision. Module huấn luyện hiện hành chỉ được import để lấy hàm hình học và quy tắc tile cố định. Phép chạy EDA chỉ tạo tensor CPU, không tải model hay gọi inference. Có thể dùng môi trường EDA riêng. Để chạy notebook tự động, cài thêm nbformat, nbclient và ipykernel.

```powershell
python -m project3_ml.eda --root . --migration '<migration directory>' --output runs/eda/reproduced --local-run runs/eda/repro-local
python -m project3_ml.eda.histograms --root . --migration '<migration directory>' --output runs/eda/reproduced
python -m project3_ml.eda --plots-only --output runs/eda/reproduced
python -m project3_ml.eda.notebook --execute
python -m project3_ml.eda.verify
```

`--root` lặp lại được, ưu tiên từ trái sang phải, trỏ tới gốc có cây `datasets/` giống repository. `--migration` trỏ tới thư mục có Core/Dataset handoff ZIP, `DATASET_ACCESS_IDS.json` và `SHA256SUMS.txt`. CLI chỉ đọc dữ liệu ở đó. `--output` chứa kết quả công bố và `--local-run` chứa manifest mẫu. Mặc định 2.000 pixel samples mỗi tập train, 500 mỗi split khác và tối đa 700 ảnh cho phép đo assignment trên cohort được chọn. Mọi ngân sách đều có thể thay đổi qua tham số CLI để chạy kiểm tra quy mô nhỏ. Vẽ lại chỉ đọc các CSV tổng hợp, không decode lại ảnh.

Nên chạy tiếp trên máy đã tạo các manifest cuối của COCO và Bosch. Cung cấp thư mục `datasets/processed/m2f`, `datasets/processed/m2h` và các đường dẫn ảnh theo manifest. Do receipt Bosch công bố số ảnh/hộp mà không có hash danh sách thành viên, cần bản manifest từ artifact gốc kèm bằng chứng provenance riêng trước khi ghi là tập cuối. Với COCO, CLI kiểm từng SHA-256 lịch sử của các manifest lõi.

```text
TRAINING=NOT_RUN
INFERENCE=NOT_RUN
STOP_FOR_EDA_REVIEW
```
