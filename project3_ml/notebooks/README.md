# Project 3 · Recognition notebook

[Phân tích khám phá dữ liệu](dataset_eda.ipynb) dùng thống kê đã công bố của GTSRB, GTSDB, COCO, Bosch và CARLA. [Hướng dẫn EDA](../eda/README.md).

[Final Course Recognition](final_course_recognition.ipynb) là notebook nộp cho Project 3. Mặc định dùng CPU, kiểm sha năm checkpoint M2-F, dựng SignCNN, LightCNN và TPNet-M Quality, chạy forward và loss trên ảnh GTSDB TRAIN, rồi suy luận trên mẫu COCO development. Notebook đối chiếu E1–E3, T0–T3 và paired H/F, cùng learning curves của hai detector Quality.

Từ gốc repository, đăng ký kernel của môi trường đã kiểm định trước khi mở notebook.

```powershell
& .\.venv-ml\Scripts\python.exe -m ipykernel install --user --name trafficperception-m3 --display-name "TrafficPerception M3"
```

Chọn kernel **TrafficPerception M3** và working directory là gốc repository. Khôi phục hai bundle M2-F theo hướng dẫn Project 1. Phần forward/loss dùng một ảnh từ cache GTSDB TRAIN local, cùng crop Bosch development do `project1_api.m3_samples` chuẩn bị. `TRAFFIC_NOTEBOOK_DEVICE` chọn thiết bị inference; mặc định `cpu`. Nhánh tái lập general chỉ chạy khi bật `TRAFFIC_FINAL_COURSE_TRAIN=general-desktop` trên desktop đủ VRAM và có manifest đúng hash. [Receipt Windows cuối](../../results/m3i/notebook.json) · [Project 1](../../project1_api/README.md).

Notebook lịch sử [M1](m1_sign_recognition.ipynb), [M2-H](m2h_tpnet_research.ipynb), [M3](m3_course_recognition.ipynb), [M2-F desktop](m2f_final_model.ipynb) và receipt gốc vẫn dùng để truy vết.
