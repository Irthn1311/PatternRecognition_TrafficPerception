# Project 3 · Recognition notebook

[M3 Course Recognition](m3_course_recognition.ipynb) là notebook vào chính. Mặc định dùng CPU với năm checkpoint M2-H để xây model, chạy kiểm tra loss trên mẫu train có thật, vẽ so sánh đã đo và suy luận trên một ảnh. Bật `TRAFFIC_NOTEBOOK_TRAIN=1` chỉ khi chủ động muốn chạy lại module training trong thư mục run mới. Notebook [M1](m1_sign_recognition.ipynb), [M2-H](m2h_tpnet_research.ipynb) và receipts tương ứng chứa chi tiết protocol lịch sử.

Từ gốc repository, đăng ký kernel của môi trường đã kiểm định trước khi mở notebook.

```powershell
& .\.venv-ml\Scripts\python.exe -m ipykernel install --user --name trafficperception-m3 --display-name "TrafficPerception M3"
```

Chọn kernel **TrafficPerception M3**, rồi chạy toàn bộ notebook. Nếu muốn dùng đúng frame báo cáo, tạo `runs/m3/demo/sim_first.jpg` từ bản ghi camera RGB qua `ffmpeg -i runs/m3/demo/simulator.mp4 -frames:v 1 runs/m3/demo/sim_first.jpg`. Khi frame này vắng mặt, notebook dùng hình STOP minh họa của dự án. [Kết quả thực thi](../../results/m3/notebook.json).
