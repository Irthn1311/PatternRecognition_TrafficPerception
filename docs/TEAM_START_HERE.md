# Bắt đầu từ đây · TrafficPerception

Mã ứng dụng đã thử tại commit **@TESTED_COMMIT@** trên nhánh feat/m4-final-handoff. Phạm vi gồm REST API, Recognition Studio, notebook và demo MetaDrive Level A. Báo cáo và slides do thành viên nhận bàn giao thực hiện.

## 1. Giải nén và cài đặt

Giải nén ZIP vào thư mục mới và mở PowerShell tại **project** trong gói. Năm checkpoint đã đặt sẵn đúng chỗ. Đối chiếu SHA của ZIP với biên bản bàn giao. Cài Python 3.10 x64, uv và Node 22. Lần cài đầu cần Internet.

    py -3.10 --version
    uv venv --python 3.10 .venv-ml
    $ml = '.\.venv-ml\Scripts\python.exe'

Chọn **một** bản Torch. Nếu GPU NVIDIA hỗ trợ CUDA 12.8:

    uv pip install --python $ml --index https://download.pytorch.org/whl/cu128 'torch==2.9.1+cu128' 'torchvision==0.24.1+cu128'

Nếu chỉ chạy CPU:

    uv pip install --python $ml --index https://download.pytorch.org/whl/cpu 'torch==2.9.1+cpu' 'torchvision==0.24.1+cpu'

Cho cả hai chế độ:

    uv pip install --python $ml -r project1_api/requirements-team-win.txt
    uv pip check --python $ml
    & $ml -m project3_ml.team_handoff verify
    Push-Location project2_ui/frontend
    npm ci
    npm run build
    Pop-Location

## 2. Chạy demo

**Live NVIDIA CUDA.** Cài world env riêng:

    uv venv --python 3.10 .venv-world
    $world = '.\.venv-world\Scripts\python.exe'
    uv pip install --python $world -r project2_ui/simulator/requirements-m0.txt
    & $world -m project2_ui.simulator.team_assets
    uv pip check --python $world
    .\project2_ui\start_m4.ps1

Mở http://127.0.0.1:4195/#simulation. Chọn **MetaDrive trực tiếp → Giao thông hỗn hợp → Bắt đầu**. Bấm vào một box hoặc dòng Inspector để xem ROI và điểm. Tạm dừng để chọn snapshot trong lịch sử và xuất JSON/JSONL/PNG. Bấm **Dừng** trước khi đổi cảnh. Ctrl+C ở terminal launcher để đóng các tiến trình của launcher. Ba cổng mặc định là API 8043, bridge 8091, Studio 4195. Có thể dùng ba cổng khác nhau qua -ApiPort, -BridgePort, -PreviewPort.

**CPU và bản ghi.** Terminal 1 tại project:

    .\project1_api\start_m3.ps1 -Profile m2f -Device cpu -Port 8043

Terminal 2 tại project:

    $env:TRAFFIC_API_ORIGIN = 'http://127.0.0.1:8043'
    npm --prefix project2_ui/frontend run preview -- --port 4195

Mở Studio 4195, chọn **Mô phỏng → Bản ghi RGB → Camera MetaDrive**. Classification Lab có hai ROI mô phỏng, Image Lab có ảnh RGB. Swagger ở http://127.0.0.1:8043/docs. CPU dùng cho ảnh/video, bản ghi và notebook. Live cần M2-F CUDA FP32. Sau khi cài môi trường và tài sản, inference dùng loopback. FFmpeg chỉ cần để tạo lại hoặc kiểm media.

## 3. Notebook

Mẫu GTSDB TRAIN 00000 được lấy từ nguồn chính thức theo HTTP Range và kiểm SHA-256. Nếu máy chặn Range, lấy ZIP từ nhà phát hành và thêm --archive 'đường-dẫn\FullIJCNN2013.zip'. Không cần COCO 29.400 ảnh, GTSRB hoặc Bosch chỉ để chạy notebook mặc định.

    & $ml -m project3_ml.team_handoff fetch-train
    & $ml -m tools.execute_team_notebook

Mở **project3_ml/notebooks/team_handoff_recognition.ipynb** với working directory project. Bản đã thực thi và hình minh họa nằm trong evidence/recipient/notebook nếu lượt nghiệm thu chạy xong. Training NOT_RUN. Chế độ opt-in cần dataset và môi trường huấn luyện theo tài liệu lịch sử.

## 4. Kiểm tra trước buổi trình diễn

- /models có profile m2f và đúng thiết bị bạn chọn. Thiếu model thì kiểm checkpoints với lệnh verify phía trên.
- Camera mới và ảnh AI đã xử lý là hai thời điểm riêng. Model có thể bỏ sót đèn đỏ/vàng và xe đạp. Kết quả quá 350 ms dùng để xem từng ảnh. Demo Level A giữ bộ điều khiển độc lập với perception.
- Máy nghiệm thu dùng Windows x64, Python 3.10.21, Node 22.20.0, Edge và RTX 3050 Ti 4 GiB. Khi cần chạy kiểm ZIP bằng Python, từ project dùng python -m tools.team_archive verify và đường dẫn ZIP.

[Nguồn báo cáo và slides](TEAM_REPORT_SOURCE.md) · [Handoff kỹ thuật](handoffs/M4_FINAL_TEAM_HANDOFF.md)
