# Bắt đầu từ đây · TrafficPerception

## 1. Lấy code và khôi phục model

Trên Windows, cài Git, Python 3.10 x64, uv và Node 22. Dùng PowerShell. Lần cài đầu cần Internet. Chọn một thư mục mới.

```powershell
git clone --branch main https://github.com/Irthn1311/PatternRecognition_TrafficPerception.git
cd PatternRecognition_TrafficPerception
uv venv --python 3.10 .venv-ml
$ml = '.\.venv-ml\Scripts\python.exe'
```

Chọn đúng **một** dòng Torch theo máy.

```powershell
# CUDA 12.8 với driver NVIDIA tương thích
uv pip install --python $ml --index https://download.pytorch.org/whl/cu128 'torch==2.9.1+cu128' 'torchvision==0.24.1+cu128'
# CPU
uv pip install --python $ml --index https://download.pytorch.org/whl/cpu 'torch==2.9.1+cpu' 'torchvision==0.24.1+cpu'
```

Lấy hai bundle gốc đã có trong nhóm theo bảng dưới và đặt cùng một thư mục ngoài repo. Helper xác minh CRC, SHA cả bundle, manifest và năm checkpoint rồi mới khôi phục, giữ file trùng bytes và báo lỗi khi đích có nội dung khác.

| File | Bytes | SHA-256 |
|---|---:|---|
| TrafficPerception_M2F_Model_Bundle.zip | 63.108.342 | `52b8a9de3a124d38210a956a23994e0eba8d195d3f9e2aaea4c95c760cdbb374` |
| TrafficPerception_M2F_Training_Receipts_Bundle.zip | 156.344 | `ee362ad5eaaa9943e17182ee695377e85c0d8ed243047fa84ef7427713cded38` |

```powershell
uv pip install --python $ml -r project1_api/requirements-team-win.txt
uv pip check --python $ml
& $ml -m project1_api.restore_m2f '<thư mục chứa hai bundle>' --receipt runs/product_demo/bundle-restore.json
& $ml -m project3_ml.team_handoff verify
Push-Location project2_ui/frontend
npm ci
npm run build
Pop-Location
```

## 2. Chạy Recognition Studio

**NVIDIA CUDA với mô phỏng trực tiếp.** Cài renderer vào môi trường riêng.

```powershell
uv venv --python 3.10 .venv-world
$world = '.\.venv-world\Scripts\python.exe'
uv pip install --python $world -r project2_ui/simulator/requirements-m0.txt
& $world -m project2_ui.simulator.team_assets
.\project2_ui\start_m4.ps1
```

Mở [Studio](http://127.0.0.1:4195) và [Swagger](http://127.0.0.1:8043/docs). Studio → **Hành trình giao thông** mở J01. Chọn **Quan sát theo tuyến** hoặc **Điều khiển đồng bộ từ M2-F** trước khi bắt đầu. Camera trái hiển thị đúng JPEG đã phân tích; camera phải đổi theo góc quan sát. Sơ đồ từ trên lấy hình học simulator. Bấm **Dừng** trước khi đổi cảnh. Ctrl+C tại launcher đóng tiến trình do launcher mở. Các cổng 8043/8091/4195 có thể đổi bằng `-ApiPort`, `-BridgePort`, `-PreviewPort`.

**CPU hoặc chỉ trình diễn ảnh và video.** Terminal 1 tại gốc repo:

```powershell
.\project1_api\start_m3.ps1 -Profile m2f -Device cpu -Port 8043
```

Terminal 2 tại gốc repo:

```powershell
$env:TRAFFIC_API_ORIGIN = 'http://127.0.0.1:8043'
npm --prefix project2_ui/frontend run preview -- --host 127.0.0.1 --port 4195
```

**Demo 3–5 phút:** mở Swagger và xác nhận `/models`; trong Studio, phân loại crop STOP và một crop đèn, sau đó mở ảnh hỗn hợp, chọn một box để xem ROI và bật điểm D/C. Ở Video Lab, phân tích ba giây và lùi một snapshot trong replay; xuất JSONL. Mở Research để đối chiếu thí nghiệm. Trên CUDA có thể chuyển sang J01, đổi góc, tạm dừng rồi xem gói JPEG/JSON đã nhận dạng. Trên CPU mở **Mô phỏng → Bản ghi RGB → Tuyến hai giao lộ**.

## 3. Notebook cuối

GTSDB TRAIN 00000 lấy từ nguồn chính thức bằng HTTP Range và đối chiếu SHA. Nếu mạng chặn Range, dùng `fetch-train --archive '<đường dẫn đến FullIJCNN2013.zip>'` với ZIP chính thức. Mặc định chạy CPU với năm checkpoint và hai training receipt từ các bundle ở bước 1.

```powershell
& $ml -m project3_ml.team_handoff fetch-train
& $ml -m tools.execute_team_notebook --product
& $ml -m ipykernel install --user --name trafficperception --display-name "TrafficPerception"
```

Mở [notebook](../project3_ml/notebooks/final_product_recognition.ipynb), chọn kernel TrafficPerception và working directory gốc repo. Bản thực thi mới xuất ở `runs/product_demo/notebook`. Huấn luyện mặc định **NOT_RUN**. Opt-in chỉ dùng cho tái lập lịch sử với dataset và manifest đã khóa.

## 4. Xử lý lỗi nhanh

- `/models` hiện missing/invalid: chạy `verify` để biết file chính xác; dùng bundle có SHA trong bảng.
- Chọn CUDA nhưng registry chưa sẵn sàng: kiểm tra `nvidia-smi`, đúng Torch CUDA và đợi backend báo ready. CPU được chọn bằng tham số rõ ràng.
- Live không kết nối: kiểm API, bridge, cổng proxy, MetaDrive assets và thư mục làm việc. Replay bản ghi có thể dùng khi bridge ngoại tuyến. Kết quả trước khi API restart được giữ trong workspace với provenance cũ.
- Cần reset tên receipt local: chọn tên mới sau `--receipt`. File lịch sử ở `results/m3i/` dùng để đối chiếu.

[Handoff kỹ thuật](handoffs/FINAL_PRODUCT_HANDOFF.md) · [API](API.md) · [Nguồn báo cáo](TEAM_REPORT_SOURCE.md) · [Giới hạn](OPEN_ISSUES_AND_NEXT_STEPS.md).

Thử nghiệm không huấn luyện sau bàn giao có bằng chứng riêng. Cách chạy Studio và cấu hình M2-F CUDA FP32 mặc định dùng để trình diễn J01 ở trên. Các cảnh lead/người đi bộ dùng công cụ chẩn đoán riêng. [Kết quả và lệnh tái lập](POST_HANDOFF_NO_TRAIN_RESULTS.md).

Ở máy có CUDA, có thể thêm `-ExecutionPolicy fp32-lookup` khi chạy `start_m4.ps1` để dùng tiền xử lý FP32 đã đo. Kiểm `/models` để xác nhận policy đang phục vụ. Khi dùng `-ReuseApi`, chọn đúng policy của API đang chạy.
