# Project 1 · REST API nhận dạng

Chạy Uvicorn ở địa chỉ loopback. Mở Swagger tại `http://127.0.0.1:8043/docs`, hợp đồng máy đọc tại `/openapi.json`. Đọc `GET /models` để xác nhận profile, thiết bị, phiên API, trạng thái và SHA của từng checkpoint. `GET /health` kiểm tiến trình. `GET /demo/samples` trả media mẫu kèm nguồn và hash. `GET /demo/profile-receipt` ghi model phục vụ. `GET /demo/research` trả bằng chứng nghiên cứu có nguồn.

| Method và route | Multipart | Kết quả |
|---|---|---|
| POST `/predict/sign?top_k=5` | `file` là ROI biển báo | Nhãn top-k, điểm classifier, model E3 |
| POST `/predict/light` | `file` là ROI cụm đèn | `prediction` với nhãn/trạng thái, điểm classifier, model và SHA |
| POST `/analyze/image` | `file` là ảnh toàn cảnh | Khung ảnh, detection, model versions, thời gian xử lý |
| POST `/analyze/frame` | `file` là ảnh đúng timestamp, `metadata` là chuỗi JSON | Cùng kết quả ảnh, kèm đồng hồ nguồn, track ID và temporal fusion |

Ảnh JPEG, PNG hoặc WebP, tối đa 5 MiB và 4 triệu pixel. `bbox_xyxy_px` dùng tọa độ ảnh gốc, gốc trên trái. Detector score xếp hạng vùng phát hiện. Với hai detector Quality của M2-F điểm là `p × q`, `β=1`. Classifier score chấm nhãn của ROI nếu ROI được xử lý. `classifier_status` phân biệt nhãn đã chấp nhận, unknown/rejected và loại không áp dụng phân loại. Điểm của một dự đoán và độ chính xác đo trên cohort là hai đại lượng khác nhau.

`strict_session=true` yêu cầu cặp episode/frame mới bắt đầu ở frame 0 với `reset=true`, các frame tiếp theo tăng và cùng đồng hồ. Tua video hoặc API restart cần episode mới; track ID chỉ có nghĩa trong một episode. `media` dùng giây video hoặc sim, `host_monotonic` chỉ dùng clock cùng host. Ở host mode, kết quả quá 350 ms vẫn cho xem theo ảnh, không bổ sung temporal fusion. Dữ liệu dự đoán lưu cùng `X-Traffic-Instance`, SHA đầu vào, registry và timestamp. `409` là xung đột tracking, `413` là vượt giới hạn bytes, `422` là input/metadata không hợp lệ, `503` là model chưa sẵn sàng. Client đọc trạng thái API trước khi gửi lại và giữ kết quả cũ gắn đúng provenance.

## Mẫu gọi thực tế

Từ gốc repo khi API đang chạy:

```powershell
$url = 'http://127.0.0.1:8043'
curl.exe -fsS "$url/models"
curl.exe -fsS -F 'file=@demo_gallery/sign-14.jpg;type=image/jpeg' "$url/predict/sign?top_k=3"
curl.exe -fsS -F 'file=@demo_gallery/light-green-0.jpg;type=image/jpeg' "$url/predict/light"
curl.exe -fsS -F 'file=@demo_gallery/scene-s03-026.jpg;type=image/jpeg' "$url/analyze/image"
```

```python
import json
from pathlib import Path
from uuid import uuid4
import requests

metadata = {
    "episode_id": uuid4().hex, "frame_id": 0, "source": "video",
    "clock_domain": "media", "source_timestamp_s": 0.0,
    "strict_session": True, "reset": True,
}
with Path("demo_gallery/scene-s03-026.jpg").open("rb") as image:
    result = requests.post(
        "http://127.0.0.1:8043/analyze/frame",
        files={"file": ("frame.jpg", image, "image/jpeg")},
        data={"metadata": json.dumps(metadata)}, timeout=30,
    )
    result.raise_for_status()
    print(result.json())
```

[JSON CPU](../results/product_demo/api-cpu.json) · [JSON CUDA](../results/product_demo/api-cuda.json) · [Dữ liệu mẫu và nguồn](../demo_gallery/README.md) · [Cài đặt](TEAM_START_HERE.md).

Với M2-F, `/models.full_frame.execution` khai báo backend, phiên bản PyTorch, độ chính xác thực tế và policy của tiến trình. Bridge J01 giữ policy cố định trong episode và tiếp tục đối chiếu instance, freeze và trọng số. Các request ảnh/video thông thường trả `calibrated_range: null` vì upload không mang hiệu chuẩn camera. [Nghiệm thu không huấn luyện](POST_HANDOFF_NO_TRAIN_RESULTS.md).

Ứng dụng chấp nhận `TRAFFIC_M2F_EXECUTION=fp32-lookup` khi chọn M2-F trên CUDA. `fp32` là mặc định. Với Uvicorn, đặt policy trước khi khởi động; với launcher, dùng `-ExecutionPolicy fp32-lookup`.
