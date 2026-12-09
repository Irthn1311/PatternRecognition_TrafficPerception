# M3-I · Handoff Final Model Integration

**M3_I_FINAL_MODEL_READY · STOP_FOR_M3_I_REVIEW**

Nhánh `feat/m3-i-final-model-integration`. Đặc tả `807088df4c77ff6aa8aff2868db34367086b700d`. Ứng dụng M3-R `77e1110a4c23141cde0e69512dd950b4d063f3cf`. Model M2-F `f35db13758aa9f4d1b2f3e513110ee202437733a`, freeze `3c3c8a819400a2b34b91437be7f6dc9c26ca5562`. Merge `b06d948ec91580a2b815e29c4f47a8ccab5a2c87` có hai parent là đặc tả và đúng commit model đã duyệt. Merge base H là `fdd44559fad6aad14dafdb5ef43f11e1fecfedef`.

| Mốc | Trạng thái | Kết quả |
|---|---|---|
| I0 · Tích hợp source | PASS | Loader F thật, giữ instance header, strict tracking, TTL/eviction, legacy sessions và đường khởi chạy H. Năm file frozen, freeze và notebook lịch sử giữ đúng Git blob. |
| I1 · Restore | PASS | Hai CRC, SHA-256 ngoài, manifest và 49 payload khớp; 5 checkpoint đúng freeze. Hai trọng số biển dùng lại bản local đã khớp. ZIP gốc và checkpoint H giữ nguyên. CSV gốc được lưu nguyên CRLF theo hash Git. |
| I2 · Project 1 | PASS | Uvicorn TCP CUDA phục vụ F. Bốn response có mẫu thật. Kiểm freeze thiếu/sai, checkpoint thiếu/sai, ROI đèn độc lập, restart/instance, EXIF, strict/legacy và CPU được chọn tường minh. H golden 8/8 và F direct-vs-API 8/8 đạt. |
| I3 · Project 2 | PASS | Sáu workspace, ảnh/video và simulator recording, rollback giữ provenance, JPEG replay khớp và không phát sinh inference. Research đọc curves/metrics từ receipt đã xác minh. |
| I4 · Project 3 | PASS | Notebook Windows chạy đủ 6 ô code, forward/loss trên GTSDB TRAIN, đồ thị lịch sử và inference CPU bằng 5 checkpoint F. Huấn luyện mới `NOT_RUN`. |
| I5 · Nghiệm thu | PASS | 66 pytest, 18 Vitest, 17 Edge, typecheck/lint/build. Mỗi profile hoàn thành 100 request sau 12 warm-up và một ảnh 3,84 MP. |

[Tổng hợp và hash](../../results/m3i/summary.json) · [Restore](../../results/m3i/bundle_restore.json) · [Registry F](../../results/m3i/registry_m2f.json) · [Mẫu API](../../results/m3i/api_samples.json) · [Browser](../../results/m3i/browser_acceptance.json) · [Notebook](../../results/m3i/notebook.json) · [Ma trận môn học](../M3_COURSE_REQUIREMENT_MATRIX.md).

## Windows RTX 3050 Ti Laptop

Uvicorn TCP một worker, FP32, hai profile chạy lần lượt trên cùng sáu ảnh development.

| Profile | Cold (ms) | P50 (ms) | P95 (ms) | Mean (ms) | Request/s | PyTorch peak reserved | HTTP ảnh 3,84 MP |
|---|---:|---:|---:|---:|---:|---:|---:|
| M2-H | 2.386,09 | 956,88 | 1.117,10 | 843,44 | 1,19 | 854 MiB | 200 |
| M2-F | 2.290,37 | 890,74 | 1.065,69 | 805,62 | 1,24 | 936 MiB | 200 |

Median phần detector đèn 604,97 → 525,68 ms trong lượt đo này. Peak RSS quanh 1,5 GiB ở cả hai profile. Snapshot VRAM sau ảnh lớn là 3.450 MiB ở H và 2.979 MiB ở F, bao gồm desktop và khác nhau về tải ban đầu. Replay dùng cache JPEG bị giới hạn và nhận dạng theo lấy mẫu. Benchmark RTX 5060 Ti là receipt desktop riêng. [Runtime laptop](../../results/m3i/runtime.json) · [Runtime desktop](../../results/m2f/runtime.json).

## Chạy và tái kiểm

1. Dùng môi trường Windows Python 3.10.21, Torch 2.9.1+cu128, Torchvision 0.24.1+cu128. Gọi `python -m project1_api.restore_m2f <thư-mục-chứa-hai-ZIP>` để kiểm cả hai bundle trước khi cài payload. Có thể chạy lại helper với file hiện có đúng hash.
2. Chạy `project1_api/start_m3.ps1 -Profile m2f -Device cuda`; mặc định launcher cũng chọn F. Dùng `-Profile m2h` để khởi chạy lại H. Với CPU, thêm `-Device cpu`. Swagger và registry là nơi xác nhận profile, thiết bị và readiness.
3. Chạy frontend theo hướng dẫn Project 2. [Project 1](../../project1_api/README.md) · [Project 2](../../project2_ui/frontend/README.md) · [Notebook cuối](../../project3_ml/notebooks/final_course_recognition.ipynb).

Lỗi network, lỗi schema và queue saturation trong Edge có tiêm lỗi có kiểm soát. Gọi model, replay, TTL ngắn qua Uvicorn CPU, kiểm model thiếu và đổi F sang H đều dùng tiến trình thật. Notebook dùng CPU để kiểm cả đường chạy nhẹ. Gói visual local chứa ảnh Edge và hai hình từ notebook đã thực thi. Ghi hình MetaDrive đã có được phát lại. Webcam, M4 live, huấn luyện mới và bài nộp M6 để `NOT_RUN`. Bosch fresh test vẫn bị chặn HTTP 403.
