# Master plan v1.2-M3 — TrafficPerception

## M4 Live Traffic World

M4 đưa camera RGB MetaDrive vào Simulation Lab và giữ chế độ bản ghi. Dữ liệu nhận dạng chạy qua API M2-F đóng băng trên laptop. Level A và đánh giá miền mô phỏng dùng tách biệt. [Task M4](tasks/M4_LIVE_TRAFFIC_PERCEPTION.md) · [Handoff, bằng chứng và quyết định M5](handoffs/M4_HANDOFF.md)

## Bàn giao tích hợp M3-I

Profile M2-F được tích hợp vào ba project trên Windows. Bằng chứng tải checkpoint, inference TCP, replay, notebook và đối chiếu H/F nằm trong [handoff M3-I](handoffs/M3_I_HANDOFF.md). M4 live simulation và M6 bài nộp chính thức tiếp tục sau kiểm định tích hợp.

## M3-I integration decision — 2026-12-09 (active on integration branch)

M2-F training and package closure approved at f35db13758aa9f4d1b2f3e513110ee202437733a, M3-R core accepted at 77e1110a4c23141cde0e69512dd950b4d063f3cf, independent visual review pending local screenshots. Both final ZIPs transferred to laptop. TASK-04I integrates pinned model and app histories on a separate branch, verifies actual archives and frozen code, completes three course projects on Windows using final m2f, updates research/actual notebook and tests/benchmark. No retrain or thresholds change. M4 live simulation and M6 final Word/ZIP after review. Preserve old source refs and evidence. See docs/tasks/M3_I_FINAL_MODEL_INTEGRATION.md.

## M3-R decision — 2026-12-09 (active on application branch)

M3 functional core accepted scoped, independent UI screenshot review pending. TASK-04R is one bounded product quality pass: robust readiness/outage/session handling, exact analyzed-snapshot replay, visual label/UX refinement, model profile integration seam and reproducible launch. Preserve M2-H weights and receipts, M3 historical evidence, three course projects; no retrain or new research. M2-F desktop independent, actual integration after approval; M4/M5 live world/controller and M6 final Word/ZIP later. See docs/tasks/M3_R_PRODUCT_POLISH.md and docs/reviews/M3_INDEPENDENT_REVIEW.md.

## Cập nhật điều hành M3 — 2026-12-09 (ưu tiên hiện hành trên nhánh ứng dụng)

User quyết định phát triển sản phẩm trên laptop Windows với Codex, desktop Linux RTX5060Ti tiếp tục M2-F độc lập. M3 xuất phát từ M2-H fdd44559, model bundle chuyển về laptop; giữ API/DetectionResult contract ổn định, tích hợp profile M2-F sau khi hoàn thành và kiểm định. Ba project bắt buộc: Python REST API input/output JSON thực, UI gọi API, notebook xây dựng/huấn luyện/đánh giá/chọn model với >=3 thử nghiệm đã có. Báo cáo Word và nộp cuối M6, M3 chuẩn bị evidence. Không retrain, không đa seed, không sửa SAC, M4 world/M5 supervisor sau. M3 task và design là nguồn ưu tiên, các phần lịch sử giữ để truy vết.

## Cập nhật điều hành M2-F — 2026-12-09 (lịch sử huấn luyện)

TASK-03F mở rộng dữ liệu thực, tối ưu pipeline desktop và fine-tune general, light từ checkpoint tự huấn luyện. TPNet-Sign và E3 được giữ nguyên. Checkpoint được chọn bằng dev trước đánh giá xác nhận. [Handoff M2-F](handoffs/M2_F_HANDOFF.md).

## Cập nhật điều hành 2026-12-08 (ưu tiên hiện hành)

User yêu cầu mô hình do nhóm tự thiết kế và tự huấn luyện từ đầu, tăng chất lượng nhận dạng trước UI. RTX5060Ti16GB Linux RAM32GB là máy chính duy nhất; bỏ laptop-first. M0/M1 đã nghiệm thu phạm vi, M2/M2-R baseline chức năng và cải thiện paired nhưng chất lượng PARTIAL. Mốc H0–H6 TPNet thay thế các ý định M2-H pretrained, đọc docs/tasks/M2_H_TPNET.md và execution profile. Project3 training/ablation, Project1 model thật, Project2 app là yêu cầu cốt lõi; M4 demo A và M5 điều khiển B là mở rộng không chặn nộp khi môn học đủ. Không RL training. SAC mới 75d3934 cần 409D encoder ->818D temporal + TTC, không mặc định tương thích world mới. Các phần bên dưới là kế hoạch gốc giữ để truy vết, khi mâu thuẫn ưu tiên cập nhật này và task hiện hành.

Ngày: 2026-12-07. Trạng thái: DESIGN_BOOTSTRAP. Phạm vi đã thống nhất trong thảo luận; mọi số đo, ngưỡng và lựa chọn triển khai còn phải xác nhận bằng dữ liệu. Không tuyên bố sản phẩm đã hoạt động.

## 1. Bài toán và yêu cầu môn học

Phát hiện, phân loại và theo dõi đối tượng giao thông từ RGB; kết hợp ngữ cảnh để hỗ trợ controller trong simulator. Ba project liên kết: Project 3 ML (Notebook/module Python, ít nhất 3 thử nghiệm có so sánh và chọn model), Project 1 REST API Python nhận mẫu trả JSON, Project 2 ứng dụng tương tác gọi API. Báo cáo Word: phát biểu bài toán; thiết kế giải pháp/dữ liệu/mô hình/công nghệ; thử nghiệm và lựa chọn; sản phẩm (giao diện, API); hạn chế và phát triển. Không nhúng toàn bộ source vào Word. Nộp ZIP chứa ba project, notebook, báo cáo và dataset nếu nhỏ hoặc link nếu >20 MB. Đối chiếu lại thông báo Classroom hiện hành trước nộp, nhất là deadline, rubric và tên nhóm.

## 2. Scope và ưu tiên

P0 = đủ yêu cầu môn học, có sản phẩm độc lập. P1 = scope đầy đủ đã chọn, mục tiêu bàn giao mức B. P2 = tăng chất lượng khi các mốc chính đạt. Các ưu tiên là thứ tự phát triển, không phải tiêu chí giảm phạm vi âm thầm.

| Hạng mục | Ưu tiên | Nghiệm thu |
|---|---|---|
| SignCNN 43 lớp GTSRB từ đầu, E1–E3 | P0 | Split theo track; train, val, test; checkpoint và notebook |
| HOG + SVM | P1 | Baseline cùng split |
| LightCNN từ đầu, red/yellow/green và reject | P1 | Nhãn nguồn đã audit, đánh giá theo lớp |
| Detector ô tô, xe tải, xe máy, xe đạp, người đi bộ, đèn, biển | P1 | Full-frame, đo recall/AP; không dùng oracle ROI khi demo |
| Xe buýt, cọc tiêu, rào chắn | P1/P2 | Phát hiện trong ảnh theo lớp đã có annotation; asset mô phỏng khi phù hợp |
| Tracking và temporal filter | P1 | ID ổn định, đo delay/mất track |
| RGB/depth; association với tuyến | P1 | Calibration, age, range có đơn vị và valid flag |
| World mới | P1 | Đường thẳng, giao lộ, đô thị hỗn hợp; xe máy và người đi bộ có scene |
| Supervisor tốc độ, STOP, đèn đỏ | P1 | Closed-loop có can thiệp thực, không dùng label simulator |
| Cảnh báo xe trước; giảm tốc theo khoảng cách | P1/P2 | Định vị theo hành lang di chuyển; chỉ can thiệp sau đo khoảng cách và hiệu chỉnh |
| REST API + UI ảnh | P0 | Request ảnh thật -> prediction -> render |
| Video/Simulator Dashboard | P1 | Overlay đúng frame, hiển thị proposed/applied action |
| Đa miền và robustness | P1 | Real vs sim, lớp chung, khoảng cách, che khuất |
| Việt Nam taxonomy, bus dynamics, nâng cấp cảnh quan, LiDAR fusion nâng cao | P2 | Có evidence riêng, không chặn P0/P1 |
| RL training mới, tự chuyển làn/vượt xe, road deployment | OUT | Không triển khai |

Mức A: perception-only chạy cùng controller. Mức B: Supervisor thực sự điều chỉnh hành động trong các scenario đã kiểm chứng. Mức C: policy đa phương thức, ngoài phạm vi. Mức A là fallback tích hợp, không có nghĩa đủ tất cả scope đã chọn; P0 là fallback đáp ứng yêu cầu tối thiểu môn học. Không gọi Supervisor là formal safety shield.

## 3. Những quyết định khác môn AI nâng cao

Không giữ MapSuite 240 map, Workbench, race multi-agent, reward, campaign Kaggle, protocol RL cũ. MetaDrive là engine dự kiến, map mới phục vụ nhận dạng; chọn geometry đơn giản theo nhu cầu cảnh. Controller có thể thay thế: manual, PID/heuristic route follower, SAC nếu tương thích. Không đợi checkpoint nâng cấp. SAC bundle phải có encoder 409D/F09/terminal preview/action adapter đúng version, không chỉ model.zip. Map mới có thể ngoài phân bố RL; nếu SAC lỗi, ghi nhận và chuyển sang controller phù hợp cho thí nghiệm chính, không tự sửa weight.

## 4. Ba workstream song song

A — Traffic World: actor, asset catalog, scenario, RGB/depth, annotation, lifecycle, controller adapter.
B — Data & ML: kiểm kê nhãn, dataset manifest, GTSRB, CNN, HOG/SVM, light, detector, tracking, export.
C — Application & Integration: shared contract, REST API, UI, scene state, Supervisor, telemetry, evaluation.
Không để A chặn B; C có thể phát triển schema/fixture test trước nhưng production API không được trả prediction giả.

## 5. Roadmap theo sản phẩm kiểm chứng

| Mốc | Kết quả | Điều kiện |
|---|---|---|
| M0 | Bootstrap, data inventory, RGB smoke, contract | Có evidence thực, partial nếu chưa đủ môi trường; xem task M0 |
| M1 | SignCNN + E1–E3, E0 nếu đủ | So sánh validation, checkpoint, test theo protocol |
| M2 | LightCNN + detector + tracking cơ bản | Đo cả crop và full-frame; kiểm tra nhãn/reject |
| M3 | REST API + Image Lab + Video Lab | API thật, upload validation, UI sử dụng API |
| M4 | Traffic World + camera + controller + scene state | Scenario độc lập, annotation, demo A, không leakage |
| M5 | Supervisor mức B | Speed/STOP/light, B0–B3, failure analysis; object range nếu pass |
| M6 | Báo cáo và release | ZIP 3 project, notebook, dataset link, weights/hash, hướng dẫn tái lập |

Không quy định số ngày chưa có căn cứ. M0 camera và M1 pilot chạy song song. M2–M4 có thể triển khai chồng lấn; M5 cần M2 + M4; M6 có thể soạn báo cáo từ đầu. Chốt model trước test. Không tự tạo kết quả thay cho thí nghiệm chưa chạy.

## 6. Product journey

Image Lab: upload ảnh crop hoặc toàn cảnh, box/label/top-k, model version; Video Lab: video, track và sự kiện; Simulator: chọn scenario/controller, camera, toggle Supervisor, proposed vs applied action, lý do; Experiment Dashboard: metric theo run/seed/class và failure cases. Ưu tiên Image Lab trước; không dùng mock metrics để trình diễn kết quả nghiên cứu.

## 7. Rủi ro và phương án

| Rủi ro | Phương án |
|---|---|
| Detector bỏ sót biển/đèn nhỏ | Baseline COCO cho phương tiện + sign detector; eval theo size; cân nhắc fine-tune BDD/GTSDB |
| Domain shift | Real/sim test riêng; independent assets và scenario; fine-tune chỉ trên sim train |
| Nhãn không đầy đủ | Audit ontology; không ghép dataset mù; ignore regions/partial labels hoặc train riêng |
| Không có model xe máy | Asset GLB/GLTF có quyền sử dụng, actor kinematic đơn giản, test hình dáng/collision; không gọi physics chính xác |
| Đèn native làm LiDAR biết màu | Vision-only light, cùng config baseline, kiểm tra observation paired |
| SAC không tương thích map | Manual/PID/heuristic fallback; đánh giá riêng |
| False interventions/unknown | Explicit unknown, timestamp, hysteresis, log, giới hạn scenario; không tuyên bố an toàn |
| GPU bận train RL | Profile tài nguyên, CPU smoke, chọn một job GPU tại một thời điểm nếu cần |
| Scope creep | P0 trước, P1 theo evidence; không xây lại RL stack |

## 8. Định nghĩa hoàn thành

Mỗi task ghi commit, environment, lệnh chạy, artifact paths/hash, tests pass/fail, giới hạn và bước tiếp theo. Không đánh dấu done chỉ vì code tồn tại. Thực nghiệm giữ provenance, split manifest và config. Release cuối: hướng dẫn cài đặt mới, checkpoint thật, demo độc lập; không nhập credential, dataset lớn hoặc asset chưa có quyền vào repo public. Không thay đổi repo AI nâng cao. 
