# Architecture & contracts v1.1

## M3 contract amendment — 2026-12-09

Project2 React+TypeScript/Vite calls existing Project1 FastAPI through local same-origin proxy; Project3 notebooks use actual own-trained models. UI contract derived from existing /models, /predict/sign, /predict/light, /analyze/image, /analyze/frame; preserve half-open original pixel coordinates, optional status/range/track and source clock, one in-flight frame, no stale overlay, profile metadata from readiness. M2-H now laptop deployment, M2-F runtime+checkpoint+freeze later; no direct frontend checkpoint load, no automatic external fallback. No new simulation world or controller in M3. See docs/tasks/M3_RECOGNITION_APPLICATION.md and docs/M3_PRODUCT_DESIGN.md.

Active amendment: TPNet custom scratch detector with P2–P5, shape-aware/multi-positive ablation, plus frozen SignCNN E3 and own LightCNN. Model registry retains historical M2/M2-R profiles as references. Linux desktop RTX5060Ti16GB primary. SAC+TTC 75d3934 optional later: public 409D preprocessing + temporal delta ->818D; controller must maintain 10Hz and reset temporal state, no fabricated vectors or GT in perception. Action arbitration may restrict longitudinal SAC+TTC action only in separately validated sim scenarios. See current H task; legacy 409D adapter and other proposal text below are historical, not mandate to rebuild RL or current detector.

## 1. Cấu trúc đích, chưa phải file code đã triển khai

```text
project1_api/       # FastAPI app, schemas/routes, API tests
project2_ui/
  frontend/        # React + TypeScript (đề xuất)
  simulator/       # MetaDrive world, sensors, adapters, supervisor
project3_ml/       # notebooks, models, training, evaluation, configs
perception_core/   # model registry, preprocess, detector, classifiers, tracking
datasets/          # manifests, acquisition instructions; raw ignored
assets/            # manifest; source/license/hash
checkpoints/       # manifest; weights external/local
experiments/       # configs và scripts
results/           # nhỏ, reproducible summaries; raw run artifacts ignored
tests/
docs/
```

Dependencies: Python 3.10 là điểm xuất phát vì MetaDrive pin cũ; xác minh torch/CUDA tương thích GPU thực tế, không sao chép máy móc requirements cũ. Tách env ML/API và simulator nếu dependency conflict; khóa version sau smoke test. Không buộc ROS2/Docker/WebRTC/microservices ngay. Có thể dùng một process cho mode synchronous và worker riêng cho realtime. API không train khi nhận request.

## 2. Data flow

```mermaid
flowchart TD
  W[Traffic World] --> RGB[RGB camera / FrameProvider]
  W --> Range[Calibrated depth or lidar]
  W --> GT[Private evaluator ground truth]
  RGB --> D[Detector]
  D --> S[SignCNN]
  D --> L[LightCNN]
  D --> O[Object classes]
  S --> T[Tracking and temporal fusion]
  L --> T
  O --> T
  T --> SS[Traffic Scene State]
  Range --> SS
  Map[Static geometry and route context] --> SS
  P[Replaceable controller] --> A[Action arbitration]
  SS --> A
  A --> W
  GT --> E[Offline evaluation only]
  T --> E
  T --> API[REST API and UI]
  A --> API
```

ImageProvider, VideoProvider, MetaDriveProvider cùng một inference core. Dùng hai detector baseline nếu COCO chưa định vị generic sign; detector hợp nhất fine-tune là ứng viên tối ưu, không mặc định tốt hơn. SignCNN/LightCNN weights tự huấn luyện. Detector class labels khác classifier class IDs; định nghĩa ontology riêng, không hardcode CARLA label index trước audit. Xác định confidence detector và classifier riêng, không tự xem tích của chúng là probability calibrated. Reject khi confidence/ROI/age không phù hợp. Class labels không phải driving instruction.

## 3. Contract tối thiểu (định nghĩa logic, implementation ở M0)

Frame: episode_id, frame_id, sim_time_s (nullable ngoài sim), captured_monotonic_s (process clock), source, width, height, RGB uint8 HWC; optional camera intrinsics/extrinsics/range reference. Frame identity duy nhất trong source/episode. Khi serialize image qua HTTP dùng multipart; metadata JSON. Không đưa GT vào Frame.

Detection: bbox_xyxy_px (half-open, x1/y1 inclusive, x2/y2 exclusive, original image coordinates, clipped), coarse_class, detector_score [0,1], optional classifier_label, classifier_score, model_id, track_id (episode-scoped). Unknown/rejected explicit, không gán label giả. Detection result: frame identity, model versions, inference latency_ms, detections, status; error khác empty detections. Metadata về calibrated range: value_m hoặc null, method, valid, uncertainty; range không được suy ra trực tiếp chỉ từ class hoặc bbox.

SceneState: source frame ID/time, tracked objects, relevant signal IDs, observed label, confidence, association status, active speed limit and provenance, static stop line distance, stale/unknown flags. Geometry map có thể hỗ trợ association/vạch dừng; không đọc sign class hoặc signal color từ map/scenario registry. Ground truth chỉ evaluator và oracle diagnostic có cờ riêng.

DrivingController: reset(context), propose(observation) -> normalized steering, throttle_brake in [-1,1]. SAC adapter giữ 409D encoder và đúng action transform. Không làm vector giả. Manual/heuristic/PID hỗ trợ scenario mới.
Supervisor: reset(episode_id), evaluate(proposed_action, SceneState, ego_state, route_geometry) -> applied_action, intervention, reason, source_frame_id, policy_version, status. Reject stale/cross-episode. Steering giữ nguyên trong scope chính; hạn chế longitudinal command, calibration theo simulator. Không release red/STOP vì detection mất. Unknown policy cần định nghĩa theo scenario; log mọi can thiệp và hậu quả. Không sử dụng ảnh hoặc metadata chưa được đồng bộ.

## 4. API

GET /health (liveness), GET /models (model status, hash, labels, preprocess), POST /predict/sign, POST /predict/light (multipart ROI), POST /analyze/image (full scene), POST /analyze/frame (optional metadata), GET /simulation/status, GET /simulation/telemetry. Tách readiness khỏi liveness, 503 nếu checkpoint không có; 4xx input sai, 5xx lỗi thực; không return synthetic prediction ở production. Giới hạn kích thước upload, validate decoded image. UI dùng API. Simulator có thể gọi core nội bộ. Streaming có thể thêm MJPEG/WebSocket sau REST.

## 5. Traffic World

Map geometry và actor/scenario độc lập. Tận dụng MetaDrive PG blocks và native cars/truck/cyclist/pedestrian/cone/barrier; thêm sign templates và light mesh, motorcycle actor; bus khi asset có sẵn. Không cần 43 mesh độc lập, cần texture đúng taxonomy. Bản đồ tối thiểu: đường thẳng nhiều làn, giao lộ có vạch dừng, cảnh hỗn hợp đô thị. Scenario schema: id, split, seed geometry, seed actor, map spec, route, spawn positions (lane + longitudinal/lateral), actor behavior, signal schedule, camera config, conditions, criteria. Không dùng lịch màu/label trong prediction hoặc Supervisor.

S01 speed, S02 STOP, S03 light, S04 direction consistency, S05 lead vehicle (car/motorcycle), S06 pedestrian/cyclist/occlusion, S07 cone/barrier, S08 mixed. Chọn một số case cho M0, không build tất cả ngay. Native light có collision mask phụ thuộc màu; tạo vision-only mode với render độc lập, kiểm chứng red/green tại cùng pose và seed không đổi observation đưa vào controller. Không suy luận 'đã tách leak' chỉ vì dùng RGB CNN.

Annotation: projected box hoặc instance mask, xử lý clipping/occlusion, class/instance, distance, timestamp, calibration. Kiểm tra bằng ảnh overlay. GT export đường riêng, không có trong inference input. Depth pixel -> metric phải verify buffer nonlinear/coordinate conventions, co-registration; không đọc exact object distance từ simulator như thể cảm biến.

## 6. Runtime

Mode synchronous: 1 quyết định 10 Hz mô phỏng, frame mới tại step đã chọn, deterministic eval nếu khả thi. Realtime: capture/render theo engine, latest-frame mailbox và bounded queue, inference worker, supervisor 10 Hz; frame age và end-to-end latency p50/p95. Các tần số là mục tiêu, không phải số đo. Không chặn renderer vô hạn. Cleanup on reset, no stale mailbox, thread lifecycle, actor ownership. Freeze model/artifact versions per run. 
