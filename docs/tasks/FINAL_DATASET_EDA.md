# TASK — EDA bổ sung cho báo cáo cuối kỳ TrafficPerception

## 0. Mục tiêu, phạm vi và ngữ cảnh cho Codex mới

Repository: https://github.com/Irthn1311/PatternRecognition_TrafficPerception

Đồ án môn Phân tích và Nhận dạng mẫu, Đại học Sài Gòn. Sản phẩm đã hoàn thành ba project: REST API Python/FastAPI; Recognition Studio (React/TypeScript, ảnh, video và mô phỏng MetaDrive); Jupyter Notebook xây dựng và đánh giá mô hình. Báo cáo Word đã viết năm chương, slides đã mở rộng thành 34 trang. Giảng viên yêu cầu luồng: bài toán → dataset → EDA → các thử nghiệm xây dựng mô hình → chọn mô hình → demo endpoint/webapp → hạn chế và hướng phát triển. Hiện cần bổ sung EDA có hệ thống để hoàn thiện báo cáo/slides/notebook, không phát triển sản phẩm thêm.

Hệ thống cuối sử dụng năm checkpoint thuộc ba họ mô hình:
- TPNet-M Quality: phát hiện người đi bộ, xe đạp, ô tô, xe máy, xe buýt, xe tải; input W×H 960×576.
- TPNet-Sign: phát hiện vị trí biển báo; 1280×768.
- TPNet-Light Quality: phát hiện đèn tín hiệu; 640×640, kết hợp ô ảnh chồng lấp.
- SignCNN phần dư: phân loại 43 lớp biển báo, ROI 64×64.
- LightCNN: phân loại red/yellow/green/unknown/not_traffic_light, ROI W×H 32×64.

Nghiên cứu đã thực hiện: HOG–SVM đối chứng; CNN cơ sở, CNN + augmentation, CNN phần dư qua ba seed 42, 43, 44; TPNet một tầng P2, FPN P2–P5, gán theo cạnh ngắn và ghép nhiều điểm dương; mở rộng mạng, độ phân giải, dữ liệu; bổ sung Quality Head; phát hiện/phân loại chuyên biệt biển và đèn. M2-F là tên nội bộ của cấu hình tích hợp cuối, không dùng làm tên phương pháp khoa học chính trong báo cáo. Tối ưu FP32 lookup và hành trình demo đã nghiệm thu. Không làm lại các công việc đó.

Base khi lập task: `b99acd80869402cf351f656fae6e98f3f8bd49a4`. Codex phải fetch main hiện tại; base chỉ để truy vết, không reset về base nếu có commit mới. Bảo vệ mọi thay đổi trước đây.

Đây là EDA hồi cứu sau huấn luyện: phân tích đặc điểm dữ liệu đã sử dụng và đối chiếu chúng với quyết định thiết kế cùng kết quả nghiên cứu hiện có. Không tuyên bố toàn bộ quyết định ban đầu được suy ra từ EDA mới. Không khẳng định quan hệ nhân quả chỉ dựa vào phân bố dữ liệu.

### Ràng buộc tuyệt đối
- KHÔNG train, fine-tune, distill, QAT, thay trọng số, đổi ngưỡng, đổi split, tái lấy mẫu huấn luyện hoặc thay kiến trúc. Không cần GPU, Neon, dịch vụ cloud, API key hoặc cơ sở dữ liệu mới. Không gọi optimizer/model forward; phép phân tích gán mẫu hình học không cần checkpoint.
- Không thay đổi Project 1, Project 2, frozen model sources, checkpoint, kết quả thực nghiệm lịch sử, ảnh demo hoặc các notebook đã nghiệm thu. Có thể thêm README/link notebook mới và tài liệu EDA độc lập. Không sửa báo cáo Word/PPTX trong task này.
- Không tự động xóa, sửa annotation, deduplicate lại corpus thật hay tái tạo split khác. Nếu phát hiện bất nhất, chỉ ghi nhận và phân loại. Không dùng test/confirmation để lựa chọn cấu hình mới. Có thể mô tả phân bố test từ dữ liệu đã khóa, tách khỏi train.
- Ưu tiên dữ liệu và manifest chính xác đã có trên máy. Không thay thế bằng dataset khác hoặc coi toàn bộ bộ benchmark công khai là tập đã huấn luyện. Không dùng ảnh demo để giả lập phân tích corpus.
- Không tải lại dataset lớn, không tự gọi tài nguyên trả phí, không chuyển dataset ra khỏi máy, không quét toàn bộ ổ đĩa. Tìm trong checkout/worktree và thư mục dữ liệu dự án đã biết, nhận đường dẫn dữ liệu từ tham số CLI/env nếu cần. Nếu dữ liệu trên desktop khác laptop, báo đường dẫn/khối công việc cần chạy trên máy có dữ liệu. Tiếp tục với phần dữ liệu truy cập được thay vì dừng toàn task.
- Không commit ảnh raw, dữ liệu có giới hạn bản quyền, ZIP dataset, checkpoint, cache lớn, thông tin cá nhân/đường dẫn máy cục bộ. Không nới .gitignore để đưa raw/processed data vào Git. Chỉ công bố thống kê tổng hợp, mã và hình khoa học đủ điều kiện giấy phép. Ảnh minh họa từ nguồn thực phải có nguồn và quyền sử dụng rõ ràng.

## 1. Đọc nguồn và xác minh dữ liệu (EDA-00)

Đọc trước:
- datasets/README.md; docs/TEAM_START_HERE.md; docs/EXPERIMENTS.md; docs/TEAM_REPORT_SOURCE.md; docs/OPEN_ISSUES_AND_NEXT_STEPS.md.
- results/m1/data.json; results/m1/test.json; results/m2/{coco_data,gtsdb_data,bosch_data,carla_data}.json; results/m2r/data_audit.json; results/m2h/h1_dataset_audit.json; results/m2f/f1_dataset_audit.json; results/m2f/f3_light_results.json; results/m2f/confirmation.json; results/m2f/freeze.json. Đọc thêm kết quả ablation và training receipts có liên quan nếu có.
- project3_ml/m1/data.py, project3_ml/m2/detection_data.py, project3_ml/m2/lights_data.py, project3_ml/tpnet/{config,geometry,assign}.py, project3_ml/m2f/{fast_dataset,f3_light}.py; các notebook nghiên cứu hiện hành và mã tạo manifest tương ứng.
- Nếu một đường dẫn thay đổi, tra cây repo/mã thực tế. Không dựa duy nhất vào bảng kỳ vọng bên dưới.

Xác định từng dataset × split × stage (gốc, đã lọc, tile/ROI huấn luyện, confirmation); ghi unit ảnh/frame/hộp/ROI, đường dẫn logic, phiên bản nguồn, ID/group split, số lượng kỳ vọng, số lượng tìm thấy, số lượng đọc được, hash manifest/annotation khi có, số thiếu/lỗi và lý do. Xác minh local manifest bằng receipt lịch sử khi có. Không lấy hash mới để hợp thức hóa manifest khác. Phân biệt xác minh manifest với xác minh toàn bộ file ảnh.

Các mốc đối chiếu (đã có trong repository, không phải số liệu EDA mới):
| Nguồn | Train | Val/dev | Test/confirmation | Ghi chú |
|---|---:|---:|---:|---|
| GTSRB | 31.379 ROI | 7.830 ROI | 12.630 ROI official | 43 lớp; chia phần train gốc 39.209 theo track |
| GTSDB | 480 ảnh, 678 hộp | 120 ảnh, 174 hộp | 35 ảnh, 37 hộp | Cohort giữ riêng; không đồng nhất với toàn bộ 300 ảnh test của nhà phát hành |
| COCO 2017 | 29.400 ảnh, 204.517 hộp sáu lớp | 1.000 ảnh | 600 ảnh, 4.087 hộp | Train 12.000 + 17.400; confirmation từ train2017 giữ riêng, không giao train/dev dự án |
| Bosch | 2.070 frame, 7.060 hộp | 732 frame, 1.537 hộp | Chưa đo độc lập | 732 là development, không gọi official independent test; phân biệt nhãn gốc/mapping |
| CARLA Traffic Light | 12.786 ROI | 2.396 ROI | 2.961 ROI | 5 lớp; sau lọc trùng; chỉ riêng nguồn CARLA, không phải toàn bộ dữ liệu LightCNN |
| MetaDrive | Không phải tập train chính | Gallery/dev riêng | 90 ảnh từ 9 lượt mô phỏng | Chỉ inventory bổ sung; không trộn với 5 nguồn huấn luyện hoặc coi 6 lượt hành trình là benchmark detection |

Tham chiếu nguồn chính thức: GTSRB https://benchmark.ini.rub.de/gtsrb_dataset.html ; GTSDB https://benchmark.ini.rub.de/gtsdb_dataset.html ; COCO https://cocodataset.org/#download ; Bosch https://zenodo.org/records/12706046 ; CARLA https://zenodo.org/records/20575485 . Không cần truy cập Internet nếu local đủ. BDD100K chỉ khảo sát, không đưa vào corpus đã train. Với Bosch independent test trước đó bị HTTP 403, không cố vượt giới hạn hay coi annotation-only là đánh giá inference.

Phân loại trạng thái từng phép đo, không chỉ từng dataset:
- FULL_ANNOTATION: đúng cohort và đầy đủ annotation đã xác minh.
- FULL_PIXEL: đúng cohort và đọc đầy đủ ảnh yêu cầu.
- SAMPLED_PIXEL: ảnh chọn theo quy tắc cố định và có manifest sample, n/coverage.
- HISTORICAL_AUDIT: số liệu có sẵn từ lần kiểm tra trước, không chạy mới.
- PARTIAL / BLOCKED / NOT_APPLICABLE: có nguyên nhân, mẫu số và phạm vi rõ.
Có thể một dataset có FULL_ANNOTATION nhưng SAMPLED_PIXEL hoặc BLOCKED đối với hình ảnh. Không báo FULL chỉ vì số hàng trùng expected. Nếu mất manifest đúng cohort, không tạo mới split để giả vờ khôi phục.

Lưu inventory, evidence map, danh sách blocker vào results/eda/preflight/. Dùng dữ liệu kiểm tra lịch sử làm fallback có nhãn; nếu có đủ annotation chính xác thì thực hiện toàn bộ EDA hình học ngay cả khi ảnh thiếu.

## 2. EDA-01 — Tổng quan, nhãn và mất cân bằng (bắt buộc)

Với cả năm nguồn:
- Bảng số lượng ảnh/ROI, hộp, số lớp, split/group, tỷ lệ split; tổng theo split và lớp, số ảnh âm (không hộp thuộc ontology đang xét) cho detection.
- GTSRB: 43 lớp, counts train/val/test khi có, tên lớp/ID, min/max, imbalance ratio; plot 43 lớp theo ID, không bỏ lớp ít mẫu.
- GTSDB: số ảnh/hộp, phân bố 43 fine class thực có theo split; zero support phải phân biệt class không xuất hiện và thiếu annotation.
- COCO: sáu lớp, số hộp, số ảnh có lớp, tỷ trọng hộp theo lớp, ảnh âm; không nhầm số hộp với số ảnh. So sánh phân bố 12.000/29.400 nếu đúng cohort và có ý nghĩa; không cộng tập con hai lần.
- Bosch: thống kê nguyên trạng nhãn raw (bao gồm mũi tên/off) và mapping theo đúng source từng classifier/evaluator. Ba màu actionable phải có mẫu số riêng. Không gộp nhãn mũi tên vào red/green nếu implementation không làm vậy.
- CARLA: năm lớp, split, collection/prefix, phân bố nhãn theo nhóm thu thập; raw 18.201 và sau dedup 18.143; không cộng raw và processed.
- LightCNN: nếu có manifest/receipt ROI cuối, phân biệt các crop CARLA giữ lại, crop GT Bosch, ROI detector và hard negatives. Đối chiếu tổng 23.019 crop báo cáo cuối, không tự suy ra thành phần thiếu. Phân biệt số ROI độc nhất với số lượt sampling/oversampling.

Tính số lượng, tỷ lệ %, max/min chỉ trên lớp có support >0, số lớp vắng riêng. Dùng đơn vị và mẫu số trong mọi bảng. So khớp tổng bằng assert, bảo lưu khác biệt nếu không khớp. Không coi mất cân bằng là nguyên nhân đã chứng minh cho một lỗi model.

## 3. EDA-02 — Hình học ảnh, đối tượng và mật độ (trọng tâm TPNet)

Chạy trên toàn bộ annotation của cohort đúng nếu truy cập được; riêng GTSRB/CARLA là ROI classification, không tạo bounding box giả cho chúng. Tách ảnh gốc, ROI trước resize và tensor sau resize nếu có thông tin.
- Width/height ảnh, aspect ratio W/H; summary n, min, median, mean, SD (nêu quy ước), Q1/Q3, P5/P95, max và histogram.
- Với GTSDB/COCO/Bosch: w=x2-x1, h=y2-y1 theo half-open xyxy đúng mã nguồn; area, sqrt(area), min(w,h), max(w,h), w/h, diện tích tương đối wh/(W×H), tâm bbox chuẩn hóa x/W,y/H. Phân bố theo lớp/split; ghi rõ pixel gốc hay sau resize. Tách crowd/ignored/invalid; không bỏ âm thầm khỏi denominator. Nếu dùng nhóm COCO small/medium/large, nói rõ diện tích bbox hay segmentation area và ngưỡng; không gọi đó là chính thức nếu dùng định nghĩa khác.
- Phân bố số hộp mỗi ảnh, % ảnh âm, co-occurrence theo lớp (đếm ảnh có cả hai lớp, không đếm cặp hộp thành số ảnh), heatmap vị trí tâm chuẩn hóa và mật độ.
- Mức chồng lấp: chỉ so cặp hộp hợp lệ trong cùng ảnh; tính IoU và tỷ lệ ảnh/hộp có neighbor IoU>0, >=0,1, >=0,5, mẫu số rõ ràng. Ưu tiên max-IoU mỗi hộp và số ảnh có overlap, không để ảnh đông đối tượng áp đảo khi diễn giải; dùng chunk/sweep cho ảnh dày, không all-pairs giữa tất cả ảnh. Báo riêng collision vị trí lưới (không đồng nghĩa với IoU).
- Tính lại hình học sau letterbox theo đúng project3_ml/tpnet/geometry.py, gồm rounding, scale_x/y và padding. COCO 960×576, GTSDB 1280×768, Bosch 640×640 (W×H). Với Bosch phân biệt full-frame letterbox và tile đã dùng thực tế; nếu không khôi phục được manifest/rule tile thì chỉ báo phép mô phỏng hình học có điều kiện. Không coi full-frame scale là tile scale; không nhân số hộp vì một đối tượng nằm nhiều tile nếu đang thống kê unique object.
- Với mỗi cohort chính, báo cạnh ngắn <4/<8/<16 px sau transform, quantile, phân bố P2–P5 theo select_level thực tế. Dùng `letterbox_info_only`, `forward_boxes`, `select_level` hoặc wrapper đã kiểm thử tương đương; đọc config chính xác.
- Phân tích trực tiếp gán mục tiêu trên CPU bằng `assign_image_targets`: so T1 (gán theo kích thước), T2 (cạnh ngắn), T3 (ghép coverage-first + nhiều điểm, k_max=3); có thể thêm T0 và T2b nếu hợp lý. Cố định cohort, resolution, valid-center masks, labels và radius đúng cấu hình. Nếu chi phí lớn, lấy mẫu cố định trước, ưu tiên 500–1.000 ảnh COCO train đại diện theo mật độ/lớp, GTSDB/Bosch nếu khả thi. Dùng cùng sample giữa các variant, không chỉ chọn ảnh có collision. Báo actual n, tổng GT hợp lệ, coverage, collision, positives/GT, số hộp không thể gán và cách định nghĩa theo AssignmentStats. So sánh P2-only tại cùng resolution chỉ là đối chứng hình học, không phải huấn luyện ablation mới. Không suy ra AP từ coverage.
- Đối chiếu EDA với thực nghiệm TPNet đã có: T0–T3 trên 4.000/1.000 ảnh seed 42; T0/T3 ba seed; các kết quả macro AP50 giữ nguyên. Phân biệt EDA trên cohort cuối với ablation lịch sử.

Đầu ra khoa học chính: CDF cạnh ngắn theo dataset/transform, phân bố kích thước hộp, heatmap vị trí, mật độ hộp, tỷ lệ overlap và thống kê gán theo tầng. Chỉ vẽ những gì đủ dữ liệu.

## 4. EDA-03 — Đặc trưng thị giác (CPU)

Ưu tiên dùng ảnh thực chưa augmentation. Chọn train trước khi xem kết quả; nếu muốn so train/dev/test, quy tắc giống nhau, không dùng để chỉnh model. Không bắt buộc decode toàn bộ dataset lớn. Chạy streaming, giới hạn worker và memory để phù hợp máy; lưu tiến độ/resume. Mặc định seed 42, ngân sách ban đầu tối đa khoảng 2.000 ảnh/ROI mỗi nguồn train, 500 mỗi split còn lại; nếu nguồn ít hơn thì dùng toàn bộ khi thuận tiện. GTSRB/CARLA phân tầng lớp; detection phân tầng theo ảnh/nhãn/mật độ hoặc sample uniform đã ghi rõ. Bosch lấy mẫu theo nhóm/frame để tránh chỉ chọn khung liền nhau. Nếu oversample lớp hiếm thì không gọi thống kê pooled là đại diện population nếu chưa có trọng số thích hợp. Ghi danh sách ID sample, sampling method, seed, n, coverage từng lớp, ảnh không đọc được; không chọn lại cho đẹp.

- Kích thước và aspect ratio ảnh/ROI gốc; mean/std RGB trong [0,1], thống kê cấp pixel và cấp ảnh phân biệt; không trộn ảnh resize với ảnh gốc mà không ghi.
- Độ sáng: luma proxy Y=0,2126R+0,7152G+0,0722B trên giá trị RGB chuẩn hóa, ghi rõ không phải photometric luminance hiệu chuẩn. Mean/median per-image, quantile. Độ tương phản: std(Y) per-image; tỷ lệ pixel gần tối/sáng có threshold cố định và ghi công thức.
- Độ mờ: variance of Laplacian trên ảnh xám với preprocessing xác định. Chỉ số proxy phụ thuộc resolution/nội dung; nếu so nguồn khác nhau, resize nhất quán cho nhóm nhiệm vụ cùng loại, báo kích thước và kernel, tách toàn cảnh và ROI. Không gán nhãn 'ảnh lỗi' tự động theo blur score.
- GTSRB ROI thật; GTSDB toàn cảnh và crop GT nếu có; COCO toàn cảnh; Bosch toàn cảnh và ROI GT, CARLA ROI. So Bosch–CARLA ở cùng loại ROI và preprocessing, không so trực tiếp histogram toàn cảnh với crop đèn. So distribution theo class khi đủ n; không khẳng định domain gap gây lỗi cụ thể chỉ từ thống kê độ sáng.
- Xuất ảnh mẫu thật: ưu tiên train, selection theo rule (ví dụ đại diện quantile hoặc class), mỗi dataset vài ảnh đủ minh họa. Nếu giấy phép không cho phân phối hoặc chưa chắc, chỉ xuất bảng ID/nguồn và hình tổng hợp không chứa ảnh; báo ảnh có thể xem local, không đưa vào Git/ZIP. Không tạo ảnh bằng AI hoặc tự vẽ rồi gọi là ảnh dataset.

## 5. EDA-04 — Kiểm tra chất lượng và tính nhất quán

Dùng đúng metadata/schema:
- Đếm ảnh thiếu, file lỗi/decode lỗi, sai dimension metadata, label ngoài ontology, annotation không parse được, bbox không hữu hạn/diện tích <=0/vượt biên; số ảnh âm hợp lệ không phải lỗi. Phân biệt kiểm tra toàn bộ và kiểm tra sample, không ngoại suy zero lỗi ra toàn dataset.
- Kiểm tra giao ID giữa split; group/track/prefix/recording theo quy tắc lịch sử. Với COCO dùng namespace source+image_id nếu cần; không dùng filename trần giữa datasets. Xác minh overlap train–dev–confirmation theo manifests. Không suy luận split độc lập tuyệt đối chỉ từ ID disjoint.
- Exact duplicate bằng hash nội dung/pixel khi có; lịch sử GTSRB track overlap=0 và decoded exact duplicate=0; CARLA loại 7 exact_redundant, 51 cross_split_near_duplicate trước đó. Phân biệt số nhóm, ảnh và cặp. Near duplicate chỉ là ứng viên; tái kiểm bounded/efficient nếu có dữ liệu (dHash theo mã đã dùng hoặc thuật toán định nghĩa rõ); tránh O(n²) toàn bộ corpus, không bắt buộc tính lại nếu đủ audit lịch sử. Không xóa gì.
- Xác minh số lượng và tỷ lệ coverage của từng nguồn; ghi discrepancy.csv gồm expected/observed/reason/status. Không sửa số cũ cho khớp số mới; giải thích khác biệt scope/phiên bản/thiếu file.

## 6. EDA-05 — Diễn giải khoa học, notebook và biểu đồ

Tạo `project3_ml/notebooks/dataset_eda.ipynb` (tên người dùng đọc được, tiếng Việt tự nhiên), notebook có:
1. Dataset, phạm vi và nguồn.
2. Phân bố lớp và phân chia tập.
3. Hình học, kích thước, mật độ, overlap.
4. Đặc trưng thị giác/so sánh ROI thật và mô phỏng.
5. Kiểm tra chất lượng.
6. Liên hệ EDA với mô hình và các phép thử đã có.
7. Kết luận, phạm vi đo và tái lập.

Notebook mặc định CPU, đọc số liệu đã công bố trong results/eda, tự dựng hoặc hiển thị biểu đồ và bảng, chạy từ clean checkout không cần dataset/checkpoint; ghi nhận rõ các mục BLOCKED. Full EDA raw là lệnh CLI riêng với data roots (chỉ đọc) và output riêng. Có thể chạy notebook chế độ raw opt-in bằng tham số rõ ràng nếu cần, mặc định không tải dữ liệu hoặc huấn luyện. Chạy notebook thật bằng nbclient/nbconvert hoặc harness phù hợp, lưu bản executed nếu nhỏ, ghi execution status. Không dùng output giả lập.

Viết mã phân tích có thể tái tạo (đề xuất project3_ml/eda/ và CLI `python -m project3_ml.eda ...`; cấu trúc khác được phép nếu phù hợp codebase). Dependency tối thiểu numpy, Pillow, matplotlib, pandas nếu đã có; torch CPU chỉ cần cho phép gán mẫu sử dụng source hiện hành. Không nâng/hạ dependencies của môi trường đang phục vụ sản phẩm. Nếu thiếu package, môi trường EDA riêng. Tránh dùng seaborn/theme làm biểu đồ giống dashboard; ưu tiên Matplotlib/vector, font rõ, nhãn đơn vị, không vẽ 3D. SVG + PNG 300–500 DPI, bản in trắng đen (hatch, marker, line style) có thể đọc, thêm bản màu nếu tiện cho slides. Dùng dữ liệu tổng hợp CSV/JSON làm nguồn duy nhất của plot. Không nội suy hay điền số thiếu. Không cần AI sinh hình.

Ưu tiên 8–12 hình có ích, có thể ghép panel:
- phân bố 43 lớp GTSRB;
- phân bố sáu lớp COCO (đã có, cập nhật thống nhất);
- phân bố Bosch raw/mapped và CARLA;
- phân bố lớp GTSDB;
- kích thước ảnh/ROI và bbox theo nguồn;
- CDF cạnh ngắn trước/sau letterbox;
- heatmap vị trí, mật độ và overlap;
- phân tầng FPN và so sánh gán mẫu;
- đặc trưng độ sáng/contrast/blur giữa ROI cùng nhiệm vụ;
- ảnh mẫu thật được phép sử dụng.
Không ép đủ số hình khi thiếu dữ liệu. Biểu đồ dự kiến phải ghi caption và source/denominator. Tạo bộ bảng phù hợp chèn Word và các ý chính cho 3–5 slide (không tạo Word/PPTX).

Phân tích liên hệ với thiết kế, tách rõ: (a) quan sát EDA; (b) cơ chế/giả thuyết khoa học; (c) kết quả thực nghiệm có sẵn; (d) giới hạn. Ví dụ:
- Mất cân bằng → macro metrics, Focal Loss hoặc Weighted Cross-Entropy đã dùng đúng nơi.
- Kích thước và cạnh ngắn → FPN P2–P5, lựa chọn độ phân giải, gán mẫu.
- Đối tượng gần nhau → xung đột vị trí lưới, ghép tối ưu/multi-positive; IoU alone không chứng minh collision.
- Đèn rất nhỏ → tile overlap, chuyên biệt detector và phân loại ROI.
- Biến thiên ảnh → augmentation; khác biệt thật/mô phỏng → phân tích theo domain.
Không khẳng định một phương pháp đã được áp dụng nếu không thấy trong source; không tuyên bố EDA chứng minh tác động nhân quả.

## 7. EDA-06 — Nghiệm thu và bàn giao

Cấu trúc đề xuất:
```
project3_ml/eda/                       # mã CLI, adapters, thống kê, plot
project3_ml/notebooks/dataset_eda.ipynb
results/eda/
  preflight/                          # inventory, scope, blocker
  statistics/                         # CSV/JSON tổng hợp, định nghĩa đơn vị
  figures/                            # SVG/PNG
  notebook/                           # receipt, executed notebook nếu nhỏ
  summary.json                        # trạng thái từng dataset × metric
  evidence_map.csv                    # metric, source, cohort, split, unit, n, method, status
  SHA256SUMS                          # kiểm tra tệp đã công bố
docs/EDA_REPORT.md                    # nội dung khoa học
docs/EDA_REPORT_INTEGRATION.md         # đề xuất heading/caption/bảng/slide
```
Các dữ liệu hàng-level lớn (sample manifest nếu nhạy cảm, per-box table, cache) lưu local trong runs/eda/, chỉ commit aggregate nhỏ. Chỉ thêm một README/link cho notebook mới, không sửa nội dung notebook cũ. Tệp evidence nội bộ có thể dùng ID, hash, tên file để truy vết; nội dung EDA_REPORT dùng tên khoa học, không đưa mã milestone/commit/SHA/log vào văn bản báo cáo. Nguồn dataset/giấy phép ghi đúng nhà phát hành; tài liệu tham khảo báo cáo chỉ bài báo, giáo trình và phương pháp liên quan. Không coi tài liệu nội bộ là tài liệu tham khảo học thuật.

Kiểm tra:
- Unit tests cho coordinate conversion (half-open, resize/padding), histogram/quantile, class counts, denominator, overlap per-image, missing/invalid data, deterministic sampling, mapping nhãn, empty splits, source ID namespace; phép gán mẫu đối chiếu trực tiếp hàm hiện có.
- Đối chiếu totals theo nguồn đã xác minh; kết quả cùng seed/input chạy lại cho cùng số liệu (không cần decode corpus hai lần; replay aggregation từ cache đã hash). Không xuất NaN/Infinity không rõ nghĩa; dùng null/NA và n=0.
- Kiểm tra tính nhất quán CSV ↔ JSON ↔ biểu đồ ↔ notebook ↔ văn bản; không lẫn ROI và box, train và validation, raw/mapped, annotation và pixel; không dùng AP cũ để gọi là kết quả EDA mới.
- Kiểm tra hiển thị biểu đồ và notebook, chữ không tràn, tiếng Việt đúng, mọi caption có n/đơn vị; xem bản grayscale.
- Chạy tests EDA thật, notebook mặc định thật; smoke import các module hiện có khi phù hợp. Kiểm tra git diff bảo toàn project1_api, project2_ui, frozen model source, notebook cũ, results lịch sử và toàn bộ checkpoint. Nếu checkpoint local có, verify hash năm trọng số theo freeze; nếu không có, ghi NOT_AVAILABLE, không restore/train chỉ vì EDA.
- Ghi TRAINING=NOT_RUN, không model inference. Không đổi split. Đếm PASS/PARTIAL/BLOCKED theo nguồn và từng nhóm thống kê. Không đặt gate phải có ảnh đầy đủ nếu thực tế thiếu; mục đích là đủ nội dung trung thực cho báo cáo môn học.

Trạng thái cuối:
- EDA_COMPLETE: cả năm nguồn có inventory và phân bố lớp, đủ annotation geometry của ba nguồn detection, đủ phân tích ảnh có coverage đã công bố, notebook chạy, số liệu/biểu đồ tái lập, mọi gate bảo toàn đạt.
- EDA_PARTIAL: hoàn thành các phần có căn cứ, thiếu annotation/pixel hoặc một metric quan trọng; liệt kê chính xác file/nguồn/máy cần để hoàn tất. Có thể dùng phần đã đo cho báo cáo nếu scope rõ.
- EDA_BLOCKED: không có dữ liệu xác minh đủ để tạo kết quả mới và không thể xuất notebook/summary đáng tin; vẫn bàn giao preflight và lý do. Không giả PASS.

Quy trình Git: fetch main, kiểm tra dirty worktree, bảo toàn công việc người dùng. Dùng nhánh/worktree cô lập nếu cần; lưu ý ignored datasets không tự đi theo worktree, truyền data root từ checkout gốc ở chế độ read-only. Không copy hàng chục GB chỉ để làm worktree. Khi gate code/data integrity đạt, commit phần EDA đã làm được (kể cả PARTIAL có nhãn rõ), tích hợp vào main không force-push; nếu main đã thay đổi, reconcile và kiểm lại. Không đụng CI/CD hoặc chờ quy trình không cần thiết. Xác minh local/remote commit và phạm vi diff. Không tự mở rộng task.

Tạo gói cục bộ `TrafficPerception_EDA_Report_Bundle.zip` ngoài repo (đề xuất cùng thư mục hai model/receipt bundle, hoặc đường dẫn do người dùng chỉ định), chứa README đọc trước, EDA_REPORT.md, EDA_REPORT_INTEGRATION.md, summary, evidence map, CSV/JSON aggregate, figures được phép chia sẻ, notebook và nguồn tạo hình/CLI cần thiết. Không chứa raw corpus, trọng số, local paths nhạy cảm, log lớn, ảnh không có quyền phân phối. Mục tiêu dưới 20 MB; nếu lớn hơn, ưu tiên SVG và nén ảnh hợp lệ, không bỏ dữ liệu quan trọng. Verify ZIP đọc được, file count/size, checksum. ZIP không cần commit GitHub vì các artifact nhỏ đã có trong repo.

Báo kết thúc: trạng thái, main commit, năm nguồn và coverage từng nhóm, số phép đo mới so audit cũ, 3–5 phát hiện chính có số liệu/mẫu số, danh sách blocker, test/notebook, TRAINING=NOT_RUN, đường dẫn ZIP chính xác và link EDA trên GitHub. Dừng tại `STOP_FOR_EDA_REVIEW`. Không bắt đầu viết Word/slides, không yêu cầu người dùng xác nhận từng bước nhỏ. Nếu còn thiếu một nguồn, tiếp tục các nguồn khác và ghi rõ cần chạy gì sau đó.
