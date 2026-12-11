# Phân tích khám phá dữ liệu TrafficPerception

## Phạm vi

Phân tích hồi cứu mô tả dữ liệu dùng trong đồ án nhận dạng giao thông. GTSRB và CARLA là tập phân loại ROI. GTSDB, COCO và Bosch cung cấp ảnh toàn cảnh và annotation hộp. MetaDrive là nguồn đánh giá tích hợp riêng gồm 90 ảnh từ chín lượt mô phỏng. Quan sát thống kê được đối chiếu với quyết định thiết kế và thí nghiệm trước đây. Chúng không xác lập tác động nhân quả.

| Nguồn | Cohort chính | Phạm vi phép đo |
|---|---|---|
| GTSRB Final | Train 31.379, validation 7.830, official test 12.630 ROI | Split theo track trên phần train của nhà phát hành. Annotation ROI đối chiếu với manifest khóa. Pixel đọc từ các ZIP gốc. |
| GTSDB FullIJCNN2013 | Train 480 ảnh/678 box, dev 120/174, confirmation 35/37 | Thu hồi annotation từ ground truth đã xác minh và quy tắc nhóm 10 ảnh đã khóa. Confirmation là phần tách riêng từ official test. Pixel cục bộ chỉ có một phần. |
| COCO 2017 | Tập cuối 29.400 train, 1.000 dev, 600 confirmation | Audit lịch sử của tập cuối. Phép đo hình học và pixel dùng 153 dev và 162 confirmation lịch sử từ val2017, lọc về sáu lớp giao thông. |
| Bosch Small Traffic Lights | Tập cuối 2.070 train, 732 dev | Audit nhãn của tập cuối. Phép đo hình học và pixel dùng 500 train, 100 dev và 84 confirmation lịch sử, ghi riêng với tập cuối. YAML nhà phát hành dùng kiểm kê nhãn gốc. |
| CARLA Traffic Light | Raw 18.201 ROI. Sau lọc trùng 12.786 train, 2.396 validation và 2.961 test | Manifest sau lọc khớp biên bản, phân tích pixel trên ROI nguồn. Split theo prefix collection; mức độc lập theo route và thời gian chưa được xác nhận. |

Các nguồn dữ liệu và điều kiện sử dụng được lập chỉ mục trong [registry dataset](../datasets/README.md). Các hình chia sẻ là hình thống kê. Tập test và confirmation chỉ được mô tả theo phạm vi đã khóa.

## Phân bố nhãn

GTSRB train có 43 lớp; lớp nhỏ nhất có 180 ROI và lớp lớn nhất có 1.800 ROI (10 lần). Các thực nghiệm phân loại trước đây dùng macro F1 để thể hiện đóng góp của từng lớp. CNN cơ sở đạt macro F1 validation trung bình 87,66% qua ba seed, cùng kiến trúc với augmentation đạt 90,47% và CNN phần dư đạt 98,04%. Các kết quả này đã có trước phân tích.

Biên bản COCO ghi 141.726 box person trong 204.517 box train (69,3%). Tập 12.000 ảnh giữ lại có tỷ trọng person 44.178/89.158 (49,6%). So sánh cùng ontology cho thấy phân bố thay đổi khi mở rộng tập. Tập 12.000 ảnh nằm trong tập 29.400 và được đếm một lần. Trong detector, Binary Focal BCE giảm trọng số các ví dụ dễ; khi báo cáo vẫn cần macro AP và kết quả theo lớp.

Bosch tập cuối có 305 box vàng trong 7.060 box train và 75 trong 1.537 box dev. Mẫu số chỉ theo ba màu trực tiếp là 5.681 train và 1.237 dev. LightCNN ánh xạ duy nhất red, yellow, green nguyên trạng thành ba màu có thể dùng và các nhãn còn lại, gồm off và mũi tên, vào unknown. Weighted Cross-Entropy được dùng cho LightCNN cuối. Biên bản ghi 23.019 mục huấn luyện, trong đó 6.870 ROI detector khớp GT trước khi lặp, 281 ROI detector vàng được lặp trong mã và 714 hard negative. Manifest để kiểm đếm ROI độc nhất và tách chính xác crop GT, jitter và CARLA retention cần lấy từ môi trường huấn luyện.

## Hình học và gán mẫu

Tọa độ hộp chuẩn hóa theo half-open xyxy. Với GTSDB, biên phải và dưới của nhãn nguồn được cộng một. Kích thước, diện tích, cạnh ngắn, tâm và IoU được tính trên hộp hợp lệ trong mỗi ảnh; crowd và nhãn ngoài ontology ghi riêng. IoU được tổng hợp thành max-neighbor mỗi box hoặc cờ có overlap mỗi ảnh.

Letterbox gọi hàm hình học của TPNet với khung 960×576 cho COCO, 1280×768 cho GTSDB và 640×640 cho Bosch. Bosch có hai phép tính khác nhau: đưa toàn khung qua letterbox và áp dụng quy tắc tile 640 px chồng lấp 25% vào tập lịch sử. Số hàng tile bao gồm các lần lặp theo nhãn hoặc kích thước; số vật thể duy nhất được tính theo ảnh và chỉ số box gốc. Tile mô tả trước augmentation.

| Cohort | Box hợp lệ | Cạnh ngắn <4 px | <8 px | <16 px | Ảnh có IoU ≥0,5 |
|---|---:|---:|---:|---:|---:|
| GTSDB train | 678 | 0 | 0 | 0 | 1/480 |
| COCO dev lịch sử | 847 | 4 | 30 | 144 | 7/153 |
| Bosch train lịch sử | 1.293 | 628 | 1.089 | 1.262 | 0/500 |

Ba cột cạnh ngắn đo sau letterbox toàn khung; cột IoU đo hộp gốc. 1.089/1.293 box Bosch dưới 8 px (84,2%) làm rõ bài toán mật độ tín hiệu theo stride P2. Áp dụng quy tắc tile lịch sử lên 500 ảnh này cho 2.066 cửa sổ riêng biệt và 3.762 hàng tile sau lặp. Có 1.288/1.293 box xuất hiện trong nhiều cửa sổ hợp lệ. Phép đo này giải thích vì sao cần theo dõi box duy nhất riêng với số lần xuất hiện qua tile.

T1 chọn tầng theo căn bậc hai diện tích; T2 chuyển về tầng mịn hơn nếu cạnh ngắn dưới hai stride. Cả hai dùng một tâm lưới. T3 tìm ghép coverage-first và thêm tối đa ba điểm dương; bộ đếm collision ở T3 ghi tranh chấp ứng viên đầu tiên trước ghép. Một box có cạnh ngắn dưới hai stride vẫn có thể nhận điểm dương. Độ phủ gán mẫu dùng mẫu số GT hợp lệ, và IoU không được dùng để suy ra tranh chấp ô.

Trong các tập đã đo, T2 và T3 lần lượt gán 677 và 678 trên 678 GT GTSDB, 844 và 847 trên 847 GT COCO dev lịch sử, 1.292 và 1.293 trên 1.293 GT Bosch train lịch sử. Bosch vẫn có 1.089 hộp dưới hai stride khi dùng toàn khung. Độ phủ gần bão hòa cùng tỷ lệ vật thể đèn nhỏ cao cho thấy hai chỉ số bổ sung nhau: một chỉ số theo dõi việc cấp ô dương, chỉ số kia mô tả độ phân giải trung gian.

Thử nghiệm lịch sử có cùng 4.000 train và 1.000 dev ở 640×384 ghi macro AP50 T0–T3 lần lượt 8,927%, 22,785%, 23,572%, 26,706% cho seed 42. Qua ba seed, T0 và T3 đạt 9,450 ± 0,454 và 27,361 ± 0,576 điểm phần trăm. Độ phủ gán mẫu đo ở đây có khung và cohort riêng. Các đại lượng này trả lời hai câu hỏi khác nhau.

## Đặc trưng thị giác và kiểm tra chất lượng

Mẫu pixel chọn seed 42 bằng xếp hạng hash, phân bổ theo tỷ lệ lớp cho ROI và theo nhóm cho Bosch. Mẫu số dùng số thực sự giải mã được; ở GTSDB phép chọn giới hạn trong các file nguồn còn trên máy. Đặc trưng gồm RGB [0,1] theo pixel và theo ảnh, luma proxy Y, độ lệch chuẩn Y, pixel Y<0,05 hoặc Y>0,95, và phương sai Laplacian sau bilinear (ảnh toàn cảnh 160×90, ROI biển 64×64, ROI đèn 32×64). SD dùng mẫu số n và quantile nội suy tuyến tính. Việc so ROI Bosch với CARLA dùng cùng preprocessing blur; thành phần lớp và cách crop vẫn khác nhau. Blur là chỉ số phụ thuộc nội dung và resolution.

Trung vị của luma trung bình mỗi crop là 0,216 ở 1.293 crop GT Bosch train lịch sử và 0,328 ở 2.000 ROI CARLA train. Trung vị phương sai Laplacian lần lượt khoảng 0,00014 và 0,00391. Đối chiếu lớp tương ứng trong bảng pixel giúp đánh giá vai trò của thành phần nhãn. Tính khác nhau về độ sáng và texture là chỉ dấu để kiểm tra domain gap; cần thử nghiệm riêng để nối với lỗi từng màu trong hệ thống.

Kiểm tra chất lượng ghi ID, nhóm, kích thước, giải mã và hash pixel chính xác trên mẫu. Hash manifest cùng audit lịch sử xác nhận phạm vi của annotation; chỉ các ảnh thực sự đọc mới được tính vào kiểm tra pixel. CARLA có 7 mẫu dư trùng chính xác và 51 ứng viên gần trùng xuyên split đã loại theo audit trước. GTSRB kiểm tra tách track và đối chiếu lịch sử kiểm tra pixel, không ngoại suy kết quả mẫu mới cho toàn tập.

## Khả năng tái lập

[Notebook EDA](../project3_ml/notebooks/dataset_eda.ipynb) đọc các bảng đã công bố. [Inventory](../results/eda/preflight/inventory.csv) và [evidence map](../results/eda/evidence_map.csv) nêu phạm vi và nguồn từng phép đo. [Danh sách phần thiếu](../results/eda/preflight/discrepancy.csv) ghi các file cần lấy từ máy huấn luyện để mở rộng phân tích.
