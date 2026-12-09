# Thư viện mẫu trình diễn

44 mẫu development: 12 ảnh camera, 19 minh họa biển báo, 9 minh họa cụm đèn (ba màu), 4 video camera RGB. [Manifest](manifest.json) ghi ID, SHA-256, nguồn, quyền, nguồn gốc frame và nhãn thiết kế khi áp dụng. Minh họa biển/đèn là ảnh đầu vào do nhóm tạo theo hình học biển và đèn phổ biến, phân phối theo [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Nhãn minh họa ghi ý định tác giả. Ứng dụng vẫn gửi ảnh tới model thật, kể cả trường hợp dự đoán khác nhãn.

Ảnh/video là khung RGB từ MetaDrive 0.4.3, scene S01/S02/S03 seed development 53 và tuyến J01 (map seed 31, lịch development khác lượt nghiệm thu). Video lấy một ảnh mỗi 0,3 s sim rồi đóng MP4 20 FPS để phát. Các frame lặp là định dạng phát, không tạo vị trí/Hộp giả. Video J01 10,5 s ghi phần đầu của hành trình ở chế độ quan sát. [Mã tạo mẫu](../tools/build_product_gallery.py). Có thể chạy lại với thư mục output và frame mới nếu có MetaDrive, asset upstream và FFmpeg.

Quyền phần cảnh và artwork của nhóm theo CC BY 4.0. MetaDrive code theo Apache-2.0. Nguồn asset nhân vật và xe đạp trong cảnh hỗn hợp là **Nathan Animated 003**, Renderpeople, và **Old Bicycle**, Tidominer, theo CC BY 4.0. Giữ credit khi sử dụng lại media. Raw meshes, textures, asset packs upstream giữ điều kiện của từng nguồn và lấy trực tiếp từ upstream. Repo này phân phối ảnh render của cảnh, không kèm các raw asset đó. [MetaDrive](https://github.com/metadriverse/metadrive/blob/85e5dadc6c7436d324348f6e3d8f8e680c06b4db/LICENSE.txt) · [Asset provenance](../results/m0/asset_catalog.json).

Các file này phục vụ demo và minh họa lỗi. Dữ liệu benchmark COCO, Bosch, GTSRB và GTSDB không có trong thư viện. Video tình huống xe buýt và xe máy chưa có; hai lớp vẫn nằm trong nhận dạng tổng quát M2-F.
