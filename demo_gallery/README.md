# Thư viện mẫu trình diễn

46 mẫu development gồm 12 ảnh camera mô phỏng, 2 ảnh chụp thực tế, 19 minh họa biển báo, 9 minh họa cụm đèn (ba màu) và 4 video camera RGB. [Manifest](manifest.json) ghi ID, SHA-256, nguồn, quyền, nguồn gốc frame và nhãn thiết kế khi áp dụng. Minh họa biển/đèn là ảnh đầu vào do nhóm tạo theo hình học biển và đèn phổ biến, phân phối theo [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Nhãn minh họa ghi ý định tác giả. Ứng dụng vẫn gửi ảnh tới model thật, kể cả trường hợp dự đoán khác nhãn.

Ảnh/video là khung RGB từ MetaDrive 0.4.3, scene S01/S02/S03 seed development 53 và tuyến J01 (map seed 31, lịch development khác lượt nghiệm thu). Video lấy một ảnh mỗi 0,3 s sim rồi đóng MP4 20 FPS để phát. Các frame lặp là định dạng phát, không tạo vị trí/Hộp giả. Video J01 10,5 s ghi phần đầu của hành trình ở chế độ quan sát. [Mã tạo mẫu](../tools/build_product_gallery.py). Có thể chạy lại với thư mục output và frame mới nếu có MetaDrive, asset upstream và FFmpeg.

Quyền phần cảnh và artwork của nhóm theo CC BY 4.0. MetaDrive code theo Apache-2.0. Nguồn asset nhân vật và xe đạp trong cảnh hỗn hợp là **Nathan Animated 003**, Renderpeople, và **Old Bicycle**, Tidominer, theo CC BY 4.0. Giữ credit khi sử dụng lại media. Raw meshes, textures, asset packs upstream giữ điều kiện của từng nguồn và lấy trực tiếp từ upstream. Repo này phân phối ảnh render của cảnh, không kèm các raw asset đó. [MetaDrive](https://github.com/metadriverse/metadrive/blob/85e5dadc6c7436d324348f6e3d8f8e680c06b4db/LICENSE.txt) · [Asset provenance](../results/m0/asset_catalog.json).

Ảnh xe buýt Sài Gòn của Brian Dell là public domain. Bản sử dụng đã che bảng số và bỏ EXIF. [Nguồn ảnh xe buýt](https://commons.wikimedia.org/wiki/File:A_Saigon_bus.JPG).

Ảnh mô tô ban đêm của B.H. Dhiaeddine dùng CC BY-SA 4.0. Bản dùng trong demo đã giảm chiều dài cạnh và bỏ EXIF, giữ cùng giấy phép. [Nguồn ảnh mô tô](https://commons.wikimedia.org/wiki/File:Motorcycle_in_the_city.jpg) · [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).

Thư viện phục vụ demo và minh họa lỗi, tách khỏi COCO, Bosch, GTSRB và GTSDB. M2-F trả nhãn bus và motorcycle tương ứng trên CPU/CUDA, đồng thời trả thêm một detection traffic_sign ở ảnh mô tô. Video mẫu gồm bốn cảnh MetaDrive. [Response CPU](../results/product_demo/api-cpu.json) · [Response CUDA](../results/product_demo/api-cuda.json).
