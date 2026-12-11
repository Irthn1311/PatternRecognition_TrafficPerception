# Deploy TrafficPerception lên AWS EC2

Docker Compose chạy hai container trên một EC2 Linux x86_64. Caddy phục vụ Recognition Studio và chuyển request API qua cùng địa chỉ web. FastAPI chạy M2-F FP32 với một worker để các frame thuộc cùng phiên có thể dùng chung trạng thái tracking. Bản demo online hỗ trợ ảnh, video và bản ghi RGB từ MetaDrive.

## 1. Chuẩn bị EC2

- Cài [Docker Engine và Compose](https://docs.docker.com/engine/install/ubuntu/) nếu máy dùng Ubuntu. Compose cần từ 2.30 trở lên để dùng trường `gpus`.
- Nếu chạy GPU, cài [driver NVIDIA cho EC2](https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/install-nvidia-driver.html) tương thích CUDA 12.8 và [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html). Dưới đây là lệnh kiểm tra khi đã cấu hình toolkit cho Docker.
- Cài Git, Python 3.10 trở lên và `curl` trên EC2. Node.js và môi trường inference được cài trong image.
- Trong security group, mở TCP `80` cho demo qua IP và thêm TCP `443` nếu dùng HTTPS. Giới hạn SSH `22` theo IP quản trị. API `8000` chỉ dùng trong mạng Docker.

```bash
docker compose version
nvidia-smi
docker run --rm --gpus all ubuntu:22.04 nvidia-smi
```

## 2. Lấy code và chuyển model

Sau khi đẩy các thay đổi deploy lên GitHub, clone repo trên EC2. Helper kiểm tra các commit khóa model, vì vậy dùng clone có đầy đủ lịch sử.

```bash
git clone https://github.com/Irthn1311/PatternRecognition_TrafficPerception.git
cd PatternRecognition_TrafficPerception
mkdir -p ~/traffic-bundles
```

Chạy `scp` từ máy đang giữ hai ZIP. Thay đường dẫn key, user SSH và IP bằng thông tin EC2 của bạn.

```bash
scp -i /path/to/key.pem TrafficPerception_M2F_Model_Bundle.zip TrafficPerception_M2F_Training_Receipts_Bundle.zip ubuntu@EC2_PUBLIC_IP:~/traffic-bundles/
```

Tại thư mục repo trên EC2, khôi phục hai ZIP bằng helper có sẵn. Helper đối chiếu SHA-256 và lịch sử model trước khi ghi file. Khi thành công, nó báo `Verified 49 payloads and 5 checkpoints.` Hai ZIP được Git bỏ qua và Compose mount thư mục checkpoint chỉ đọc.

```bash
python3 -m project1_api.restore_m2f ~/traffic-bundles --receipt runs/product_demo/ec2-bundle-restore.json
```

## 3. Mở link demo

```bash
cp -n .env.example .env
```

Giữ `SITE_ADDRESS=:80` để mở `http://EC2_PUBLIC_IP`. Nếu dùng domain, trỏ bản ghi `A` về IP public EC2 và đặt `SITE_ADDRESS=demo.example.com` trong `.env`. Caddy tự cấp và gia hạn chứng chỉ khi DNS và cổng web đã hoạt động. Dùng HTTPS khi chia sẻ link để có kết nối mã hóa và hỗ trợ chức năng sao chép JSON trong trình duyệt.

GPU là cấu hình mặc định. Nếu EC2 dùng CPU, thêm dòng sau vào `.env` rồi dùng cùng các lệnh Compose bên dưới. CPU chạy cùng checkpoint và có thể mất lâu hơn khi xử lý video.

```dotenv
COMPOSE_FILE=docker-compose.yml:deploy/ec2/compose.cpu.yml
```

```bash
docker compose up -d --build --wait --wait-timeout 180
docker compose ps
```

Kiểm tra trên chính địa chỉ sẽ gửi cho người xem. Đổi `DEMO_URL` sang `https://demo.example.com` khi dùng domain.

```bash
DEMO_URL='http://EC2_PUBLIC_IP'
curl -fsS "$DEMO_URL/ready"
curl -fsS "$DEMO_URL/models"
curl -fsS -F 'file=@demo_gallery/scene-j01-017.jpg' "$DEMO_URL/analyze/image"
```

`/ready` trả `200` khi cả ba mục `sign`, `light` và `full_frame` đã nạp. `/models` cho biết thiết bị thực tế và hash checkpoint. Mở **Mô phỏng** để phân tích một bản ghi RGB, hoặc **Ảnh toàn cảnh** để thử với ảnh của bạn.

## Cập nhật và xem log

Sau khi cập nhật GitHub, chạy từ repo trên EC2.

```bash
git pull --ff-only
docker compose up -d --build --wait --wait-timeout 180
docker compose ps
```

Nếu API chưa sẵn sàng, kiểm tra log và registry trực tiếp trong container.

```bash
docker compose logs --tail=100 api web
docker compose exec api python -c 'from urllib.request import urlopen; print(urlopen("http://127.0.0.1:8000/models").read().decode())'
```

`docker compose stop` dừng demo và giữ container, checkpoint và dữ liệu chứng chỉ. Bật lại bằng `docker compose up -d --wait`.
