# Thiết kế Scale 100× · LogiX-VN Real-time Parcel Classification

> File kiểm tra số liệu tự động: [design.yaml](design.yaml) · Manifests: [manifests/](manifests/)
> Dẫn chứng đo thực tế: [results/s1.json](../../results/s1.json) (`X_gpu_img_s = 23,283.35`, `T_cold_s = 0.116 s`), [results/s2.json](../../results/s2.json) (`queue_policy_p95_wait_s = 1.0 s`, `cpu_policy_p95_wait_s = 109.0 s`).

---

## 1. Ứng dụng và Tải (Load & SLO)

- **Người dùng & Luồng 1 request:** Các trạm phân loại kiện hàng tự động của LogiX-VN. Khi một kiện hàng đi qua băng chuyền, 2 camera chụp ảnh crop `32×32` `uint8` (được nén nhẹ) và gửi về hệ thống qua gRPC:
  1. `ingest-gateway` nhận ảnh, kiểm tra hợp lệ, gán `parcel_id` và đẩy vào hàng đợi gRPC batching.
  2. `resnet-infer` gom dynamic batch (tối đa 128 ảnh hoặc chờ tối đa 10 ms), chuyển `uint8` lên GPU, resize `64×64` + normalize + suy luận ResNet-18 FP16.
  3. `routing-postproc` áp dụng luật định tuyến (tuyến đường, mã kho) và gửi tín hiệu kích hoạt cần gạt phân loại.
- **Giả định tải (100× từ 1 trạm lên 100 trạm):**
  - 1 trạm băng chuyền: 50 kiện/s × 2 góc camera = `100 img/s` ở giờ cao điểm.
  - 100 trạm toàn quốc: **$\lambda_{\text{peak}} = 10,000\text{ req/s}$**.
  - **Peak-to-average = 4×** ($\lambda_{\text{avg}} = 2,500\text{ req/s}$, tăng vọt 4× vào khung giờ flash sale 11.11/12.12).
  - **SLO p95 = 150 ms:** Băng chuyền chạy 2 m/s, khoảng cách từ camera tới cần gạt là 0.5 m → tổng thời gian tối đa là 250 ms; trừ 100 ms cho mạng LAN + cơ khí cần gạt, hệ thống AI còn ngân sách p95 = 150 ms.
  - *Kịch bản nếu giả định sai:* Nếu tải tăng gấp 2× (`20,000 req/s`), KEDA có thể mở rộng tối đa lên 6 replica L4 (`maxReplicaCount: 6` đủ phục vụ 21,000 req/s ở 70% util).

---

## 2. Nút thắt ở đâu và Bằng chứng từ S1 & S2

| Tầng | Bản chất | Bằng chứng từ S1 / S2 |
|---|---|---|
| `ingest-gateway` | **IO-bound** | Từ S2 (`W3`): `threads` đạt **8.13×** và `async` đạt **7.65×** trên `n = 8`, không bị nghẽn CPU → dùng async event loop (`uvicorn`/gRPC async) thay vì spawn nhiều process. |
| `resnet-infer` | **GPU-bound** | Từ S1 (`bench_amp_fp16.json`): sau khi chuyển `resize + normalize` lên GPU với `uint8` PCIe và bật FP16, 1 GPU RTX 3060 đạt **23,283 img/s** (`7.20×` baseline, `p95 = 4.70 ms`, `T_cold = 0.116 s`). Nếu để tiền xử lý PIL trên CPU (như `batch128` ở S1), throughput rớt chỉ còn `1,941 img/s`. |
| `routing-postproc` | **CPU-bound** | Từ S2 (`W1` + Amdahl `scale_w1_processes.json`): Python thuần bị GIL chặn (`threads = 0.62×`), còn `processes` đạt $s \approx 0.29$ với hiệu suất rớt từ `58%` (`n=4`) xuống `29%` (`n=8`). Do đó mỗi pod chỉ đặt **4 worker processes** (4 vCPU) và scale ngang theo pod thay vì tăng quá nhiều process trên 1 pod. |

---

## 3. Sizing (Replicas, Little's Law & Cold-Start Headroom)

Công thức:
$$\text{replicas}_{\text{peak}} = \left\lceil \frac{\lambda \cdot \text{share}}{X \cdot \rho} \right\rceil, \qquad L = \lambda W$$

| Tầng | $\lambda \cdot \text{share}$ | $X$ (req/s/pod) | $\rho$ | `replicas_peak` | `replicas_min` | $W$ (s) | $L = \lambda W$ | $T_{\text{cold}}$ (s) | Headroom $\lambda \cdot T_{\text{cold}}$ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `ingest-gateway` | 10,000 | 2,000 | 0.7 | **8** | 2 | 0.015 | **150** | 5 | 50,000 req |
| `resnet-infer` | 10,000 | 5,000* | 0.7 | **3** | 2 | 0.020 | **200** | 25** | 250,000 req |
| `routing-postproc` | 10,000 | 2,500 | 0.7 | **6** | 2 | 0.010 | **100** | 6 | 60,000 req |

- *\*Tại sao chọn $X = 5,000\text{ img/s}$ cho `resnet-infer` dù S1 đo được `23,283 img/s`?* Microbenchmark S1 đọc dữ liệu cục bộ từ RAM; trong production có thêm gRPC serialization, mạng, và dynamic batching thường phát batch ở kích thước 32–64 để giữ `W = 20 ms`. Mức bảo thủ `5,000 img/s` (~21.5% microbenchmark) đảm bảo dư địa p95 latency.
- *\*\*$T_{\text{cold}} = 25\text{ s}$ ở Kubernetes:* Gồm khởi động container + PyTorch/CUDA init (~24.9 s) + thời gian nạp weights & warmup batch đầu tiên đo được ở S1 (`0.116 s`). Nhờ giữ `replicas_min = 2` (đủ phục vụ tới `10,000 img/s` ở 100% tải), hệ thống hấp thụ được đợt tăng tải trong 25 s chờ pod thứ 3 lên Ready mà không vi phạm SLO.
- Tổng độ trễ dự kiến p95 qua 3 tầng: `15 + 20 + 10 = 45 ms` (còn dư hơn 100 ms so với SLO `150 ms` cho biến động mạng và queue wait).

---

## 4. Kiến trúc & Tín hiệu Autoscale

```mermaid
flowchart LR
  CAM["100 Trạm Camera<br/>(10,000 req/s peak)"] --> LB["L4/gRPC Load Balancer"]
  LB --> GW["ingest-gateway<br/>Deployment · IO-bound<br/>2→8 pods · scale: concurrency"]
  GW --> Q["Redis / gRPC Batch Queue<br/>(shard theo parcel_id · CRC32)"]
  Q --> INF["resnet-infer<br/>Deployment · GPU L4<br/>2→3(max 6) pods · scale: queue_depth (KEDA)"]
  INF --> RT["routing-postproc<br/>Deployment · CPU (4 proc/pod)<br/>2→6 pods · scale: cpu"]
  RT --> DIV["Cần gạt phân loại & Kafka Log"]
```

- **Vì sao KHÔNG scale `resnet-infer` và `ingest-gateway` theo CPU:** Kết quả S2 chứng minh với workload IO/GPU-bound, CPU pod chỉ quanh ~15% ngay cả khi hàng đợi phình tới 902 task khiến `policy_cpu` có `p95_wait = 109.0 s` (cost `15,765.6`), trong khi `policy_queue` giữ `p95_wait = 1.0 s` (cost `370.0`, rẻ hơn 42.6×). Do đó `resnet-infer` dùng **KEDA ScaledObject theo `queue_depth`** kèm `cooldownPeriod: 120s` để tránh scale-down vội rồi trả lại 25s cold start.

---

## 5. Lựa chọn GPU, Chia sẻ & Quota (Kueue)

- **Loại & số lượng GPU:** **NVIDIA L4 (24 GB VRAM, Ada Lovelace)**, 1 GPU/replica, tối thiểu 2 GPU (HA qua 2 AZ), peak 3 GPU (tối đa 6 GPU nếu burst 2×).
- **Cơ chế chia sẻ:** Chọn **Dedicated (1 GPU nguyên vẹn / pod)**. ResNet-18 FP16 rất nhẹ về VRAM (< 1 GB) nhưng ở mức 5,000 img/s/pod ta cần p95 latency ổn định tuyệt đối (< 20 ms) không bị nhiễu *noisy neighbor* như Time-Slicing hay MPS; đồng thời L4 không hỗ trợ MIG phần cứng như A100/H100.
- **Dùng chung nhiều team & Kueue:** Cụm có 6 GPU L4 dùng chung giữa **Team Production Serving** (ClusterQueue ưu tiên cao, đảm bảo 4 GPU, có quyền preempt) và **Team Training/Retrain hàng đêm** (dùng phần GPU nhàn rỗi ngoài giờ cao điểm — từ 22:00 đến 06:00 khi serving chỉ dùng 2 GPU — tự động nhường lại khi serving cần scale-up). Xem [03-gpu-kueue-quota.yaml](manifests/03-gpu-kueue-quota.yaml).

---

## 6. Manifests (Tầng quan trọng nhất: `resnet-infer`)

Đặt trong [submission/s3/manifests/](manifests/):
1. [01-resnet-infer-deployment.yaml](manifests/01-resnet-infer-deployment.yaml): `Deployment` + `Service` cho `resnet-infer`, yêu cầu `nvidia.com/gpu: 1` (số nguyên), có `startupProbe` và `readinessProbe` gọi `/readyz` (chỉ trả HTTP 200 sau khi nạp xong weights FP16 và chạy warmup 1 batch).
2. [02-resnet-infer-scaledobject.yaml](manifests/02-resnet-infer-scaledobject.yaml): KEDA `ScaledObject` scale theo `infer_queue_depth`, `minReplicaCount: 2`, `maxReplicaCount: 6`, `cooldownPeriod: 120`.
3. [03-gpu-kueue-quota.yaml](manifests/03-gpu-kueue-quota.yaml): Cấu hình Kueue `ClusterQueue` và `LocalQueue` phân chia quota L4 giữa serving và batch training.

---

## 7. Khi nó hỏng (3 Failure Modes đặc thù của LogiX-VN)

1. **Đột biến tải 3× trong 25 s cold start của pod GPU mới:**
   - *Phát hiện:* `infer_queue_depth > 2500` hoặc `infer_p95_latency_ms > 100 ms` liên tục 10 s.
   - *Phản ứng:* KEDA kích hoạt scale-up ngay theo `queue_depth`; đồng thời nếu `queue_wait > 80 ms`, `ingest-gateway` bật cơ chế *graceful degradation* chuyển các kiện hàng ưu tiên thấp sang định tuyến bằng mã vạch tại trạm thay vì để tràn SLO làm kẹt băng chuyền.
2. **Camera tại 1 trạm bị mờ/nhiễu hoặc gửi frame `uint8` lỗi định dạng:**
   - *Phát hiện:* `infer_decode_error_rate > 1%` theo nhãn `station_id` hoặc `mean_top1_confidence < 0.75` trong cửa sổ 1 phút.
   - *Phản ứng:* `ingest-gateway` cô lập `station_id` lỗi (không cho làm vỡ tensor batch của các trạm khác), bắn cảnh báo kỹ thuật trạm và đẩy kiện hàng không nhận diện được sang máng kiểm tra thủ công.
3. **1 node GPU gặp lỗi phần cứng (CUDA Xid / ECC) hoặc giảm xung do quá nhiệt:**
   - *Phát hiện:* `DCGM_FI_DEV_XID_ERRORS > 0`, cảnh báo thermal throttling, hoặc `p95` riêng của pod đó cao gấp > 2× median các pod còn lại.
   - *Phản ứng:* `/readyz` đánh fail để ngắt lưu lượng vào pod lỗi trong vòng 2 s, Kubernetes tự động cordon/drain node, và các replica còn lại gánh tải nhờ biên dự phòng `replicas_min = 2` / `target_util = 0.7`.

---

## 8. Chi phí & Phương án rẻ hơn

- **Chi phí phương án chọn (NVIDIA L4 on-demand @ \$0.70/GPU-giờ):**
  - Mức tối thiểu (`2 GPU × 24h`): **48 GPU-giờ/ngày** = **\$33.60/ngày**.
  - Mức peak cả ngày (`3 GPU × 24h`): **72 GPU-giờ/ngày** = **\$50.40/ngày**.
  - Thực tế vận hành (4h peak dùng 3 GPU + 20h thường dùng 2 GPU = 52 GPU-giờ/ngày = \$36.40 GPU + ~\$24 CPU/mạng = **~\$60.40/ngày**).
  - Sản lượng trung bình ngày: $2,500\text{ req/s} \times 86,400\text{ s} = 216,000,000\text{ req/ngày}$ (`216,000` nghìn req).
  - **Chi phí trên 1,000 requests:** $\$60.40 / 216,000 \approx$ **\$0.00028 / 1,000 requests** (chỉ tính riêng GPU là \$0.00017 / 1,000 requests).
- **Phương án rẻ hơn & Đánh đổi:**
  - *Phương án:* Dùng **NVIDIA T4 Spot/Preemptible** (~\$0.15/GPU-giờ, rẻ hơn ~78% so với L4 on-demand) hoặc chạy **ONNX Runtime / TensorRT INT8** trực tiếp trên edge GPU nhỏ (Jetson Orin) đặt tại từng cụm trạm, kết hợp 1 replica on-demand dự phòng trên cloud.
  - *Cái giá phải trả:* Với Spot GPU, cloud có thể thu hồi node báo trước chỉ 30 s — nếu thu hồi trùng giờ flash sale sẽ gây tăng `p95` trong 25 s cold start pod thay thế; còn với INT8/edge, phải đầu tư chi phí quản trị đội thiết bị phân tán (OTA model update, giám sát phần cứng tại 100 trạm) và kiểm thử độ suy giảm accuracy (< 2% theo yêu cầu agreement).
