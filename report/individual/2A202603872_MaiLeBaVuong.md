# Báo cáo cá nhân · Lab 17

## 1. Thông tin học viên

- Họ và tên: Mai Lê Bá Vương
- MSSV: `2A202603872`
- Lớp: `L3L4`
- Email: `26ai.vuongmlb@vinuni.edu.vn`
- Link repo bài nộp: https://github.com/bavuong2005/K5-L3L4-Track2-DAY17-MaiLeBaVuong-2A202603872-GPU-Platform
- Ngày học Day17 theo lịch lớp: `01/12/2026`
- Môi trường S1 và laptop S2: Windows 10 (AMD64, 20 logical CPUs), Python `3.11.9` (`.venv`), `NVIDIA GeForce RTX 3060 Laptop GPU` (`6144 MiB`, `sm_86`, Driver `595.79`), PyTorch `2.6.0+cu124`, CUDA `12.4`, cuDNN `9.1.0`.
- Nguồn S1: Số đo trên GPU thật tại máy cá nhân (`NVIDIA GeForce RTX 3060 Laptop GPU`), không dùng fixture dự phòng.

---

## 2. Tóm tắt cách làm

Bài lab đi qua đầy đủ 5 checkpoint (CP1–CP5), trong đó số đo thực tế của phần trước làm đầu vào trực tiếp cho phần sau:
- **CP1:** Khai báo MSSV trong [submission/student.txt](../../submission/student.txt), thiết lập `.venv` PyTorch CUDA 12.4 trên laptop, kiểm tra môi trường GPU ([results/env.json](../../results/env.json)) và CPU/spawn/IO ([results/local.json](../../results/local.json)), chuẩn bị dữ liệu `data/cifar10k.npz`.
- **CP2 (S1 — Một GPU):** Phân tích stack GPU, profile baseline phát hiện nút thắt `waiting for data` (20.8 ms/step) và `move+compute` (37.4 ms/step), sau đó tối ưu từng bước trong [lab/s1/pipeline.py](../../lab/s1/pipeline.py) qua 5 lượt (`channels_last_fp32`, `batch128`, `gpu_preproc`, `amp_fp16`, `amp_channels_last`), đưa throughput inference lên **23,283 img/s (7.20×)** và train lên **1,913 img/s (1.57×)** với độ khớp dự đoán 99.8%.
- **CP3–CP4 (S2 — Cụm worker CPU):** Ghi và commit dự đoán ban đầu trước khi đo (`aef54ad`), sửa lỗi `spawn` và `executors` (`85cdcdf`), đo matrix 12/12 ô và đường scaling Amdahl W1 ($s \approx 0.29$), sửa 2 lỗi sharding (`imbalance = 1.02×`, không mất/trùng kiện) và viết `policy_queue` đạt `p95_wait = 1.0 s` (`cost = 370.0` so với `15,765.6` của `policy_cpu`).
- **CP5 (S3 — Thiết kế Scale 100×):** Thiết kế hệ thống phân loại ảnh kiện hàng thời gian thực **LogiX-VN** mở rộng 100× lên 100 trạm (`10,000 req/s` peak) dẫn trực tiếp số đo S1 và S2, kèm 3 file Kubernetes manifests (Deployment, KEDA ScaledObject, Kueue ClusterQueue).

---

## 3. Kết quả và bằng chứng

### S1 — GPU
- Phân tích stack & tối ưu: [STACK.md](../../submission/s1/STACK.md), [OPTIMISE.md](../../submission/s1/OPTIMISE.md)
- Kết quả export: [results/s1.json](../../results/s1.json) (`source: bench_amp_fp16.json`, `X_gpu_img_s = 23,283.35`, `T_cold_s = 0.116 s`, `p95 = 4.70 ms`, `valid = true`)
- Profile & Raw benchmarks: [profile_baseline_summary.json](../../results/s1/profile_baseline_summary.json), [bench_baseline.json](../../results/s1/bench_baseline.json) (`fb0647e`), [bench_channels_last_fp32.json](../../results/s1/bench_channels_last_fp32.json) (`233ab24` — lượt không giúp ích, chậm hơn 2.3×–2.6× vì bật `channels_last` khi chưa có FP16), [bench_batch128.json](../../results/s1/bench_batch128.json) (`ff4e0ad`), [bench_gpu_preproc.json](../../results/s1/bench_gpu_preproc.json) (`dafbb81`), [bench_amp_fp16.json](../../results/s1/bench_amp_fp16.json) (`052b5c4` — được export), [bench_amp_channels_last.json](../../results/s1/bench_amp_channels_last.json) (`8ab6081`).

### S2 — Cụm worker
- Dự đoán ban đầu (commit `aef54ad` trước matrix): [predictions.yaml](../../submission/s2/predictions.yaml)
- Phân tích chi tiết: [FINDINGS.md](../../submission/s2/FINDINGS.md)
- Kết quả export & bằng chứng đo: [results/s2.json](../../results/s2.json), [matrix.json](../../results/s2/matrix.json), [scale_w1_processes.json](../../results/s2/scale_w1_processes.json), [shard.json](../../results/s2/shard.json), [autoscale_cpu_sim.json](../../results/s2/autoscale_cpu_sim.json), [autoscale_queue_sim.json](../../results/s2/autoscale_queue_sim.json).
- Code đã sửa: [demo_spawn.py](../../lab/s2/demo_spawn.py), [executors.py](../../lab/s2/executors.py) (`85cdcdf`), [shard.py](../../lab/s2/shard.py), [policy.py](../../lab/s2/policy.py) (`9be40cc`).

### S3 — Thiết kế scale
- Ứng dụng được chọn: **LogiX-VN Real-time Parcel Classification (100×)** — 100 trạm phân loại (`10,000 req/s` peak, SLO p95 `150 ms`).
- Thiết kế & số liệu kiểm tra: [design.yaml](../../submission/s3/design.yaml), [DESIGN.md](../../submission/s3/DESIGN.md) (trả lời đủ 8 câu hỏi).
- Manifests (3 file):
  - [01-resnet-infer-deployment.yaml](../../submission/s3/manifests/01-resnet-infer-deployment.yaml)
  - [02-resnet-infer-scaledobject.yaml](../../submission/s3/manifests/02-resnet-infer-scaledobject.yaml)
  - [03-gpu-kueue-quota.yaml](../../submission/s3/manifests/03-gpu-kueue-quota.yaml)

---

## 4. Quyết định kỹ thuật

1. **Chuyển tiền xử lý `uint8` lên GPU + AMP FP16 (`dafbb81`, `052b5c4`):** Thay vì tăng `num_workers` trên Windows (tốn overhead `spawn`), việc truyền trực tiếp `uint8 (32, 32, 3)` qua PCIe (nhỏ hơn 16× so với `float32 (3, 64, 64)`) và thực hiện `F.interpolate` + `normalize` trên GPU kết hợp FP16 đã đẩy inference từ `3,233` lên `23,283 img/s` (`7.20×`) mà giữ `agreement = 0.998`.
2. **Thiết kế `policy_queue` dựa trên backlog + cửa sổ ổn định (`9be40cc`):** Tính số worker từ `inflow_est = obs.running + obs.waiting / DECIDE_EVERY` chia cho `0.85 * obs.capacity` kết hợp cooldown theo `cold_s`, giảm chi phí trên seed cá nhân từ `15,765.6` xuống `370.0` (42.6×) và đạt `0.64×–0.91×` so với policy tham chiếu trên cả 6 public seeds.
3. **Con số chuẩn bị cho vấn đáp 2 phút:** `replicas_peak = 3` của tầng `resnet-infer` trong [design.yaml](../../submission/s3/design.yaml).
   - *Nguồn & công thức:* $\lceil \frac{10,000 \times 1.0}{5,000 \times 0.7} \rceil = \lceil 2.857 \rceil = 3$ pod (mỗi pod 1 GPU NVIDIA L4). Trong đó `5,000 img/s` được suy giảm bảo thủ từ mức microbenchmark `23,283 img/s` đo ở S1 (`results/s1.json`) để tính thêm gRPC overhead và dynamic batching.
   - *Tác động khi đổi đầu vào:* Nếu `peak_rps` tăng gấp đôi lên `20,000 req/s`, `replicas_peak` tăng lên $\lceil 20,000 / 3,500 \rceil = 6$ pod (khớp `maxReplicaCount: 6` trong KEDA ScaledObject); nếu `target_util` giảm từ `0.7` xuống `0.5` để tăng biên an toàn p95, `replicas_peak` tăng từ `3` lên `4` pod (tăng 33% chi phí GPU giờ cao điểm).

---

## 5. Khó khăn và cách xử lý

- **Lỗi cài `torch` trên Microsoft Store Python (`ModuleNotFoundError: No module named 'torch'` dù `pip` báo đã cài):** Do đường dẫn `LocalCache` của Store Python quá dài và gói cũ bị lỗi. Đã khắc phục bằng cách tạo `.venv` ngay trong repo và cài `torch 2.6.0+cu124` + `torchvision`, xác nhận `python run.py check env` nhận đúng RTX 3060 (`cuda_available: true`).
- **Tải `cifar-10-python.tar.gz` chậm từ `cs.toronto.edu`:** Dùng `curl.exe -L --progress-bar` tải trực tiếp vào `data\raw\cifar-10-python.tar.gz`, sau đó chạy `python run.py s1 data` kiểm tra MD5 và xuất `data/cifar10k.npz` (34.0 MB) thành công.
- **Lượt `channels_last_fp32` chậm hơn baseline 2.3×–2.6×:** Ghi nhận kết quả thực tế làm bài học về việc `channels_last` không giúp ích khi chưa dùng FP16 Tensor Cores, rồi revert trước khi đo `batch128`.

---

## 6. Tự đánh giá

- **Đối chiếu CP1–CP5 & Rubric:** Hoàn thành đủ 5/5 checkpoint (CP1–CP5), không vi phạm bất kỳ file nào trong `FROZEN.sha256`.
- **Kết quả tự kiểm (`status`, `s3 check`, `grade`):** S1 đạt `25/25`, S2 đạt `30/30`, S3 đạt `12/12` — tổng phần script công khai ước tính **67/67** (lưu ý: đây chỉ là ước tính phần script `D`, chưa bao gồm 33 điểm TA chấm nội dung + vấn đáp `J` và chạy seed ẩn).
- **Khai báo sử dụng công cụ AI:** Có sử dụng trợ lý AI (Antigravity / Gemini) để đọc tổng hợp yêu cầu repo, gợi ý gỡ lỗi môi trường `.venv` Windows, hỗ trợ triển khai code thử nghiệm `pipeline.py`, `executors.py`, `shard.py`, `policy_queue` và rà soát tính nhất quán công thức `design.yaml` / manifests. Mọi lệnh benchmark, số đo GPU/CPU và kết quả trong `results/` đều được chạy thật trên máy cá nhân và kiểm chứng lại bằng `run.py`.

---

## 7. Tài liệu tham khảo

- Tài liệu đề bài và hướng dẫn trong repo gốc [K5-L3L4-Track2-Day17-GPU-Platform](https://github.com/VinUni-AI20k/K5-L3L4-Track2-Day17-GPU-Platform) (`README.md`, `CHECKPOINTS.md`, `docs/s1-gpu.md`, `docs/s2-cluster.md`, `docs/s3-design.md`).
- PyTorch Documentation: Automatic Mixed Precision (`torch.amp`), `channels_last` Memory Format, và `torch.nn.functional.interpolate`.
- KEDA (`ScaledObject`) & Kubernetes Kueue (`ClusterQueue` / `LocalQueue`) documentation cho thiết kế manifests S3.
