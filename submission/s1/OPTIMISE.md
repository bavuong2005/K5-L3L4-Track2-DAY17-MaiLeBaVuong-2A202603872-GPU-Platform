# Nhật ký Tối ưu Pipeline GPU · S1

> Môi trường đo: `NVIDIA GeForce RTX 3060 Laptop GPU` (6144 MiB, `sm_86`, Driver `595.79`, CUDA `12.4`, PyTorch `2.6.0+cu124`).
> Bằng chứng: [profile_baseline_summary.json](../../results/s1/profile_baseline_summary.json), [bench_baseline.json](../../results/s1/bench_baseline.json), các `bench_*.json` trong `results/s1/` và lượt export [results/s1.json](../../results/s1.json).

## 1. Chẩn đoán nút thắt từ Baseline (Trước khi sửa)

Chạy `python run.py s1 profile --tag baseline` và `python run.py s1 bench --tag baseline`:
- **Profile median mỗi step (58.2 ms tổng):**
  - `waiting for data`: **20.8 ms/step (~35.7%)** — `enumerate(DataLoader)#_SingleProcessDataLoaderIter._next_data` chiếm tới 708.7 ms / 35 calls vì `NUM_WORKERS = 0`, ảnh 32×32 được giải nén và resize lên 64×64 bằng `PIL.Image.resize` + `ToTensor` + `Normalize` tuần tự trên 1 luồng CPU.
  - `move+compute`: **37.4 ms/step (~64.3%)** — `BATCH_SIZE = 16` quá nhỏ trên RTX 3060 6GB (GPU bị under-utilized, overhead launch kernel cao), tính toán ở FP32 chưa tận dụng Tensor Cores, đồng bộ CPU–GPU mỗi step do `loss.item()`, và chưa dùng `pin_memory` / `non_blocking`.
- **Số đo Baseline (`bench_baseline.json`):**
  - Train: **1,218.4 img/s** (epoch `8.2s`, `loss_tail_mean = 1.9252`)
  - Infer: **3,233.2 img/s** (`p50 = 2.14 ms`, `p95 = 3.94 ms`, `cold = 0.1s`, `agreement = 1.000`)

---

## 2. Bảng tổng hợp các lượt tối ưu

| Tag | Commit | Train (img/s) | Speed-up Train | Loss tail | Infer (img/s) | Speed-up Infer | Infer p95 (ms) | Cold (s) | Agreement |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `baseline` | `fb0647e` | 1,218.4 | 1.00× | 1.9252 | 3,233.2 | 1.00× | 3.94 | 0.10 | 1.000 ✓ |
| `channels_last_fp32` | `233ab24` | 533.0 | 0.44× | 1.9408 | 1,223.2 | 0.38× | 12.91 | 0.30 | 1.000 ✓ |
| `batch128` | `ff4e0ad` | 1,467.9 | 1.20× | 1.7303 | 1,941.5 | 0.60× | 16.16 | 0.40 | 1.000 ✓ |
| `gpu_preproc` | `dafbb81` | 1,595.0 | 1.31× | 1.7601 | 11,547.7 | 3.57× | 10.24 | 0.30 | 0.998 ✓ |
| **`amp_fp16` (Export)** | `052b5c4` | **1,913.1** | **1.57×** | **1.7448** | **23,283.3** | **7.20×** | **4.70** | **0.12** | **0.998 ✓** |
| `amp_channels_last` | `8ab6081` | 1,826.7 | 1.50× | 1.7845 | 15,219.1 | 4.71× | 8.64 | 0.20 | 0.999 ✓ |

---

## 3. Phân tích chi tiết từng lượt

### Lượt 1: `channels_last_fp32` *(Thay đổi KHÔNG giúp ích)*
- **Nút thắt thấy:** Kỳ vọng đổi layout bộ nhớ sang NHWC (`channels_last`) giúp tăng hiệu quả convolution trên GPU.
- **Đổi gì:** Chỉ bật `memory_format=torch.channels_last` cho model và input trong `train_one_epoch`, `prepare_for_inference`, `infer_step` (vẫn giữ FP32 và `BATCH_SIZE = 16`).
- **Số trước / sau:**
  - Train: `1,218.4` → **`533.0 img/s`** (**chậm hơn 2.29×**).
  - Infer: `3,233.2` → **`1,223.2 img/s`** (**chậm hơn 2.64×**), `p95` tăng từ `3.94 ms` lên `12.91 ms`.
- **Vì sao không giúp ích:** `channels_last` chủ yếu mang lại lợi thế khi kết hợp với **FP16 Tensor Cores**. Khi chạy FP32 với batch rất nhỏ (16), GPU không dùng Tensor Cores, trong khi mỗi batch phải chịu thêm overhead chuyển đổi layout `x.to(memory_format=torch.channels_last)` từ NCHW sang NHWC và đường chạy cuDNN NHWC ở FP32 kém hiệu quả hơn. → **Revert ở lượt tiếp theo.**

### Lượt 2: `batch128`
- **Nút thắt thấy:** Từ baseline profile, `BATCH_SIZE = 16` khiến mỗi epoch cần 625 step, overhead phóng kernel và đồng bộ trên GPU lớn trong khi VRAM 6 GB gần như bỏ trống.
- **Đổi gì:** Revert `channels_last`, tăng `BATCH_SIZE = 128`, `INFER_BATCH = 128`.
- **Số trước / sau:**
  - Train: `1,218.4` → **`1,467.9 img/s`** (`1.20×`), `loss_tail_mean` giảm từ `1.9252` xuống `1.7303`.
  - Infer: `3,233.2` → **`1,941.5 img/s`** (`0.60×`), `p95` tăng lên `16.16 ms`.
- **Vì sao:** Train nhanh hơn nhờ giảm số step (625 → 79 step) nên giảm overhead launch kernel và optimizer step. Tuy nhiên inference lại tụt tốc vì `DataLoader` vẫn chạy `PIL.Image.resize` tuần tự trên 1 CPU thread (`NUM_WORKERS = 0`): phải gom đủ 128 ảnh PIL trên CPU rồi mới gửi sang GPU khiến nút thắt chuyển hẳn sang tiền xử lý CPU.

### Lượt 3: `gpu_preproc`
- **Nút thắt thấy:** Tiền xử lý `PIL.Image.resize((64, 64))` + `ToTensor()` + `Normalize()` trên 1 luồng CPU và truyền tensor `float32 (B, 3, 64, 64)` qua PCIe là nút thắt lớn nhất ở lượt `batch128`; ngoài ra vòng lặp train gọi `loss.item()` mỗi step gây đồng bộ CPU–GPU.
- **Đổi gì:** `Dataset` trả thẳng tensor `uint8 (32, 32, 3)` (giảm **16×** dung lượng truyền qua PCIe so với `float32 64×64`), bật `pin_memory=True` và `non_blocking=True`, thực hiện `permute` + `F.interpolate(..., size=(64, 64), mode="bilinear", antialias=True)` + `normalize` song song trên GPU, dùng `opt.zero_grad(set_to_none=True)` và gom `loss.detach()` rồi mới `.item()` cuối epoch.
- **Số trước / sau:**
  - Train: `1,467.9` → **`1,595.0 img/s`** (`1.31×` baseline).
  - Infer: `1,941.5` → **`11,547.7 img/s`** (**tăng 5.95× so với lượt 2, 3.57× so với baseline**), `p95` giảm từ `16.16 ms` xuống `10.24 ms`, `agreement = 0.998`.
- **Vì sao:** Xóa bỏ hoàn toàn nút thắt PIL đơn luồng trên CPU và giảm băng thông PCIe, đưa nút thắt trở về compute trên GPU.

### Lượt 4: `amp_fp16` *(Lượt tốt nhất — được export ra `results/s1.json`)*
- **Nút thắt thấy:** Sau khi giải phóng tiền xử lý CPU ở lượt 3, GPU tính ResNet-18 ở FP32 chưa tận dụng Tensor Cores của RTX 3060 (`sm_86`).
- **Đổi gì:** Bật Mixed Precision `torch.amp.autocast("cuda", dtype=torch.float16)` + `GradScaler` cho train; chuyển model và input sang `half()` (FP16) cho inference.
- **Số trước / sau:**
  - Train: `1,595.0` → **`1,913.1 img/s`** (**`1.57×` baseline**, epoch còn `5.2s`, `loss_tail = 1.7448`).
  - Infer: `11,547.7` → **`23,283.3 img/s`** (**`7.20×` baseline**), `p50 = 4.09 ms`, `p95 = 4.70 ms`, `cold = 0.12s`, `agreement = 0.998`.
- **Vì sao:** Kích hoạt Tensor Cores FP16 trên kiến trúc Ampere (`sm_86`) giúp giảm băng thông VRAM và tăng gấp đôi thông lượng tính toán convolution mà vẫn giữ độ khớp dự đoán 99.8% (≥ 98%).

### Lượt 5: `amp_channels_last`
- **Nút thắt thấy:** Kiểm chứng xem bật lại `channels_last` + `cudnn.benchmark = True` **sau khi đã có FP16** có giúp nhanh thêm so với `amp_fp16` không.
- **Đổi gì:** Thêm `memory_format=torch.channels_last` cho model/input và `torch.backends.cudnn.benchmark = True` trên nền `amp_fp16`.
- **Số trước / sau:**
  - Train: `1,913.1` → **`1,826.7 img/s`** (`1.50×` baseline).
  - Infer: `23,283.3` → **`15,219.1 img/s`** (`4.71×` baseline), `p95 = 8.64 ms`, `cold = 0.20s`.
- **Vì sao:** Dù nhanh hơn rất nhiều so với `channels_last_fp32`, nhưng với kích thước ảnh nhỏ (`64×64`) và thời gian chạy ngắn (1 epoch / 16 batch test), chi phí `cudnn.benchmark` tự dò thuật toán + chuyển đổi `x.to(memory_format=torch.channels_last)` trên mỗi batch vẫn lớn hơn phần lợi ích kernel NHWC. Vì vậy giữ **`amp_fp16`** làm phiên bản tốt nhất để export sang `results/s1.json`.

---

## 4. Tự kiểm tra & Kết nối sang S2/S3

- **Nếu chỉ sửa 1 thứ duy nhất:** Chọn chuyển tiền xử lý lên GPU + `uint8` PCIe (`gpu_preproc`) hoặc kết hợp `amp_fp16`, vì profile baseline chỉ ra rõ 35.7% thời gian chết ở DataLoader CPU và khi tăng batch lên 128 thì CPU PIL trở thành nút thắt tuyệt đối.
- **Đánh đổi Throughput vs p95 latency:** Khi tăng batch từ `16` lên `128`, throughput inference tăng 7.20× (`3,233` → `23,283 img/s`), còn `p95` tăng nhẹ từ `3.94 ms` lên `4.70 ms` — vẫn thấp hơn rất nhiều so với SLO `200 ms`, nên batch `128` là lựa chọn tối ưu cho dịch vụ ở S3.
- **Cold start (`T_cold_s`):** **`0.116 s`** (gồm thời gian nạp weights từ CPU sang GPU, chuyển `half()`, và chạy batch đầu tiên khởi tạo CUDA context/cuDNN).
