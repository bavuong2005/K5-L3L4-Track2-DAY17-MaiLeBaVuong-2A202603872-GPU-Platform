# Phân tích Kết quả Cụm Worker · S2

> Bằng chứng: [predictions.yaml](predictions.yaml) (commit `aef54ad` trước khi đo), [matrix.json](../../results/s2/matrix.json), [scale_w1_processes.json](../../results/s2/scale_w1_processes.json), [shard.json](../../results/s2/shard.json), [autoscale_cpu_sim.json](../../results/s2/autoscale_cpu_sim.json), [autoscale_queue_sim.json](../../results/s2/autoscale_queue_sim.json) và [results/s2.json](../../results/s2.json).

---

## 1. Dự đoán vs. Số đo Matrix (`n_workers = 8`)

| Workload | Mode | Dự đoán | Đo thực tế | Thời gian (s) | Nhận xét |
|---|---|---:|---:|---:|---|
| **W1** (Python thuần) | `sequential` | 1.0× | 1.00× | 1.78 | Mốc cơ sở |
| **W1** | `threads` | 1.0× | **0.62×** | 2.85 | Chậm hơn dự đoán (GIL contention) |
| **W1** | `processes` | 6.0× | **1.96×** | 0.91 | Thấp hơn nhiều so với dự đoán (chi phí `spawn` Windows) |
| **W1** | `async` | 1.0× | **0.61×** | 2.92 | Chậm hơn dự đoán (vẫn vướng GIL khi chạy trong executor) |
| **W2** (`sha256` 160 MB) | `sequential` | 1.0× | 1.00× | 1.85 | Mốc cơ sở |
| **W2** | `threads` | 5.5× | **8.82×** | 0.21 | Nhanh hơn dự đoán (`hashlib` nhả GIL hoàn toàn, CPU 20 luồng) |
| **W2** | `processes` | 5.0× | **2.83×** | 0.66 | Thấp hơn dự đoán (chi phí khởi tạo 8 process `spawn`) |
| **W2** | `async` | 1.0× | **1.09×** | 1.70 | Khớp dự đoán (~1×) |
| **W3** (IO 60 ms) | `sequential` | 1.0× | 1.00× | 7.10 | Mốc cơ sở |
| **W3** | `threads` | 7.5× | **8.13×** | 0.87 | Khớp xu hướng (tốt nhất cho IO nhẹ) |
| **W3** | `processes` | 6.5× | **5.48×** | 1.30 | Khớp xu hướng (chậm hơn threads ~0.43s do khởi động `spawn`) |
| **W3** | `async` | 7.8× | **7.65×** | 0.93 | Rất sát dự đoán |

### Giải thích các ô đoán sai
1. **W1 `threads` (đoán 1.0×, đo 0.62×) và `async` (đoán 1.0×, đo 0.61×):** Không những không nhanh hơn mà còn **chậm hơn 1.6×** so với tuần tự. Nguyên nhân là 8 thread tranh chấp GIL liên tục trên CPU nhiều core (context switching + lock contention), khiến tổng thời gian tăng mạnh thay vì đứng yên ở 1.0×.
2. **W1 `processes` (đoán 6.0×, đo 1.96×) và W2 `processes` (đoán 5.0×, đo 2.83×):** Dự đoán đánh giá thấp chi phí khởi tạo `spawn` trên Windows. Dưới `spawn`, mỗi process con phải khởi động một tiến trình Python mới, import lại module và unpickle task, mất khoảng ~0.45–0.50s cố định. Với workload chỉ kéo dài ~1.8s, phần overhead khởi tạo + IPC chiếm hơn một nửa thời gian chạy thực tế.
3. **W2 `threads` (đoán 5.5×, đo 8.82×):** Thư viện `hashlib.sha256` viết bằng C nhả GIL hoàn toàn và không tốn chi phí tạo process hay copy bộ nhớ IPC; trên CPU laptop 20 luồng có turbo boost và L2/L3 cache lớn, 8 thread đạt speed-up ~8.82× (vượt mức tuyến tính 8× do dao động nhịp xung nhịp giữa lần chạy đơn luồng và đa luồng).

---

## 2. Đường cong Scaling W1 & Định luật Amdahl

Số đo từ `python run.py s2 scale --w w1 --mode processes --ns 1,2,4,8`:

| `n` (processes) | Thời gian (s) | Speed-up $S(n)$ | Hiệu suất $S(n)/n$ | $s$ ước lượng từng điểm |
|---:|---:|---:|---:|---:|
| 1 | 1.84 | 1.00× | 100% | — |
| 2 | 1.09 | 1.69× | 84% | 0.183 |
| 4 | 0.80 | 2.32× | 58% | 0.241 |
| 8 | 0.81 | 2.29× | 29% | 0.356 |

- Fit định luật Amdahl $S(n) = \frac{1}{s + (1 - s)/n}$ theo bình phương tối thiểu cho các điểm $n \in \{1, 2, 4, 8\}$ thu được **$s \approx 0.29$** (khoảng **29%** thời gian không song song hóa được).
- **Ý nghĩa:** Với $s \approx 0.29$, giới hạn lý thuyết của Amdahl là $1/s \approx 3.45\times$. Thực tế ở $n = 8$, tốc độ chững lại ở `2.29×` (thậm chí nhỉnh hơn `0.80s` của $n = 4$ một chút là `0.81s`, hiệu suất rớt xuống 29%) vì chi phí tạo process `spawn` trên Windows tăng theo số lượng process $n$, tạo thành phần overhead phi tuyến làm thêm worker sau `n = 4` không còn hiệu quả cho batch nhỏ 1.8s.

---

## 3. Chia dữ liệu (`shard.py`)

Starter có 2 lỗi riêng biệt đã được sửa trong [lab/s2/shard.py](../../lab/s2/shard.py):
1. **Hash không ổn định giữa process:** `hash(key)` bị ngẫu nhiên hóa theo `PYTHONHASHSEED` ở mỗi process `spawn`, gây mất kiện và trùng kiện → thay bằng `zlib.crc32(key.encode("utf-8")) % n`.
2. **Lệch tải theo khóa kho:** `parcel_id.split("-")[0]` chỉ băm theo mã kho (ví dụ `"HCM"` chiếm tỷ trọng lớn) → đổi sang băm toàn bộ `parcel_id`.

Kết quả sau sửa (`results/s2/shard.json`): **6,000/6,000 kiện xử lý đúng 1 lần**, `duplicates = 0`, `missing = 0`, phân bổ giữa 4 rank là `1535 / 1474 / 1464 / 1527` (**`imbalance = 1.02×` ≤ 1.25×**).

---

## 4. So sánh Policy Autoscaling: `policy_cpu` vs. `policy_queue`

Mô phỏng cùng điều kiện: `seed = 1590` (từ MSSV `2A202603872`), `cold_s = 0.116 s` (từ `results/s1.json`), SLO chờ `2.0 s`, công thức chi phí $\text{cost} = \text{worker\_seconds} + 0.2 \times \text{late\_task\_seconds}$:

| Chỉ số | `policy_cpu` (HPA theo CPU) | `policy_queue` (tự viết) | Chênh lệch |
|---|---:|---:|---|
| `p95_wait_s` | **109.0 s** | **1.0 s** | Giảm 109× (đạt SLO ≤ 2s) |
| `slo_violation_rate` | **92.7%** | **0.0%** | Không vi phạm SLO |
| `worker_seconds` | 191.0 | 370.0 | +179 worker-s |
| `late_task_seconds` | 77,873.0 | 0.0 | Xóa sạch độ trễ vượt SLO |
| **Tổng `cost`** | **15,765.6** | **370.0** | **Rẻ hơn 42.6×** |
| `scale_changes` | 0 | 8 | Chủ động scale theo tải |

- **Vì sao `policy_cpu` thất bại hoàn toàn:** Worker trong mô phỏng là **IO-bound**, kể cả khi bận 100% công suất (`8 tasks/s`) thì CPU chỉ đạt tối đa **15%** (`CPU_PER_BUSY = 0.15`), thấp hơn nhiều so với ngưỡng mục tiêu `target = 60%`. Do đó `policy_cpu` giữ nguyên `1` worker suốt cả phiên (`scale_changes = 0`), để hàng đợi phình lên tới 902 task và `p95_wait_s = 109.0 s`.
- **Cách `policy_queue` hoạt động:** Tính nhu cầu worker từ tổng việc đang xử lý và tốc độ xả hàng đợi trong 1 chu kỳ quyết định `inflow_est = obs.running + obs.waiting / DECIDE_EVERY` chia cho `0.85 * obs.capacity`, cộng thêm cửa sổ ổn định (`cooldown = max(15, min(cold_s, 30))`) khi scale-down để tránh tắt worker quá sớm rồi phải chịu lại `cold_s`. Trên bộ public seeds (với `cold_s = 10s` và `40s`), `policy_queue` đạt tỷ lệ chi phí `0.64× – 0.91×` so với policy tham chiếu (đều `≤ 1.25×`).
