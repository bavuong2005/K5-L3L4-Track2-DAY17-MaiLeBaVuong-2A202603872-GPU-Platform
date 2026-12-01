# Stack GPU · S1

> Bằng chứng môi trường: [results/env.json](../../results/env.json)

## 1. Chuỗi Stack từ Phần cứng đến Framework trên máy hiện tại

```text
[Phần cứng GPU]        NVIDIA GeForce RTX 3060 Laptop GPU (Kiến trúc Ampere · 6144 MiB VRAM · Compute Capability 8.6 / sm_86)
        │
        ▼
[Hệ điều hành]         Windows 10 (AMD64 · 20 logical CPUs)
        │
        ▼
[GPU Driver]           NVIDIA Driver 595.79 (kernel-mode driver + CUDA Driver API libcuda)
        │
        ▼
[CUDA Runtime]         CUDA 12.4 (đóng gói cùng wheel PyTorch cu124)
        │
        ▼
[Thư viện Deep Learning] cuDNN 9.1.0 (mã phiên bản 90100)
        │
        ▼
[Framework & Runtime]  PyTorch 2.6.0+cu124 · Python 3.11.9 (cuda_available = True)
```

## 2. Trả lời hai câu hỏi về tương thích Stack

### Câu 1: Một wheel PyTorch build cho CUDA mới hơn mức driver hỗ trợ sẽ báo lỗi gì, và lỗi đó nằm ở tầng nào?

- **Lỗi xảy ra:** Khi PyTorch khởi tạo CUDA (ví dụ chuyển tensor lên GPU hoặc gọi kernel CUDA), chương trình sẽ báo lỗi **`RuntimeError: The NVIDIA driver on your system is too old (found version ...). Please update your GPU driver...`** (tương ứng mã lỗi CUDA `cudaErrorInsufficientDriver` — mã 35). Ngoài ra `torch.cuda.is_available()` có thể trả về `False` kèm cảnh báo driver không đủ mới.
- **Tầng xảy ra lỗi:** Nằm ở **giao tiếp giữa tầng CUDA Runtime (user-space, đi kèm wheel PyTorch) và tầng NVIDIA Driver (kernel-space / CUDA Driver API)**. Vì mỗi phiên bản CUDA Runtime yêu cầu một phiên bản NVIDIA Driver tối thiểu để gọi các API mức thấp; driver cũ hơn không hiểu/không hỗ trợ các lời gọi từ CUDA Runtime mới hơn.

### Câu 2: Một image chỉ build cho `sm_90` chạy trên GPU của bạn sẽ ra sao?

- **Đối chiếu với máy này:** GPU của tôi là **NVIDIA GeForce RTX 3060 Laptop GPU** (kiến trúc Ampere, Compute Capability **`8.6` / `sm_86`**). Trong khi đó `sm_90` là kiến trúc **Hopper (Compute Capability 9.0, ví dụ H100)**.
- **Kết quả khi chạy:** Chương trình sẽ **lỗi ngay khi phóng kernel CUDA** với thông báo **`RuntimeError: CUDA error: no kernel image is available for execution on the device`** (mã lỗi `cudaErrorNoKernelImageForDevice` — mã 209), thường kèm cảnh báo của PyTorch rằng GPU hiện tại có capability `sm_86` không nằm trong danh sách kiến trúc mà bản build hỗ trợ (`sm_90`).
- **Lý do:** Mã máy GPU (SASS) và mã trung gian PTX biên dịch riêng cho `sm_90` có thể dùng các tập lệnh phần cứng chỉ có từ kiến trúc Hopper trở lên, nên **không tương thích ngược** với GPU có compute capability thấp hơn (`8.6 < 9.0`), và driver cũng không thể JIT-compile `compute_90` xuống chạy trên `sm_86`.
