# LAB 22 · Báo cáo: engine + quant nào cho Trợ lý Vận hành trên máy của tôi?

- Sinh viên: Dương Thanh Bình (MSSV: 2A202603531)
- Máy: Intel Core i5-12450HX, 12 GB RAM, NVIDIA GeForce RTX 3050 6GB Laptop GPU
- Engine + phiên bản: llama.cpp b13070 (CUDA 12.4, llama-server)
- Model: Qwen3-1.7B (`--tier 8gb` vì máy có 12 GB RAM < 16 GB của đề; nạp toàn bộ 28 layer lên 6 GB VRAM)
- Ngày đo: 08/12/2026

## Khuyến nghị

Dùng `llama-server` (b13070, CUDA 12.4) với **Qwen3-1.7B-Q4_K_M**, `-np 1` (`-c 4096`), prompt theo bố cục A (đặt khối system + 18 tool cố định ở đầu, giờ và câu hỏi ở cuối). Ở SLO TTFT p95 ≤ 2.0 s và ITL ≤ 100 ms, `-np 1` cho knee cao nhất là **1.9** req/s (`-np 2`: 1.6, `-np 4`: 1.2), tại đó p95 TTFT đạt 1.61 s, ITL p50 là 15 ms và goodput đạt 1.614 req/s. Q4_K_M qua đủ cả hai cửa gate (mean KLD 0.0184, top-1 90.59 %, tiếng Việt 21/30 câu) mà tốc độ decode đạt 119.9 t/s, nhanh hơn Q8_0 (78.5 t/s) gần 53 % và nhẹ VRAM hơn nên chọn bản này.

| | Giá trị | Lấy từ |
|---|---|---|
| Bản quant khuyến nghị | Qwen3-1.7B-Q4_K_M | `results/quant.json` |
| Số slot (-np) | 1 | `results/sweep.json` |
| Knee dưới SLO (req/s) | 1.9 | `results/sweep.json` |
| SLO đã ghi trước khi đo | TTFT p95 ≤ 2.0 s · ITL ≤ 100 ms | |

## 1 · KV calculator

Với GQA chuẩn: `bytes/token = 2 × layers × kv_heads × head_dim × bytes_per_element`. Tính ở KV f16 (2 byte): Qwen3-0.6B và 1.7B là 114.688 B/token (28 × 8 × 128, tức 448.0 MiB ở `-c 4096`); 4B và 8B là 147.456 B/token (36 × 8 × 128, 576.0 MiB); 14B là 163.840 B/token (40 × 8 × 128, 640.0 MiB).

Đối chiếu với `llama-server` chạy Qwen3-1.7B-Q4_K_M ở `-c 4096`: f16 tính 448.00 MiB / server báo 448.0 MiB; KV q8_0 tính 238.00 / server báo 238.0 MiB; KV q4_0 tính 126.00 / server báo 126.0 MiB. Cả ba đều lệch 0.00 % vì Qwen3 dùng full attention ở mọi layer, không có sliding window hay trạng thái cố định kiểu hybrid/MLA.

## 2 · Thứ tự prompt

Dự đoán trước khi đo: đặt giờ ở đầu prompt (B) làm mất prefix cache ~3k token nên TTFT sẽ chậm hơn A khoảng 20–40 lần, nhưng bật `--cache-reuse 256` sẽ dịch KV cache và kéo B nhanh trở lại gần bằng A.

Đo thực tế 20 lượt mỗi biến thể, `-np 1`: TTFT trung vị của A là **24** ms (`cache_n` 2990, chỉ tính lại `prompt_n` 42 token); B (reuse 0) là **754** ms (`cache_n` 14, `prompt_n` 3018); B (reuse 256) là **701** ms (`cache_n` vẫn 14, `prompt_n` 3018). B chậm hơn A khoảng 31 lần, nhưng nửa sau dự đoán của tôi đã sai: `--cache-reuse 256` không cứu được B. Lý do là vòng lặp reuse trong `llama-server` chỉ bỏ qua token cũ dư trong cache để dịch vị trí chứ không bỏ qua token mới đã đổi trong prompt, nên 1 token giờ thay đổi ở đầu đã chặn khớp toàn bộ đoạn sau. Khi chạy thử `--trim-demo` (cắt bỏ đoạn ghi chú ở đầu prompt thay vì đổi token), reuse 256 mới có tác dụng: `cache_n` tăng từ 3 lên 3002 token và TTFT giảm từ 723 ms xuống 127 ms.

![TTFT theo lượt](../results/prompt_order.svg)

## 3 · Quant ladder và gate

Ngưỡng ghi trong `submission/gate.json` trước khi đo: mean KLD ≤ 0.10, trùng token đầu ≥ 85 %, điểm tiếng Việt tụt không quá 7 điểm % (tối đa 2/30 câu) so với bản tham chiếu.

| Bản | GiB | tg128 (t/s) | pp512 (t/s) | mean KLD | top-1 % | VN /30 | Gate |
|---|---|---|---|---|---|---|---|
| Qwen3-1.7B-Q4_K_M | 1.03 | 119.9 ± 0.4 | 5497 ± 357 | 0.0184 | 90.59 | 21 (70.0 %) | qua |
| Qwen3-1.7B-Q8_0 | 1.71 | 78.5 ± 0.3 | 5634 ± 344 | 0.0019 | 97.35 | 22 (73.3 %) | qua |
| Qwen3-1.7B-BF16 | 3.21 | 43.8 ± 0.0 | 2801 ± 20 | 0.0000 | 100.00 | 20 (66.7 %) | qua |

Đo `llama-bench` lặp 5 lần trên RTX 3050: từ Q8_0 xuống Q4_K_M, tốc độ decode tăng rõ từ 78.5 lên 119.9 t/s (+52.7 %) do decode bị nghẽn băng thông đọc VRAM, còn prefill giữ nguyên quanh 5497–5634 t/s (chênh lệch nằm trong độ lệch chuẩn ±350 t/s vì prefill nghẽn ở tính toán). Riêng BF16 prefill chỉ đạt 2801 t/s vì trên GPU RTX 3050 các kernel lượng tử hoá int4/int8 tận dụng phần cứng tốt hơn BF16. Cả Q4_K_M và Q8_0 đều qua gate; bộ 30 câu tiếng Việt khá nhỏ nên mức chênh 20–22 câu nằm trong sai số 1–2 câu. Tôi chọn Q4_K_M cho bước tiếp theo vì qua đủ gate mà decode nhanh hơn hẳn.

![Quant ladder](../results/quant.svg)

## 4 · Knee

Bắn tải open-loop Poisson (`seed 22` giữ cùng một chuỗi đến cho mọi mức, 20 request mỗi mức, warm-up đủ mọi slot để prefix chung `cache_n = 2986` nằm sẵn trong từng slot, cố định `n_predict = 32` với `ignore_eos`, `-c = 4096 × np`):

| Rate (req/s) | `-np 1` p95 TTFT (s) | `-np 2` p95 TTFT (s) | `-np 4` p95 TTFT (s) |
|---|---|---|---|
| 0.8 | 1.09 (ITL 16 ms) | 0.69 (ITL 19 ms) | 0.50 (ITL 21 ms) |
| 1.2 | 1.16 (ITL 15 ms) | 0.83 (ITL 19 ms) | **0.65** (ITL 23 ms) |
| 1.6 | 1.32 (ITL 15 ms) | **0.88** (ITL 19 ms) | 2.21 (ITL 35 ms) |
| 1.9 | **1.61** (ITL 15 ms) | 2.95 (ITL 29 ms) | 3.57 (ITL 27 ms, chờ dài ra) |
| 2.2 | 2.18 (ITL 15 ms) | 3.63 (ITL 28 ms) | 5.17 (ITL 42 ms, chờ dài ra) |
| 2.6 | 2.88 (chờ dài ra) | 2.23 (ITL 24 ms) | – |
| 3.0 | 3.67 (chờ dài ra) | 3.39 (chờ dài ra) | – |

Knee dưới SLO (p95 TTFT ≤ 2.0 s, hàng chờ không dài ra): `-np 1` đạt **1.9** req/s (goodput 1.614 req/s), `-np 2` đạt **1.6** req/s (goodput tại knee 1.514 req/s), `-np 4` đạt **1.2** req/s (goodput 1.139 req/s). Lúc thử thăm dò thêm `-np 8`, ngay mức 1.294 req/s thì ITL p50 đã vọt lên 149 ms, vượt ngưỡng SLO 100 ms.

Ở tải nhẹ 0.8–1.2 req/s, mở thêm slot giúp giảm p95 TTFT (1.09 → 0.69 → 0.50 s) nhờ request đến sau không phải chờ request trước decode xong hết mới vào được. Đổi lại, thêm slot làm tốn thêm VRAM cho KV cache (448 MiB mỗi slot) và kéo mỗi bước sinh chữ chậm hơn: 1 request chạy lẻ tăng từ 0.38 s (`-np 1`) lên 0.48 s (`-np 2`) và 0.77 s (`-np 4`), ITL p50 cũng tăng từ 15–16 ms lên 19–29 ms và 21–42 ms. Vì bản 1.7B đã có sẵn prefix cache xử lý 1 request rất nhanh (0.38 s), khi tải tăng lên 1.9 req/s thì chạy tuần tự `-np 1` thoát việc nhanh hơn ghép batch. Ở `-np 2` mức 2.6 req/s p95 giảm xuống 2.23 s so với 3.63 s ở mức 2.2: đây là răng cưa ngẫu nhiên của 20 request, nhưng cả hai đều đã vỡ SLO 2.0 s.

![Knee](../results/sweep.svg)

## Giới hạn

Model dùng để đo là Qwen3-1.7B chứ không phải 8B của đề (do máy chỉ có 12 GB RAM nhưng có GPU 6 GB VRAM, chọn 1.7B để cả Q4_K_M, Q8_0 và BF16 đều nằm trọn trên VRAM, không bị tràn sang RAM/ổ cứng làm hỏng số đo); nếu chạy 8B mỗi request mất nhiều thời gian hơn nên knee sẽ thấp hơn và thứ tự các mức `-np` có thể khác. Mỗi mức rate chỉ bắn 20 request nên p95 là giá trị thứ 19, dễ bị răng cưa khi rơi vào cụm đến sát nhau. Toàn bộ lượt sweep đang dùng prefix chung đã warm-up sẵn (`cache_n = 2986`); nếu mỗi request có prefix riêng (`--prefix unique`) thì phải prefill lại ~3k token mỗi lượt, knee sẽ tụt mạnh. Tập văn bản đo KLD chỉ có 8 chunk × 512 token và bài test tiếng Việt chỉ có 30 câu (lệch 1 câu đã là 3.33 %), chưa đo cửa 2 (needle ở context dài 16k/32k). Ngoài ra trên laptop Windows 11, hệ điều hành chiếm sẵn một phần VRAM và GPU nóng dần khi quét liên tiếp cũng có thể làm các lượt đo cuối giảm nhẹ xung nhịp.
