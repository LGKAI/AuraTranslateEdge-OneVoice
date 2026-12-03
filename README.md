# AuraTranslate Edge - OneVoice

OneVoice AI Challenge 2026

**AuraTranslate Edge** là thiết bị phiên dịch giọng nói hai chiều (Speech-to-Speech Edge Translation Appliance) hoạt động **100% offline, NPU-native** trên nền tảng phần cứng **Qualcomm Hexagon HTP v73** (Trọng tâm Phase 3: **HSPTEK AIBOX 8550 / SoC Qualcomm QCS8550**). 

Hệ thống kết nối chuỗi xử lý đầu cuối trực tiếp: **VAD năng lượng thích ứng (`hybrid`) → ASR (Zipformer-150M / SenseVoice-Small) → Lọc nhiễu ASR & Phục hồi dấu câu (`punct_vi` / `punct_ko`) → MT (Định tuyến NLLB-600M / NLLB-3.3B theo chiều) → Chuẩn hoá chữ lai (`hybrid_textnorm`) → TTS (Piper / MeloTTS / Supertonic)**, hỗ trợ trọn vẹn 6 chiều dịch hai chiều:
$$\text{Tiếng Việt (VI)} \longleftrightarrow \text{Tiếng Anh (EN)} \;\big|\; \text{Tiếng Hàn (KO)} \;\big|\; \text{Tiếng Trung (ZH)}$$

Dự án được đồng thiết kế (hardware-software co-design) bởi đội ngũ **Gia Sư Đỉnh Cao** cho cuộc thi **OneVoice AI Challenge 2026** (do **Saigon AI Hub × Qualcomm** tổ chức), hướng tới giải quyết bài toán giao tiếp thời gian thực không độ trễ, bảo mật tuyệt đối tại các nhà máy sản xuất FDI, khu công nghiệp và môi trường thương mại song phương.

> [!IMPORTANT]
> - **Web Demo trực quan trên Localhost (`web_demo/`):** chạy `python web_demo/server.py` (Windows local models) hoặc `S2S_ENGINE=mock python web_demo/server.py` (chế độ test UI), mở `http://localhost:8000` (xem [`web_demo/README.md`](web_demo/README.md)).
> - **Triển khai trên HSPTEK AIBOX 8550 (bản gộp ASR + MT 3.3B/600M routing + `punct_vi`/`punct_ko` + Hybrid TTS + Web Demo):** xem [`s2s_edge/docs/HUONG_DAN_CHAY_BOX.md`](s2s_edge/docs/HUONG_DAN_CHAY_BOX.md). Trên hộp chỉ cần một lệnh: `bash start.sh demo`.
> - **Chế độ kiểm thử tự động Offline (Eval Mode – Phase 3):** hỗ trợ chạy batch CLI 100% offline qua `./setup.sh` và `./run_eval.sh "<input_dir>" "<output_dir>"` (xem [`s2s_edge/README_EVAL.md`](s2s_edge/README_EVAL.md)).

---

## 1. Hiện trạng kỹ thuật & Điểm đột phá cốt lõi (Key Technical Differentiators)

Toàn bộ pipeline phiên dịch của dự án được đóng gói trong engine triển khai chuyên dụng [`s2s_edge/`](s2s_edge/), đã được biên dịch, nạp và xác minh thành công trên NPU Qualcomm Hexagon v73 qua **Qualcomm AI Hub**:

1. **100% Offline & NPU-Native (0.0% CPU Fallback trong các đồ thị mạng nơ-ron):**
   - Toàn bộ **13 đồ thị mô hình** (9 đồ thị lõi: ASR $\times 3$, MT-600M $\times 3$, TTS $\times 3$, cộng 4 đồ thị `NLLB-3.3B`: `encA/B`, `decA/B`, tổng `~6.97 GB`) đã được compile và link thành các file nhị phân tĩnh **QNN Context Binary (`.bin`)** với QAIRT 2.51 (`qai_appbuilder 2.51.40`).
   - Đã kiểm chứng profile & inference thực tế trên phần cứng thật qua Qualcomm AI Hub: **0.0% CPU fallback** bên trong các đồ thị QNN trên chip NPU Hexagon v73. Host CPU chỉ đảm nhận tiền/hậu xử lý nhẹ (audio I/O, VAD năng lượng, fbank, vòng lặp giải mã MT & host embeddings, phục hồi dấu câu ONNX INT8 `vibert-capu`/`ko_punct`, chuẩn hoá chữ `hybrid_textnorm`).
2. **Kiến trúc 2 Backend linh hoạt (`--backend npu` vs `--backend cpu`):**
   - Hỗ trợ chuyển đổi liền mạch giữa runtime tăng tốc phần cứng NPU trên thiết bị thật và runtime tham chiếu CPU (ONNX Runtime) trên laptop phát triển.
   - Đi kèm bộ công cụ đối chứng toán học [`golden.py`](s2s_edge/tools/golden.py) kiểm định cosine similarity (đều đạt $\ge 0.999$, golden check 8/8 PASS) giữa NPU và CPU trước khi chạy thử nghiệm.
3. **Phục hồi dấu câu & Viết hoa (`punct_vi` / `punct_ko`):**
   - Khắc phục triệt để "tử huyệt" của các hệ thống S2S ghép tầng: đầu ra ASR thường là chuỗi chữ thường thiếu dấu câu, khiến mô hình dịch NLLB-200 dịch sai ngữ cảnh, ngắt nhịp vụn vỡ.
   - Module `punct_vi` (`vibert-capu` INT8 ONNX) khôi phục dấu câu & viết hoa tiếng Việt (tăng chrF từ 53.8 lên 55.6 ở VI→EN và từ 25.6 lên 34.1 trên transcript ASR ở VI→KO), kết hợp `punct_ko` (`Horizon-Labs/punctuation-restoration-small` INT8 ONNX) khôi phục dấu câu tiếng Hàn.
4. **Tách Encoder và Decoder Step tuần tự tĩnh & Định tuyến NLLB-600M / 3.3B (`MtRouter`):**
   - Tách thành đồ thị Encoder 64 token tĩnh (`mt_enc`: chỉ **7.5 ms** trên chip) và đồ thị một bước giải mã (`mt_dec`: **15.2 ms/bước** chế độ Greedy; `mt_decB`: **30.8 ms/bước** chế độ 4-Beam search; `0.61 GB` + `0.88 GB`), hỗ trợ độ dài câu tùy biến nhờ tách câu tự động.
   - Định tuyến thông minh theo chiều dịch (`models_qcs8550/models.json`): dùng **NLLB-600M** cho `VI↔EN` và **NLLB-3.3B** (4 đồ thị W8A16: `encA/B`, `decA/B`) cho `VI↔KO` & `VI↔ZH`, kèm cơ chế tự hạ tải `MtRouter` về `600M` nếu thiếu bộ nhớ — tuyệt đối không gọi cloud.
5. **Công thức lượng tử hoá lai W8A16 & Chuẩn hoá TTS lai (`hybrid_textnorm`):**
   - Trọng số INT8 giúp nén bộ nhớ, kích hoạt INT16/FP16 bảo toàn thanh điệu tiếng Việt và tiếng Trung; giữ nguyên độ phân giải cao cho vocoder (Piper VITS, MeloTTS, Supertonic Flow-matching) triệt tiêu tiếng rè kim loại.
   - Bộ chuẩn hoá `hybrid_textnorm` xử lý số, ngày tháng, giờ giấc, đơn vị, tên riêng và kính ngữ tiếng Hàn (`ko_polite`) trước khi đưa vào TTS.
6. **VAD năng lượng thích ứng cục bộ (`hybrid` Hysteresis VAD):**
   - Thuật toán VAD theo mức RMS tương đối cục bộ kết hợp ngưỡng trễ (hysteresis) và gợi ý ngắt câu (`break_ms`), tự động thích ứng với micro độ nhạy thấp (RMS $5 \times 10^{-4}$) và tạp âm nền mà không tốn chu kỳ NPU.

---

## 2. Nền tảng phần cứng mục tiêu (Hardware Platforms)

Trong Phase 3, hệ thống tập trung triển khai và đo kiểm trực tiếp trên thiết bị phần cứng mục tiêu **HSPTEK AIBOX 8550** (SoC Qualcomm QCS8550, NPU Hexagon HTP v73, QAIRT 2.51):

| Thông số / Đặc tính | HSPTEK AIBOX 8550 (Thiết bị triển khai Phase 3) |
|---|---|
| **SoC / Vi xử lý** | **Qualcomm QCS8550** (Snapdragon 8 Gen 2 for IoT) |
| **Kiến trúc NPU** | **Qualcomm Hexagon HTP v73** (lên tới 48 INT8 TOPS) |
| **Định dạng tối ưu** | ✅ **W8A16 & Native FP16** (100% NPU offload qua QAIRT 2.51) |
| **Dung lượng RAM** | **16 GB LPDDR5x** (thực đo `~9.7 GB` RAM khi nạp đủ cả 13 đồ thị gồm NLLB-3.3B) |
| **Bộ nhớ trong (Storage)** | 128 GB UFS 3.1 / 4.0 (gói cài offline đầy đủ `~12–13 GB`) |
| **Hệ điều hành** | Ubuntu 22.04 LTS (Kernel 5.15 aarch64, glibc 2.35, Python 3.10) |
| **Giao thức gọi NPU** | FastRPC (`/dev/adsprpc-smd`), `libcdsprpc.so`, user `system` |
| **Công suất tiêu thụ (TDP)** | **SoC ~3.5 – 12 W** (Toàn hộp: ~5.8 – 8.8 W, tản nhiệt nhôm thụ động) |
| **Giao diện âm thanh (Audio I/O)** | Micro USB (thực nghiệm: ME6S Condenser) + Loa ngoài (ALSA `snd-usb-audio` / Web Demo) |
| **Kết nối vận hành** | USB Type-C (`adb forward` / `adb shell`) / Cổng mạng RJ45 Ethernet |

> [!NOTE]
> Báo cáo khảo sát phần cứng chi tiết và kế hoạch đo kiểm on-device tại VNG Campus được lưu tại [`docs/plan_os_hardware.pdf`](docs/plan_os_hardware.pdf) và [`docs/report_aibox8550.pdf`](docs/report_aibox8550.pdf).

---

## 3. Kiến trúc Pipeline & Bảng thông số 9 đồ thị NPU

Chuỗi xử lý dữ liệu âm thanh toàn trình (End-to-End Pipeline) của **AuraTranslate Edge**:

```mermaid
flowchart TD
    subgraph Audio_Capture ["1. Thu nhận & Phân đoạn"]
        A["Micro USB / WAV Input (16kHz Mono)"] --> B["Adaptive Energy VAD (host, numpy)"]
        B --> C["Cắt đoạn tiếng nói (≤ 14.5s)"]
    end

    subgraph ASR_Stage ["2. Nhận dạng giọng nói (ASR NPU)"]
        C -->|Tiếng Việt| D1["asr_vi: Zipformer-150M CTC (FP16, 15s window)"]
        C -->|Anh / Trung / Hàn| D2["asr_xx_frontend + asr_xx_encoder: SenseVoice-Small (W8A16, 29s window)"]
    end

    subgraph Text_Prep ["3. Lọc ASR & Phục hồi dấu câu"]
        D1 --> E["clean_asr + punct_vi (vibert-capu INT8): Phục hồi dấu câu & viết hoa VI"]
        D2 --> E2["clean_asr + punct_ko (mmBERT-small INT8): Phục hồi dấu câu KO & chuẩn hoá"]
        E --> F["SentencePiece Tokenizer"]
        E2 --> F
    end

    subgraph MT_Stage ["4. Dịch máy đa ngữ (MT NPU)"]
        F --> G["MtRouter: NLLB-600M (VI↔EN) | NLLB-3.3B (VI↔KO, VI↔ZH)"]
        G --> H{"Giải mã tuần tự (Host Loop)"}
        H -->|Chế độ Nhanh 600M| I1["mt_dec: Greedy Step Decoder (15.2 ms/step)"]
        H -->|Chế độ Chuẩn Beam-4| I2["mt_decB / nllb33_decA+B: 4-Beam Step Decoder"]
        I1 --> J["clean_mt + NameTransliterator + ko_polite + hybrid_textnorm"]
        I2 --> J
    end

    subgraph TTS_Stage ["5. Tổng hợp giọng nói (TTS NPU)"]
        J -->|Tiếng Việt| K1["tts_vi: Piper vais1000 (VITS byte-level, ≤ 26 từ/chunk)"]
        J -->|Tiếng Trung| K2["tts_zh: MeloTTS-ZH (Static G2P Table + BERT, ≤ 20 ký tự/chunk)"]
        J -->|Tiếng Anh / Hàn| K3["tts_enko: Supertonic-3 (Flow-Matching 5-ODE, ≤ 82 ký tự/chunk)"]
    end

    subgraph Audio_Play ["6. Phát âm thanh"]
        K1 --> L["Loa USB / Output WAV"]
        K2 --> L
        K3 --> L
    end
```

### Chi tiết 9 đồ thị mô hình chạy trên Qualcomm Hexagon NPU v73

Dưới đây là bảng số liệu đo kiểm thực tế từ Qualcomm AI Hub trên chip **Qualcomm QCS8550 (HSPTEK AIBOX 8550)** với QAIRT 2.51:

| Mô hình / Đồ thị | Vai trò trong chuỗi | Độ dài cửa sổ / Giới hạn | Định dạng NPU | Thời gian chip QCS8550 | Đánh giá độ chính xác (Quality Metric) |
|---|---|---|:---:|:---:|---|
| **`asr_vi`** | ASR Tiếng Việt (Zipformer-150M CTC) | 15 giây âm thanh | FP16 | **163.4 ms** | WER: clean 7.5%, 5 dB 9.5%, 0 dB 6.2% |
| **`asr_xx_frontend`** | Tiền xử lý fbank SenseVoice (EN/ZH/KO) | 29 giây âm thanh | FP16 | **58.3 ms** | Khớp 100% đầu ra fbank CPU |
| **`asr_xx_encoder`** | ASR Đa ngữ (SenseVoice-Small) | 29 giây âm thanh | W8A16 | **236.5 ms** | CER: EN 4.8%, ZH 8.3%, KO 7.3% |
| **`mt_enc`** | NLLB-200-600M Encoder | 64 token đầu vào | FP16 | **7.5 ms** | Cosine similarity $\ge 0.9999$ vs FP32 CPU |
| **`mt_dec`** | NLLB Decoder Step (Chế độ nhanh) | 1 token/step (96 slots) | W8A16 | **15.2 ms / step** | 100% token khớp argmax với CPU Greedy |
| **`mt_decB`** | NLLB Decoder Step (Chế độ chuẩn) | 4 beams/step | W8A16 | **30.8 ms / step** | Logit cosine $\ge 0.99999$, tăng +0.5…2.4 chrF |
| **`tts_vi`** | TTS Tiếng Việt (Piper vais1000) | $\le 26$ từ / chunk | W8A16 | **520.1 ms** | VITS byte-level, âm sắc tự nhiên, không rác âm |
| **`tts_zh`** | TTS Tiếng Trung (MeloTTS-ZH) | $\le 20$ ký tự / chunk | W8A16 | **740.6 ms** | ASR CER 6.4% trên 40 câu thử nghiệm |
| **`tts_enko`** | TTS Tiếng Anh & Hàn (Supertonic-3) | $\le 82$ ký tự / chunk | W8A16 | **701.2 ms** | Round-trip WER: 0.0% (EN), CER: 1.5% (KO) |

*Ngoài 9 đồ thị lõi trên (`3.98 GB`), bản nộp Phase 3 bổ sung thêm **4 đồ thị NLLB-3.3B W8A16** (`nllb33_encA/B`, `nllb33_decA/B`, tổng `2.99 GB`) được định tuyến cho `VI↔KO` và `VI↔ZH` (tổng 13 file QNN = `6.97 GB`; độ trễ on-device NLLB-3.3B đo thực tế `~10–23 s/lượt`).*

### Ước tính độ trễ chip toàn trình cho 1 câu nói ngắn (~25 token MT)

$$\text{Tổng độ trễ chip} = \text{Thời gian ASR} + \text{Thời gian MT Encoder} + (N_{\text{steps}} \times \text{Thời gian MT Decoder}) + \text{Thời gian TTS}$$

| Chiều dịch | ASR trên chip | MT trên chip (Greedy / Beam 4) | TTS trên chip (1 chunk) | Ước tính tổng thời gian chip |
|:---:|:---:|:---:|:---:|:---:|
| **VI $\rightarrow$ EN / KO** | 163 ms | $7.5 + (25 \times 15.2) \approx 387\text{ ms}$ (Greedy)<br>$7.5 + (25 \times 30.8) \approx 777\text{ ms}$ (Beam 4) | ~701 ms (Supertonic) | **~1.25 s (Greedy)**<br>**~1.64 s (Beam 4)** |
| **VI $\rightarrow$ ZH** | 163 ms | 387 ms (Greedy) / 777 ms (Beam 4) | ~740 ms (MeloTTS) | **~1.29 s (Greedy)**<br>**~1.68 s (Beam 4)** |
| **EN / KO / ZH $\rightarrow$ VI** | 295 ms (SenseVoice) | 387 ms (Greedy) / 777 ms (Beam 4) | ~520 ms (Piper) | **~1.20 s (Greedy)**<br>**~1.59 s (Beam 4)** |

---

## 4. Kết quả đánh giá chất lượng (Evaluation & Benchmarks)

### 4.1. Chất lượng Dịch máy (MT FLORES-200 devtest, điểm chrF / BLEU)

Đo kiểm bằng [`eval_mt.py`](s2s_edge/tools/eval_mt.py) trên 25 câu FLORES-200 cho mỗi chiều dịch:

| Chiều dịch | S=32 Greedy | S=64 Greedy | S=64 Beam 4 (Bản chính thức) | HuggingFace FP32 Beam 4 (Tham chiếu) |
|:---:|:---:|:---:|:---:|:---:|
| **VI $\rightarrow$ EN** | 51.0 / 20.8 | 54.7 / 27.3 | **57.0 / 28.3** | 57.2 / 28.4 |
| **EN $\rightarrow$ VI** | 54.2 / 32.5 | 55.9 / 35.5 | **56.4 / 36.5** | 55.8 / 35.6 |
| **ZH $\rightarrow$ VI** | 40.4 / 15.3 | 46.5 / 23.7 | **47.7 / 25.4** | 46.8 / 24.1 |
| **KO $\rightarrow$ VI** | 45.3 / 23.1 | 46.1 / 24.9 | **46.8 / 25.1** | — |

*Đồ thị w8a16 trên chip tái tạo gần như hoàn hảo điểm chất lượng của mô hình FP32 gốc Meta AI.*

### 4.2. Đánh giá chuỗi toàn trình Speech $\rightarrow$ Speech $\rightarrow$ ASR (`eval_e2e.py`)

Kiểm định vòng lặp trên 8 đoạn âm thanh FLEURS mỗi chiều (Âm thanh nguồn $\rightarrow$ ASR $\rightarrow$ MT $\rightarrow$ TTS $\rightarrow$ ASR âm thanh đích đo chrF/BLEU):

| Chiều dịch | ASR-chrF | ASR-BLEU | Lỗi ASR nguồn | Nhận xét thực nghiệm |
|:---:|:---:|:---:|:---:|---|
| **VI $\rightarrow$ EN** | **47.8** | **18.8** | WER 8.4% | Âm thanh tiếng Anh rõ ràng, chuẩn ngữ âm |
| **EN $\rightarrow$ VI** | **46.9** | **21.0** | WER 11.3% | Piper phát âm tiếng Việt chuẩn thanh điệu, tự nhiên |
| **ZH $\rightarrow$ VI** | **36.3** | **12.5** | CER 13.0% | Bản dịch mạch lạc, chuẩn danh từ chuyên ngành |
| **KO $\rightarrow$ VI** | **43.7** | **14.6** | CER 7.1% | Độ chính xác cao, dịch đúng cấu trúc kính ngữ |

### 4.3. Đánh giá trên tập dữ liệu mẫu của Ban Tổ Chức (BTC Sample Dataset)

Đo kiểm thực tế trên phần cứng **HSPTEK AIBOX 8550 (NPU QCS8550)** bằng [`tools/eval_btc.py`](s2s_edge/tools/eval_btc.py) cho **658 lượt (6 chiều)** trong tập [`data/phase3_sample_dataset/`](data/phase3_sample_dataset/) (build NLLB-600M ngày 12/11) và kiểm chứng định tuyến `600M/3.3B` (replay trên transcript ASR chip ngày 14/11):
- **Cặp `VI↔EN` (`n=100` mỗi chiều):** `vi-en` đạt ASR WER **1.74–3.62%**, chrF **53.88 / 49.44** (600M on-device) / **52.00** (14/11), E2E P50 **5.09 s** (P95 **7.14 s**); `en-vi` đạt ASR WER **12.99–14.77%**, chrF **57.29 / 55.09** / **56.80**, E2E P50 **6.25 s** (P95 **12.26 s**).
- **Cặp `VI↔KO` (`n=180` / `98`):** `vi-ko` đạt ASR WER **6.71–8.07%**, chrF **25.17–28.05** (600M) / **25.30** (3.3B), E2E P50 **4.36 s**; `ko-vi` đạt ASR CER **1.62%**, chrF **36.49** (600M) $\rightarrow$ **40.39** (3.3B), E2E P50 **3.45 s**.
- **Cặp `VI↔ZH` (`n=90` mỗi chiều):** `vi-zh` đạt ASR WER **16.61%**, chrF **34.76** (600M) $\rightarrow$ **41.21** (3.3B), E2E P50 **4.69 s**; `zh-vi` đạt ASR CER **2.98%**, chrF **50.57** (600M) $\rightarrow$ **53.78** (3.3B), E2E P50 **4.28 s**.
- **Vận hành thực tế (Video Demo uncut 23:22):** Ngắt hoàn toàn mạng từ phút `03:37` đến `23:22` với **0 crash**; lượt câu ngắn trên Web Demo (600M) phản hồi trong **1.8–3.5 s**.

---

## 5. Cấu trúc thư mục kho mã nguồn (Repository Layout)

```
AuraTranslateEdge-OneVoice/
├── .gitignore                         # Quy tắc bỏ qua cache, audio thô và file nhị phân nặng
├── requirements.txt                   # Thư viện Python tổng thể dự án
├── README.md                          # Tài liệu kỹ thuật tổng quan (file hiện tại)
│
├── s2s_edge/                          # ENGINE TRIỂN KHAI EDGE CHÍNH THỨC (PHASE 3)
│   ├── .gitattributes / .gitignore    # Quy tắc chuẩn dòng LF (.sh/.py/.md/.txt/.csv) & ignore weights
│   ├── README.md                      # Chi tiết kiến trúc NPU Qualcomm Hexagon v73
│   ├── README_EVAL.md                 # Tài liệu cấu hình & vận hành Eval Mode (Phase 3 CLI)
│   ├── checksums.txt                  # Mã kiểm tra toàn vẹn SHA-256 cho các tệp Eval Mode
│   ├── requirements.txt               # Dependencies tối giản phục vụ chạy on-device
│   ├── install.sh / start.sh / run_demo.sh  # Scripts triển khai 1 lệnh trên AIBOX 8550
│   ├── setup.sh / run_eval.sh         # Entry point cài đặt offline & chạy tự động Eval Mode
│   ├── s2s_web.py                     # Giao diện Web Dashboard cục bộ (Torch/CPU fallback)
│   ├── glossary.example.json          # File cấu hình thuật ngữ mẫu
│   ├── glossary_enterprise.json       # Bảng thuật ngữ chuyên ngành công nghiệp & FDI
│   ├── models.dev*.json               # Cấu hình đường dẫn model ONNX tham chiếu CPU (kèm ASR buckets)
│   ├── test_hybrid_format.py / tests_identifiers.py / tests_numbers.py  # Script test chuẩn hoá TTS
│   ├── assets/                        # Dữ liệu tĩnh runtime (Tokenizers, Vocab, CMVN, Styles, vi_capu, ko_punct)
│   ├── docs/                          # Hướng dẫn chạy box (HUONG_DAN_CHAY_BOX.md), chip_results.md & tổng hợp kỹ thuật
│   ├── eval/                          # Bộ chia tập & rubric đánh giá MT (`btc_split.json`, `mt_rubric.json`)
│   ├── eval_selftest_manifest/        # Manifest chuẩn hoá (`manifest.csv`, 920 dòng) cho Eval Mode tự kiểm thử
│   ├── models_qcs8550/                # Cấu hình NPU AIBOX 8550 (NLLB-3.3B route + 600M + Fast + profile)
│   ├── models_relinked/               # Thông tin liên kết model QNN trên AI Hub (`link_jobs.json`)
│   ├── s2s_edge/                      # Module thực thi chính (ASR, VAD, punct_vi/ko, MT 3.3B/600M, Hybrid TTS, eval_mode)
│   ├── tests/                         # Bộ kiểm thử đơn vị (eval_mode, punct_ko, ASR/MT clean & regression)
│   └── tools/                         # Bộ công cụ vận hành thiết bị, benchmark, demo_status & make_eval_manifest
│
├── web_demo/                          # WEB DEMO STREAMING PIPELINE (LOCALHOST / AIBOX)
│   ├── README.md                      # Hướng dẫn chạy Web Demo (real engine / mock UI)
│   ├── server.py                      # HTTP/NDJSON streaming server (/api/translate, /api/text, /api/health)
│   ├── engine.py                      # Adapter S2SEngine (AIBOX/ONNX), LocalTorchEngine (Windows), MockEngine
│   ├── test_engine.py                 # Kiểm thử Web Demo độc lập không cần tải weight
│   └── static/                        # Giao diện web hiện đại (`index.html`, `app.js`, `app.css`, `favicon.svg`)
│
├── tools/                             # Bộ công cụ đo kiểm Plan-01, export ONNX, S2S web launcher & audit
├── tests/                             # Bộ test tích hợp toàn hệ thống (VAD/ORT profiles, Hybrid TTS, Entities)
├── models/                            # Manifest & cấu hình mô hình CPU tham chiếu (`manifest.json`, `models.cpu.json`)
├── data/                              # Dữ liệu đo kiểm & tập mẫu (`phase3_sample_dataset`, `asr`, `asr_mixed`, `clean`, `mt`, `noise`)
├── docs/                              # Hồ sơ đề án Phase 1–3, biểu mẫu Round 3 (`28_Gia_Su_Dinh_Cao_Round3_Form.xlsx`), sơ đồ & báo cáo PDF
├── src/                               # Mã nguồn nghiên cứu & lượng tử hoá theo từng bước (`step1_asr` .. `step5_pipeline`)
├── third_party/                       # Mã nguồn bên thứ ba (`gtcrn`, `zipformer`)
└── outputs/                           # Log kết quả, báo cáo đo đạc và kết quả kiểm thử
```

---

## 6. Hướng dẫn cài đặt & Thực thi (Quick Start Guide)

### 6.1. Chạy Web Demo Pipeline trên Localhost (Windows / Linux)

Để quay video demo hoặc thử nghiệm giao diện streaming trực tiếp trên trình duyệt (`http://localhost:8000` — hỗ trợ micro/Spacebar, kéo thả file âm thanh, nhập nhanh văn bản, câu mẫu và sửa text ASR dịch lại):

```bash
# 1. Chạy Web Demo với model AI cục bộ trên máy (Zipformer + SenseVoice + NLLB-600M + Piper/Supertonic, ưu tiên MeloTTS ZH nếu đã cài)
python web_demo/server.py

# Hoặc chạy chế độ Mock để test/quay nhanh giao diện không cần chờ nạp model (PowerShell):
$env:S2S_ENGINE="mock"; python web_demo/server.py

# Hoặc chạy Dashboard quản trị cũ (cổng 8765):
python s2s_edge/s2s_web.py --port 8765
```

### 6.2. Chạy thử nghiệm CLI (CPU Reference Mode)

Phù hợp cho lập trình viên phát triển tính năng mới, kiểm thử prompt dấu câu, hoặc kiểm tra logic dịch thuật trước khi nạp lên NPU.

```bash
# 1. Cài đặt môi trường Python 3.10 hoặc 3.11
git clone https://github.com/LGKAI/AuraTranslateEdge-OneVoice.git
cd AuraTranslateEdge-OneVoice
pip install -r requirements.txt

# 2. Chuyển vào thư mục engine s2s_edge
cd s2s_edge

# 3. Dịch thử một file âm thanh có sẵn (Việt -> Anh)
python -m s2s_edge file \
    --src vi --tgt en \
    --in samples/vi_0.wav \
    --out out_en.wav \
    --backend cpu \
    --models models.dev.json

# 4. Chạy chế độ hội thoại hai chiều trực tiếp qua micro laptop (Việt <-> Anh)
python -m s2s_edge live \
    --pair vi,en \
    --backend cpu \
    --models models.dev.json
```

### 6.2. Đánh giá chất lượng trên tập dữ liệu mẫu của BTC

```bash
cd s2s_edge

# Chạy đánh giá trên 10 câu mẫu cặp Việt - Anh
python tools/eval_btc.py \
    --data ../data/phase3_sample_dataset \
    --models models.dev.json \
    --backend cpu \
    --dirs vi-en,en-vi \
    --n 10 \
    --out logs/eval_btc_sample.json
```

### 6.3. Triển khai & Đo kiểm trên phần cứng thật (HSPTEK AIBOX 8550)

Các bước thực hiện khi kết nối laptop với hộp AIBOX 8550 qua cáp USB Type-C:

```bash
# 1. Kết nối vào thiết bị qua ADB shell (đặt gói ngoài /root để user 'system' mở được NPU)
adb shell
cd /tmp/onevoice/s2s_edge_pkg

# 2. Cài đặt môi trường offline (.venv từ wheelhouse_cp310/) và kiểm định NPU Session 0
bash start.sh check

# 3. Ngắt mạng và khởi chạy Web Demo trực tiếp trên AIBOX 8550 (cổng 8000)
bash start.sh demo

# 4. Kiểm tra trạng thái mạng, NPU, kết quả đồ thị và RAM (chỉ đọc)
bash tools/demo_status.sh

# 5. Chạy chế độ kiểm thử tự động Offline (Eval Mode – Phase 3)
./setup.sh
./run_eval.sh "$PWD/input" "$PWD/output"
```

---

## 7. Đội ngũ phát triển (Team Profile — Gia Sư Đỉnh Cao)

Dự án được thực hiện bởi nhóm sinh viên **Gia Sư Đỉnh Cao** tham dự **OneVoice AI Challenge 2026**:

| Thành viên | Vai trò trong dự án | Trách nhiệm chính trong Phase 3 |
|---|---|---|
| **Trần Quốc Khanh** | **Team Lead & Quality Lead** | Trưởng nhóm; thiết kế kiến trúc `s2s_edge`, tối ưu hóa đồ thị NPU NLLB và Zipformer; phụ trách máy tính điều khiển chính (Lenovo LOQ) tại buổi đo on-device. |
| **Lê Gia Khánh** | **OS & Hardware Lead** | Chịu trách nhiệm thiết lập hệ điều hành, kết nối ADB/mạng, giao tiếp âm thanh USB Audio trên AIBOX 8550; tác giả tài liệu `plan_os_hardware.tex`; máy tính phụ trợ (Lenovo LOQ fallback). |
| **Phạm Chấn Khoa** | **Hardware Support & Business Analyst** | Hỗ trợ kết nối phần cứng, giám sát nguồn điện/nhiệt độ; cấu hình máy tính phụ (MacBook); chuẩn bị kịch bản demo giải pháp kinh doanh. |
| **Trần Trung Hiếu** | **System & Latency Verification** | Đo đạc độ trễ từng chặng (TTFB, RTF); trực tiếp thao tác demo PTT (Push-To-Talk) và kiểm chứng tính ổn định của vocoder TTS trên chip. |
| **Cái Hoàng Bảo Kin** | **Data & Video Director** | Quản lý tập dữ liệu đối chứng của BTC; phụ trách kịch bản ghi hình video minh chứng, quay phim tài liệu đo kiểm trực tiếp tại VNG Campus. |

---

## 8. Giấy phép & Điều khoản (License & Terms)

- Toàn bộ mã nguồn do nhóm phát triển trong kho lưu trữ này được phát hành theo giấy phép **MIT License**.
- Các mô hình thành phần và thư viện phụ thuộc tuân thủ giấy phép gốc:
  - **Zipformer-150M-CR-CTC**: Apache 2.0 / CC-BY-NC-ND-4.0 (Nghiên cứu học thuật).
  - **SenseVoice-Small**: MIT / Apache 2.0 (Alibaba FunASR).
  - **NLLB-200 (600M & 3.3B)**: CC-BY-NC-4.0 (Meta AI).
  - **ViBERT-CaPu (`punct_vi`)**: MIT License (`dragonSwing/vibert-capu`).
  - **Korean Punctuation (`punct_ko`)**: Apache 2.0 (`Horizon-Labs/punctuation-restoration-small`).
  - **Piper TTS**: MIT License.
  - **Supertonic-3**: Code MIT / Weights OpenRAIL-M.
  - **MeloTTS**: MIT License.
  - **Qualcomm QNN SDK / QAIRT**: Qualcomm Technologies, Inc. Proprietary License.
