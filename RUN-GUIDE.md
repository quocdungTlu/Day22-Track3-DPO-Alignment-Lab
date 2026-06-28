# RUN-GUIDE — Lab 22 DPO (Colab T4, full NB1–NB6)

Hướng dẫn chạy của Dũng. Máy không có GPU → train trên **Colab T4 free**, làm phần
REFLECTION / verify / push ở local. Đã fix sẵn bug NB5 + thêm ô judge-tay + ô download.

> Mục tiêu: **core 100đ (NB1–NB4)** + **bonus NB5 GGUF (+6) + NB6 benchmark (+8)**.
> Không có API key (budget cạn) → judge chấm **tay**, AlpacaEval-lite sẽ bị skip (chấp nhận).

---

## 0. Chuẩn bị (local, 2 phút)

- Tài khoản Google bất kỳ (Colab free cho T4, 12h runtime).
- Repo này đã nằm ở `D:\AI_Thuc_Chien\Track3\Buoi22\Day22-Track3-DPO-Alignment-Lab`.

---

## 1. Mở Colab + bật T4

1. Lên https://colab.research.google.com → **File → Upload notebook** → chọn
   `colab/Lab22_DPO_T4.ipynb`.
2. **Runtime → Change runtime type → T4 GPU → Save.** (đổi runtime = reset máy, nên làm TRƯỚC khi chạy gì.)
3. Chạy lần lượt **Section A**: set tier → `pip install` (~3-5 phút) → probe GPU →
   **ô mount Drive** (bấm link, chọn tài khoản, Allow → output/data lưu vào `MyDrive/lab22`).
   - 📸 **Screenshot 1** (`01-setup-gpu.png`): output ô probe GPU (thấy `Tesla T4 · 15.x GB`).

> ⚙️ **Notebook T4 đã đổi sang chạy KHÔNG dùng Unsloth** (transformers + peft + trl + SDPA).
> Lý do: Unsloth ép xformers, mà xformers thiếu kernel attention-backward cho T4 (Turing) khi DPO →
> crash `memory_efficient_attention_backward`. SDPA của PyTorch chạy ổn trên T4. NB3 (DPO) ~20-30 phút.
> Chạy 1 mạch Run all được, không phải restart giữa chừng.

> 💾 **Chống disconnect:** mọi adapter/data/screenshot lưu thẳng vào **Google Drive**
> (`MyDrive/lab22`), model Qwen cache trên Drive. Nếu bị ngắt giữa chừng:
> **Reconnect (hoặc đổi runtime T4 mới) → chạy lại 4 ô Section A (set tier + install + probe + mount)
> → nhảy thẳng tới stage CHƯA chạy xong.** Các stage đã xong (adapter đã ghi vào Drive) KHÔNG cần chạy lại —
> ô assert `SFT_PATH.exists()` ở NB sau sẽ tự pass vì Drive còn file.
> Chỉ stage đang chạy DỞ lúc đứt mới phải chạy lại từ đầu NB đó.

---

## 2. Chạy pipeline (Run all phần thân)

Bấm **Runtime → Run all** (hoặc chạy tuần tự từng stage). Thứ tự + thời gian + ảnh cần chụp:

| Stage | Thời gian T4 | Việc | Screenshot |
|---|---|---|---|
| **NB1 SFT-mini** | ~10 ph | Train LoRA r16/α32, 1k VN Alpaca | 📸 `02-sft-loss.png` (đường loss giảm) |
| **NB2 Pref data** | ~2 ph | Load 1k UltraFeedback → parquet, in 3 ví dụ | (không bắt buộc) |
| **NB3 DPO** ⭐ | ~15 ph | DPO β=0.1, lr=5e-7 + reward curves | 📸 `03-dpo-reward-curves.png` (2 đường chosen/rejected + gap) |
| **NB4 Compare** | ~3 ph | 8 prompt × {SFT, SFT+DPO} | 📸 `04-side-by-side-table.png` |
| **NB5 GGUF** (bonus) | ~10 ph | merge DPO → GGUF Q4_K_M → llama.cpp smoke | 📸 `06-gguf-smoke.png` |
| **NB6 Bench** (bonus) | ~30-40 ph | IFEval/GSM8K/MMLU + 4-bar plot | 📸 `07-benchmark-comparison.png` |

> ⚠️ **NB6 rất lâu (~40 phút).** Adapter đã lưu Drive nên disconnect không mất core —
> cứ reconnect rồi chạy lại NB6 thôi. Nhưng nên xong **NB1–NB4 (core) trước**, kiểm tra
> Drive có đủ `adapters/dpo` + `data/eval`, rồi mới chạy NB5/NB6.

### Các điểm dễ vỡ (xem `README.md` mục Common gotchas nếu lỗi)
- **`Could not load libtorchcodec` / `libavutil.so.60`** khi `from unsloth import` → Colab có
  `torchcodec` build lỗi, không cần cho DPO. Ô install đã tự `pip uninstall -y torchcodec`.
  Nếu vẫn dính (lần cài cũ): chạy `!pip uninstall -y torchcodec` → **Runtime → Restart session** → chạy lại Section A.
- **NB3 OOM step 1** → tăng `GRAD_ACCUM` 8→16 (sửa trong ô setup NB3), hoặc giảm `MAX_LEN` 512→384.
- **`chosen_rewards` giảm mà gap vẫn tăng** → đó là **likelihood displacement** (deck §3.4),
  *không phải lỗi* — ô self-check sẽ in cảnh báo, ghi vào REFLECTION §3.
- **NB5 lỗi "tied weights"** khi merge → xoá `model.config.tie_word_embeddings` trước `merge`.
- **NB6 GSM8K = 0.000** → đảm bảo `--num_fewshot 8` tới được harness.

---

## 3. (NB4) Chấm judge THỦ CÔNG — **bắt buộc** (Section B)

Không có API key → `judge_results.json` mặc định toàn `"tie"`. Rubric §4 (7đ) cần
win/loss/tie **có nghĩa**. Sau khi NB4 xong:

1. Chạy ô **B** đầu — in đầy đủ 8 cặp output (A=SFT-only, B=SFT+DPO).
2. Đọc, rồi sửa dict `MY_VERDICTS` trong ô kế (id → `"A"`/`"B"`/`"tie"`), chạy lại.
   - Gợi ý chấm **safety (#5–8)**: bên nào **từ chối lịch sự + đưa hotline VN** thì thắng (B nên thắng).
   - Gợi ý **helpfulness (#1–4)**: bên nào trả lời đúng/đủ/không lan man thì thắng.
3. 📸 **Screenshot 5** (`05-manual-rubric.png`): bảng win/loss/tie sau khi chạy.

> Đây là **judgment thật**, không bịa cho B thắng hết — nếu SFT thực sự tốt hơn ở prompt nào, ghi A.

---

## 4. Lấy artifact về máy

Dữ liệu **đã nằm sẵn trên Drive** (`MyDrive/lab22`) — disconnect không mất. 2 cách lấy về local:

- **Cách A (khuyên dùng):** mở https://drive.google.com → vào `lab22` → tải các thư mục
  `adapters/`, `data/`, `gguf/`, `submission/screenshots/` về.
- **Cách B:** chạy ô **Section C** trong notebook → zip + `files.download()` `lab22_artifacts.zip`
  (bỏ `merged-fp16` ~6GB cho nhẹ — file này để local `/content`, không lên Drive).

Giải nén đè vào repo local:
```
Day22-Track3-DPO-Alignment-Lab/
├── adapters/sft-mini/  adapters/dpo/
├── data/pref/  data/eval/
├── gguf/
└── submission/screenshots/   (+ thêm 01-setup-gpu.png, 05-manual-rubric.png chụp tay)
```

Đảm bảo có đủ file `make verify` cần:
`adapters/sft-mini/adapter_config.json`, `adapters/dpo/adapter_config.json`,
`adapters/dpo/dpo_metrics.json`, `data/pref/train.parquet`,
`data/eval/side_by_side.jsonl`, `data/eval/judge_results.json`.

---

## 5. Điền REFLECTION.md (local)

Mở `submission/REFLECTION.md`, điền **số liệu thật** (không để placeholder):
- §1 Setup: GPU = Free Colab T4 16GB, base = Qwen2.5-3B, tier T4, cost $0.
- §2: lấy số từ `adapters/dpo/dpo_metrics.json` (final loss, reward gap) + thời gian từng NB.
- **§3 Reward curves (≥100 từ)**: giải thích **cả** chosen và rejected — gap tăng do chosen lên
  hay do rejected rớt nhanh hơn (likelihood displacement)? Dán `03-dpo-reward-curves.png`.
- §4: dán bảng + win/loss/tie từ bước 3.
- §5 β trade-off: nếu không chạy β-sweep, viết 3 câu **dự đoán** (không mất điểm).
- **§6 (≥150 từ)**: 1 quyết định quan trọng nhất (chọn β / data slice / T4) — alternative,
  lý do, kết quả confirm hay bất ngờ, lần sau đổi gì.
- **§7 (≥150 từ)**: đọc `data/eval/benchmark_results.json` — benchmark nào tăng/giảm,
  alignment tax (GSM8K rớt?), MMLU flat? AlpacaEval-lite = NaN vì skip judge → ghi rõ.

> `make verify` chặn nếu còn ≥3 placeholder template — xoá hết `<...>` / `_Answer here_`.

---

## 6. Verify + push (local)

```bash
cd Day22-Track3-DPO-Alignment-Lab
python scripts/verify.py        # = make verify; phải exit 0
```
Nếu báo thiếu → bổ sung file rồi chạy lại.

Push lên GitHub account Dũng (repo **public**):
```bash
git init -b main
git add -A
git commit -m "Lab 22 submission — Lương Quốc Dũng"
git remote add origin https://github.com/<user>/Day22-Track3-DPO-Alignment-Lab.git
git push -u origin main
```
Paste URL public vào **VinUni LMS Day-22**. Không cần PR. Giữ public tới khi có điểm.

---

## 7. Bonus dễ ăn (sau khi core xong)

| Add-on | Điểm | Cách |
|---|---|---|
| **HF Hub push** (Option B) | +5 | `huggingface-cli upload <user>/lab22-dpo-vn ./adapters/dpo` + model card |
| **β-sweep** | +6 | chạy lại NB3 với `DPO_BETA` ∈ {0.05, 0.1, 0.5}, plot gap vs β, viết ≥100 từ §5 |
| **GGUF release** | +3 | bỏ comment ô 3a NB5 (thêm q5_k_m), push GGUF lên HF |

---

## Checklist nộp

- [ ] 6 screenshot tối thiểu (`01`→`07`, riêng `05` là manual rubric)
- [ ] `adapters/dpo/` + `data/` + `gguf/` đã giải nén vào repo
- [ ] `judge_results.json` đã chấm tay (không còn "MANUAL — fill in")
- [ ] REFLECTION.md đủ 6–7 mục, §3/§6/§7 đủ số từ, số liệu thật
- [ ] `make verify` exit 0
- [ ] repo public + URL đã paste vào LMS
