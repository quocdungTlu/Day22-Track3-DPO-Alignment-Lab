# NB3 PLAN B — DPO KHÔNG dùng Unsloth (SDPA, chạy được trên T4 Turing).
# Lý do: Unsloth ép xformers, mà xformers thiếu memory_efficient_attention_backward
# cho T4 (capability 7.5) với attention 5D của DPO. SDPA của PyTorch chạy ổn trên T4.
#
# CÁCH DÙNG trên Colab:
#   1. Runtime -> Restart session  (kernel mới, KHÔNG import unsloth ở bất kỳ đâu)
#   2. Chạy Section A: set tier + mount Drive (BỎ QUA ô pip install to nếu đã cài;
#      KHÔNG chạy lại các ô NB1 vì sẽ import unsloth).
#   3. Dán TOÀN BỘ cell này vào 1 ô mới và chạy. Yêu cầu adapters/sft-mini +
#      data/pref/train.parquet đã có trên Drive (NB1+NB2 xong).
#   4. Sau khi xong, chạy ô vẽ reward-curve của NB3 (cell "## 5") để lấy ảnh.

import os
import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel, prepare_model_for_kbit_training
from datasets import Dataset
from trl import DPOConfig, DPOTrainer

COMPUTE_TIER = os.environ.get("COMPUTE_TIER", "T4").upper()
if COMPUTE_TIER == "T4":
    BASE_4BIT = "unsloth/Qwen2.5-3B-bnb-4bit"
    BASE_FP = "Qwen/Qwen2.5-3B"
    MAX_LEN, MAX_PROMPT_LEN, GRAD_ACCUM = 512, 256, 8
else:
    BASE_4BIT = "unsloth/Qwen2.5-7B-bnb-4bit"
    BASE_FP = "Qwen/Qwen2.5-7B"
    MAX_LEN, MAX_PROMPT_LEN, GRAD_ACCUM = 1024, 512, 4

BETA = float(os.environ.get("DPO_BETA", "0.1"))
LR = float(os.environ.get("DPO_LR", "5e-7"))
EPOCHS = int(os.environ.get("DPO_EPOCHS", "1"))

REPO_ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
SFT_PATH = REPO_ROOT / "adapters" / "sft-mini"
DPO_OUT = REPO_ROOT / "adapters" / "dpo"
DPO_OUT.mkdir(parents=True, exist_ok=True)
PREF_PATH = REPO_ROOT / "data" / "pref" / "train.parquet"
assert SFT_PATH.exists(), f"Thiếu {SFT_PATH} — chạy NB1 trước"
assert PREF_PATH.exists(), f"Thiếu {PREF_PATH} — chạy NB2 trước"

assert torch.cuda.is_available(), "Cần GPU T4"
print(f"GPU: {torch.cuda.get_device_name(0)}  | tier={COMPUTE_TIER}")

# --- tokenizer (lấy từ adapter SFT -> đã có chat_template do NB1 lưu) ---
tokenizer = AutoTokenizer.from_pretrained(SFT_PATH)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

# --- load base 4-bit với SDPA (KHÔNG Unsloth -> không đụng xformers) ---
try:
    # bản prequant của Unsloth (~2GB, thường đã cache trên Drive)
    model = AutoModelForCausalLM.from_pretrained(
        BASE_4BIT,
        device_map={"": 0},
        attn_implementation="sdpa",
        torch_dtype=torch.float16,
    )
    print(f"Loaded base 4-bit: {BASE_4BIT}")
except Exception as e:
    print(f"Load {BASE_4BIT} lỗi ({e}); fallback {BASE_FP} + BitsAndBytesConfig (tải ~6GB lần đầu)")
    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )
    model = AutoModelForCausalLM.from_pretrained(
        BASE_FP, quantization_config=bnb, device_map={"": 0},
        attn_implementation="sdpa", torch_dtype=torch.float16,
    )

model.config.use_cache = False
model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)

# nạp adapter SFT lên trên, để trainable -> DPO train tiếp adapter này
model = PeftModel.from_pretrained(model, str(SFT_PATH), is_trainable=True)
model.enable_input_require_grads()
print("Trainable params:", sum(p.numel() for p in model.parameters() if p.requires_grad))

# --- data ---
pref_ds = Dataset.from_parquet(str(PREF_PATH))
print(f"Preference pairs: {len(pref_ds)}  cols={pref_ds.column_names}")

# --- DPO config + trainer (TRL thuần, ref_model=None -> peft tự tắt adapter làm reference) ---
cfg = DPOConfig(
    output_dir=str(DPO_OUT.parent / "dpo-checkpoints"),
    per_device_train_batch_size=1,
    gradient_accumulation_steps=GRAD_ACCUM,
    num_train_epochs=EPOCHS,
    learning_rate=LR,
    beta=BETA,
    max_length=MAX_LEN,
    max_prompt_length=MAX_PROMPT_LEN,
    warmup_ratio=0.1,
    lr_scheduler_type="cosine",
    logging_steps=10,
    save_strategy="no",
    optim="paged_adamw_8bit",
    bf16=False,
    fp16=True,
    seed=42,
    loss_type="sigmoid",
    gradient_checkpointing=True,
    gradient_checkpointing_kwargs={"use_reentrant": False},
    report_to="none",
)
trainer = DPOTrainer(
    model=model, ref_model=None, args=cfg,
    train_dataset=pref_ds, processing_class=tokenizer,
)
train_result = trainer.train()
print(f"\nFinal DPO loss: {train_result.training_loss:.4f}")

# --- save adapter + metrics (verify.py cần dpo_metrics.json) ---
trainer.model.save_pretrained(str(DPO_OUT))
tokenizer.save_pretrained(str(DPO_OUT))

import pandas as pd

logs = pd.DataFrame(trainer.state.log_history)
cc = "rewards/chosen" if "rewards/chosen" in logs.columns else None
rc = "rewards/rejected" if "rewards/rejected" in logs.columns else None
end_chosen = float(logs[cc].dropna().iloc[-5:].mean()) if cc else None
end_rejected = float(logs[rc].dropna().iloc[-5:].mean()) if rc else None
end_gap = (end_chosen - end_rejected) if (cc and rc) else None

json.dump({
    "compute_tier": COMPUTE_TIER, "base_model": BASE_4BIT, "beta": BETA, "lr": LR,
    "epochs": EPOCHS, "final_train_loss": float(train_result.training_loss),
    "end_chosen_reward": end_chosen, "end_rejected_reward": end_rejected,
    "end_reward_gap": end_gap, "engine": "transformers+peft+trl (SDPA, no unsloth)",
}, open(DPO_OUT / "dpo_metrics.json", "w"), indent=2)
print(f"Saved adapters/dpo + dpo_metrics.json | end_reward_gap = {end_gap}")
print("Giờ chạy ô vẽ reward-curve của NB3 (## 5) để lấy ảnh 03-dpo-reward-curves.png")
