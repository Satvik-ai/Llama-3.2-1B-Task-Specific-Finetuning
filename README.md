# 🦙 Task-Specific Fine-Tuning of Llama 3.2 1B for Sentiment Classification

> Fine-tuning Meta's Llama 3.2 1B model on the IMDb dataset using three progressive strategies: Classification Head Fine-tuning, LoRA, and QLoRA.

---

## 📌 Overview

This project explores **task-specific fine-tuning** of the `meta-llama/Llama-3.2-1B` model for **binary sentiment classification** (POSITIVE / NEGATIVE) on the IMDb movie reviews dataset.

Three fine-tuning strategies are compared, each offering a different trade-off between memory efficiency, trainable parameters, and accuracy:

| Strategy | Trainable Params | Memory (~) | Accuracy |
|---|---|---|---|
| **Classification Head Only** | ~4K (score.weight) | ~5 GB | ~85.8% |
| **LoRA** | ~few million (q/v projections) | ~5 GB | ~96% |
| **QLoRA** | ~few million (q/v projections) | ~2 GB | Comparable to LoRA |

---

## 🗃️ Dataset

**IMDb Sentiment Dataset** — loaded via Hugging Face Datasets:

```python
ds = load_dataset('stanfordnlp/imdb')
```

- Binary classification: `0 = NEGATIVE`, `1 = POSITIVE`
- The `unsupervised` split is dropped; training data is further split 90/10 for train/validation.
- Tokenization uses `model_max_length=1024` with truncation; dynamic padding is applied via `DataCollatorWithPadding`.

---

## 🧠 Fine-Tuning Strategies

### 1️⃣ Classification Head Fine-Tuning (Feature Extractor Mode)

The entire Llama backbone is **frozen**. Only the final linear classification layer (`score.weight`) is trained.

```python
model = AutoModelForSequenceClassification.from_pretrained(
    model_id, num_labels=2,
    pad_token_id=tokenizer.eos_token_id,
    torch_dtype="float32"
)

# Freeze all layers except the classification head
for name, param in model.named_parameters():
    if name != "score.weight":
        param.requires_grad = False
```

**Key insight:** Despite training only ~4K parameters, the model achieves ~85.8% accuracy — demonstrating that Llama 3.2 1B's pretrained representations are already rich enough for sentiment understanding.

---

### 2️⃣ LoRA Fine-Tuning (Low-Rank Adaptation)

LoRA injects **trainable low-rank matrices** into the attention layers (`q_proj` and `v_proj`), leaving the base model frozen. This enables much richer adaptation than head-only tuning while keeping memory overhead low.

```python
lora_config = LoraConfig(
    r=16,
    target_modules=["q_proj", "v_proj"],
    task_type=TaskType.SEQ_CLS,
    inference_mode=False,
    lora_alpha=32,
    lora_dropout=0.05
)
lora_model = get_peft_model(model, lora_config)
```

**Key insight:** LoRA reaches ~90% accuracy within just 200 steps and stabilizes at **~96%** — a significant jump over head-only fine-tuning with minimal extra memory cost.

---

### 3️⃣ QLoRA Fine-Tuning (Quantized LoRA)

QLoRA combines **8-bit quantization** of the base model with LoRA adapters in FP16. This dramatically reduces memory while preserving performance.

```
Base model  →  8-bit quantized  (frozen)
LoRA layers →  FP16             (trainable)
```

```python
quantization_config = BitsAndBytesConfig(load_in_8bit=True)

model_8bit = AutoModelForSequenceClassification.from_pretrained(
    model_id,
    quantization_config=quantization_config,
    num_labels=2,
    pad_token_id=tokenizer.eos_token_id,
    torch_dtype="float32"
)

lora_model = get_peft_model(model_8bit, lora_config)
```

The optimizer is switched to `paged_adamw_8bit` and gradient checkpointing is enabled for maximum memory efficiency.

**Key insight:** Memory footprint drops from ~5 GB to **~2 GB** while maintaining accuracy comparable to full-precision LoRA.

---

## ⚙️ Training Configuration

| Parameter | Classification Head | LoRA | QLoRA |
|---|---|---|---|
| Epochs | 1 | 1 | 1 |
| Batch Size (train) | 12 | 4 | 4 |
| Learning Rate | 2e-5 | 2e-5 | 2e-5 |
| Weight Decay | 0.01 | 0.01 | 0.01 |
| Precision | FP16 | FP16 | FP16 + INT8 |
| Optimizer | AdamW | AdamW | paged_adamw_8bit |
| Gradient Checkpointing | ❌ | ❌ | ✅ |
| Eval Steps | 100 | 100 | 100 |
---

## 📊 Key Takeaways

- **Head-only fine-tuning** is fast and memory-efficient but limited — it treats the LLM purely as a frozen feature extractor (~85.8% accuracy).
- **LoRA** strikes the best balance: minimal trainable parameters, full adaptation of attention layers, and strong accuracy (~96%).
- **QLoRA** makes LoRA viable on low-memory GPUs by quantizing the base model to 8-bit, cutting memory usage by ~60% with negligible accuracy loss.
- Even before any fine-tuning, Llama 3.2 1B's pretrained representations are expressive enough for a linear head to reach ~85%+ — a testament to the quality of LLM pretraining.

---

## 📚 References

- [Llama 3.2 — Meta AI](https://huggingface.co/meta-llama/Llama-3.2-1B)
- [LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685) — Hu et al., 2021
- [QLoRA: Efficient Finetuning of Quantized LLMs](https://arxiv.org/abs/2305.14314) — Dettmers et al., 2023
- [PEFT Library — Hugging Face](https://github.com/huggingface/peft)
- [IMDb Dataset](https://huggingface.co/datasets/stanfordnlp/imdb)

---

*Built with 🤗 Transformers, PEFT, and BitsAndBytes*