# Models

Three model classes, all in `src/model.py`.

## 1. ViHLM (Hybrid)

**File**: `src/model.py` class `ViHLM`

Combines an encoder and decoder with a fusion layer and MLP classifier.

### Components

| Component | Details |
|-----------|---------|
| Encoder | `AutoModel` (ViDeBERTa-base, 768-dim), full fine-tuning |
| Decoder | `AutoModelForCausalLM` + LoRA (4-bit NF4, `device_map="auto"`) |
| Encoder Pooler | `PoolingStrategy` (mean/max/cls/last) |
| Decoder Pooler | `PoolingStrategy` (mean/max/last) |
| Decoder Projection | `nn.Linear(3072, 768)` or `nn.Identity` depending on fusion method |
| Fusion | One of 12 fusion modules |
| Classifier | 4-layer MLP: `fusion_dim → 768 → 256 → 64 → num_labels` |

### Forward Pass

```python
# 1. Encoder forward
enc_out = encoder(input_ids_enc, attention_mask_enc)
z_enc = encoder_pooler(enc_out.last_hidden_state, attention_mask_enc)  # (B, 768)

# 2. Decoder forward (4-bit quantized)
dec_out = decoder(input_ids_dec, attention_mask_dec, output_hidden_states=True)
dec_hidden = dec_out.hidden_states[-1].float()  # Cast to float32
z_dec = decoder_pooler(dec_hidden, attention_mask_dec)  # (B, 3072)

# 3. Alignment (project decoder to encoder dim if needed)
z_dec_ready = decoder_proj(z_dec)  # or identity

# 4. Fusion
fusion_output = fusion(z_enc, z_dec_ready)

# 5. Classification
logits = classifier(fusion_output)
```

### Device Handling

The decoder uses `device_map="auto"` (bitsandbytes handles placement). Other components are manually moved to the specified device:
```python
model.encoder = model.encoder.to(device)
model.encoder_pooler = model.encoder_pooler.to(device)
model.decoder_pooler = model.decoder_pooler.to(device)
model.classifier = model.classifier.to(device)
model.fusion = model.fusion.to(device)
```

### LoRA Configuration

```python
LoraConfig(
    r=16,                    # rank
    lora_alpha=64,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                     "gate_proj", "up_proj", "down_proj"],
    lora_dropout=0.1,
    bias="none",
    task_type=TaskType.CAUSAL_LM
)
```

---

## 2. EncoderOnlyModel

**File**: `src/model.py` class `EncoderOnlyModel`

Uses `AutoModelForSequenceClassification` with the encoder's built-in classification head.

- No custom classifier, no pooling, no fusion.
- Directly outputs `logits` and `loss` from the model's internal head.
- Supports ViDeBERTa, PhoBERT, XLM-RoBERTa, DeBERTa-v3, InfoXLM.
- PhoBERT models require word segmentation (via `underthesea`).

### Forward Pass
```python
output = encoder(input_ids=input_ids_enc, attention_mask=attention_mask_enc, labels=labels)
# output.logits, output.loss
```

---

## 3. DecoderOnlyModel

**File**: `src/model.py` class `DecoderOnlyModel`

Standalone decoder with LoRA and a **single linear classifier**.

| Component | Details |
|-----------|---------|
| Decoder | `AutoModelForCausalLM` + LoRA (4-bit NF4) |
| Pooler | `PoolingStrategy` (mean/max/last) |
| Classifier | `nn.Linear(decoder_hidden, num_labels)` — single layer |

### Forward Pass
```python
dec_out = decoder(input_ids_dec, attention_mask_dec, output_hidden_states=True)
dec_hidden = dec_out.hidden_states[-1].float()
z_dec = decoder_pooler(dec_hidden, attention_mask_dec)
logits = classifier(z_dec)
```

### Supported Models

| Model | Hidden Size | Type |
|-------|-------------|------|
| Qwen3-0.6B / 1.7B | 1024 / 2048 | qwen |
| Qwen2.5-0.5B / 1.5B / 3B | varies | qwen |
| Llama-3.2-1B / 3B | 2048 / 3072 | llama |
| Gemma-2-2b / Gemma-3-1b | 2048 / 1152 | gemma |
| SeaLLMs-v3-1.5B | varies | qwen |
| Sailor2-1B | varies | qwen |
