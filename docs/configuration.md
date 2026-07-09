# Configuration

**File**: `src/config.py`

## Environment Variables

| Variable | Description |
|----------|-------------|
| `HF_TOKEN` | HuggingFace access token (for gated models like Llama) |

## Default Models

```python
ENCODER_MODEL = "Fsoft-AIC/videberta-base"     # 768 hidden dim
DECODER_MODEL = "Qwen/Qwen3-4B-Instruct-2507"  # 3072 hidden dim
```

## Default Hyperparameters

```python
DEFAULT_MODEL_CONFIG = {
    "num_heads": 8,
    "num_heads_self_attention": 4,
    "num_kv_groups": 4,
    "min_head_dim": 32,
}

DEFAULT_TRAIN_CONFIG = {
    "batch_size": 16,
    "num_epochs": 10,
    "learning_rate": 1e-5,
    "weight_decay": 0.01,
    "warmup_ratio": 0.05,
    "max_grad_norm": 1.0,
}
```

## CLI Arguments

Full list from `main.py`:

### Dataset
| Flag | Default | Description |
|------|---------|-------------|
| `--dataset` | vianli | Dataset: vianli, vinli, vimednli, vlsp2021, mock |
| `--model_type` | qwen | Prompt format: gemma, llama, qwen |
| `--model_mode` | hybrid | hybrid, encoder_only, decoder_only |

### Model
| Flag | Default | Description |
|------|---------|-------------|
| `--encoder_model` | Fsoft-AIC/videberta-base | Encoder backbone |
| `--decoder_model` | Qwen/Qwen3-4B-Instruct-2507 | Decoder backbone |
| `--fusion_method` | concat | See fusion.md for all 12 methods |
| `--encoder_pooling` | mean | mean, max, cls, last |
| `--decoder_pooling` | mean | mean, max, last |
| `--num_labels` | 3 | Output classes |
| `--lora_rank` | 32 | LoRA rank |
| `--dropout_rate` | 0.15 | Dropout probability |
| `--num_heads` | 8 | Attention heads (cross/GQA/flash) |
| `--num_heads_self_attention` | 4 | Heads for self-attention fusion |
| `--num_kv_groups` | 4 | KV groups for GQA fusion |
| `--min_head_dim` | 32 | Min per-head dimension |

### MoE (Mixture of Experts)
| Flag | Default | Description |
|------|---------|-------------|
| `--moe_num_experts` | 4 | Number of expert networks |
| `--moe_top_k` | 2 | Experts selected per sample |
| `--moe_noise_std` | 1.0 | Gating noise std |
| `--moe_aux_loss_weight` | 0.01 | Load-balancing loss weight |

### Training
| Flag | Default | Description |
|------|---------|-------------|
| `--batch_size` | 16 | Training batch size |
| `--num_epochs` | 10 | Max epochs |
| `--learning_rate` | 1e-5 | AdamW learning rate |
| `--weight_decay` | 0.01 | L2 regularization |
| `--adam_epsilon` | 1e-8 | Adam epsilon |
| `--warmup_ratio` | 0.05 | LR warmup fraction |
| `--max_grad_norm` | 1.0 | Gradient clipping |
| `--patience` | 10 | Early stopping patience |
| `--max_len` | 512 | Max sequence length |

### Runtime
| Flag | Default | Description |
|------|---------|-------------|
| `--device` | auto | cuda / cpu / auto-detect |
| `--output_dir` | outputs/ | Save directory |
| `--skip_training` | False | Evaluation only |
| `--model_path` | best_model.pt | Checkpoint to load |
| `--use_amp` | False | Enable mixed precision |
| `--save_predictions` | False | Save per-sample probabilities |
| `--dataloader_num_workers` | 4 | DataLoader workers |
| `--dataloader_pin_memory` | True | Pin GPU memory |
