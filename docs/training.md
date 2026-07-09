# Training Pipeline

**File**: `src/trainer.py`

## Trainer Class

The `Trainer` handles the full training loop with early stopping, efficiency tracking, and CSV logging.

### Initialization

| Parameter | Default | Description |
|-----------|---------|-------------|
| `learning_rate` | 2e-5 | AdamW learning rate |
| `weight_decay` | 0.01 | L2 regularization |
| `num_epochs` | 10 | Max training epochs |
| `warmup_ratio` | 0.05 | Fraction of steps for LR warmup |
| `max_grad_norm` | 1.0 | Gradient clipping threshold |
| `patience` | 10 | Early stopping epochs |
| `adam_epsilon` | 1e-8 | Numerical stability for Adam |
| `use_amp` | False | Mixed precision (BF16/FP16) |

### Optimizer & Scheduler

- **Optimizer**: `AdamW` with `betas=(0.9, 0.999)`, standard for transformer fine-tuning.
- **Scheduler**: `get_linear_schedule_with_warmup` — linear warmup then linear decay to zero.

### Mixed Precision (AMP)

When `use_amp=True`:
1. Detects BF16 support (`torch.cuda.is_bf16_supported()`) for H200/A100 GPUs.
2. Falls back to FP16 for older GPUs.
3. Uses `torch.amp.autocast` for forward pass.
4. Uses `GradScaler` for FP16 (not needed for BF16 since the dynamic range is sufficient).

```python
with autocast(device_type='cuda', dtype=amp_dtype, enabled=use_amp):
    output = model(...)

if use_amp and scaler is not None:  # FP16 path
    scaler.scale(loss).backward()
    scaler.unscale_(optimizer)
    clip_grad_norm_(model.parameters(), max_norm)
    scaler.step(optimizer)
    scaler.update()
else:  # BF16 or FP32 path
    loss.backward()
    clip_grad_norm_(model.parameters(), max_norm)
    optimizer.step()
```

### Training Loop

For each epoch:
1. **Train**: Forward + backward + optimizer step + scheduler step.
2. **Validate**: Forward only, compute accuracy and macro F1.
3. **Early stopping**: Save best model by `val_f1_macro`. Stop if no improvement for `patience` epochs.
4. **Log**: Print loss, accuracy, F1, epoch time, GPU memory, FLOPs.

### Model Checkpoint

Saved as `best_model.pt`:
```python
{
    'model_state_dict': ...,
    'optimizer_state_dict': ...,
    'scheduler_state_dict': ...,
    'epoch': ...,
    'best_f1_macro': ...,
    'efficiency_metrics': ...,
    'config': ...,          # Full run configuration
    'model_mode': ...,      # 'hybrid' / 'encoder_only' / 'decoder_only'
}
```

### Efficiency Metrics

Tracked per epoch and saved to CSV:
- Train loss
- Validation accuracy and macro F1
- Epoch time (seconds)
- Peak GPU memory (MB)
- Estimated FLOPs

### CSV Output

Training metrics are saved as `training_metrics_{dataset}_{mode}_{fusion}_{timestamp}.csv` with columns:
`Dataset, Encoder_Model, Decoder_Model, Fusion_Method, ..., Epoch, Train_Loss, Val_Accuracy, Val_F1_Macro, Epoch_Time_Seconds, Peak_GPU_MB, GFLOPs`

## FLOPs Estimation

**File**: `src/utils.py` — `estimate_flops()`

Rough forward-pass FLOP estimation (x2 for backward):
```
encoder_flops = B * L * d * L * 2 + B * L * d * d * 4    # attention + FFN
decoder_flops = B * L * D * L * 2 + B * L * D * D * 4
classifier_flops = B * dim * 768 + ... + B * 64 * C
total = (encoder + decoder + classifier) * 2
```
