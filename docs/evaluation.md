# Evaluation

**File**: `src/evaluator.py`

## Evaluator Class

Loads a checkpoint, runs inference on the test set, and produces:

1. **Console output**: Accuracy, F1, classification report, confusion matrix.
2. **Metrics CSV**: `evaluation_metrics_{dataset}_{mode}_{fusion}_{timestamp}.csv`
3. **Predictions CSV**: `predictions_{dataset}_{mode}_{fusion}_{timestamp}.csv`
4. **Confusion matrix PNG**: `confusion_matrix_{dataset}_{mode}_{fusion}_{timestamp}.png`

## Checkpoint Loading

The evaluator handles complex checkpoint loading, especially for 4-bit quantized models:

1. Loads `model_state_dict` from checkpoint.
2. For decoder-only / hybrid modes:
   - Filters out bitsandbytes keys (`absmax`, `quant_map`, `quant_state`, `nested_*`).
   - Checks shape compatibility between saved and current model weights.
   - Loads compatible weights with `strict=False`.
   - Falls back to per-component loading if full load fails.
3. For encoder-only mode:
   - Loads state dict normally.
4. Detects model mode mismatch from checkpoint metadata and state dict keys.

### Mode Detection

The evaluator warns if the checkpoint was saved with a different `model_mode`:
- Checks `checkpoint['model_mode']` (saved explicitly).
- Falls back to detecting from state dict keys (has encoder? has decoder? has fusion?).

## Metrics

| Metric | Description |
|--------|-------------|
| Accuracy | Overall correct predictions / total |
| F1 Macro | Unweighted mean of per-class F1 |
| F1 Weighted | Support-weighted mean of per-class F1 |
| Classification Report | Per-class precision, recall, F1, support |
| Confusion Matrix | True vs predicted label counts |

## Output Files

### evaluation_metrics_*.csv

Two columns: `Metric`, `Value`. Contains:
- Configuration info (dataset, models, pooling, etc.)
- Overall metrics (accuracy, F1, test time, FLOPs, throughput)
- Per-class metrics (precision, recall, F1, support)
- Macro / weighted averages
- Full confusion matrix (one row per cell)

### predictions_*.csv

One row per test sample:
```
sample_id, true_label, true_label_name, pred_label, pred_label_name, correct
```

### confusion_matrix_*.png

Seaborn heatmap (falls back to plain matplotlib if seaborn is unavailable). Saved at 150 DPI.
