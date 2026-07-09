# Shell Scripts

All scripts are in `scripts/`.

## Training Scripts

### `train.sh` — Hybrid Training
```bash
bash scripts/train.sh [dataset] [model_type] [encoder_model] [decoder_model] \
    [fusion_method] [encoder_pooling] [decoder_pooling] [num_labels] [lora_rank] \
    [dropout_rate] [num_heads] [batch_size] [num_epochs] [learning_rate] \
    [weight_decay] [warmup_ratio] [max_grad_norm] [patience] [max_len] \
    [device] [output_dir] [moe_num_experts] [moe_top_k] [moe_noise_std] \
    [moe_aux_loss_weight] [extra_args]
```
Defaults to hybrid mode with `--use_amp --save_predictions`.

### `train_encoder_only.sh` — Encoder-Only Training
```bash
bash scripts/train_encoder_only.sh [dataset] [encoder_model] [encoder_pooling] \
    [batch_size] [num_epochs] [learning_rate] [max_len] [output_dir] \
    [weight_decay] [warmup_ratio] [patience]
```
Uses `--model_mode encoder_only` with `--dropout_rate 0.3`.

### `train_decoder_only.sh` — Decoder-Only Training
```bash
bash scripts/train_decoder_only.sh [dataset] [decoder_model] [model_type] \
    [decoder_pooling] [lora_rank] [batch_size] [num_epochs] [learning_rate] \
    [max_len] [output_dir]
```

## Batch Training Scripts

### `train_all_fusions.sh` — All 12 Fusion Methods
```bash
bash scripts/train_all_fusions.sh [dataset] [batch_size] [num_epochs] \
    [learning_rate] [max_len] [encoder_model] [decoder_model] \
    [encoder_pooling] [decoder_pooling] [output_dir] [extra_args]
```
Trains 8 fusion methods sequentially: `self_attention, concat, infersent, gated, flash_attention, grouped_query_attention, weighted_sum, cross_attention`.
- Creates separate output directories per fusion.
- Continues on failure, prints summary at end.
- Clears GPU cache between runs.

### `train_all_decoders.sh` — All Decoder Models (Hybrid)
```bash
bash scripts/train_all_decoders.sh [encoder_model] [dataset] [batch_size] \
    [num_epochs] [learning_rate] [max_len] [output_dir]
```
Fixed encoder + varies decoder: Gemma-3-1b, Llama-3.2-1B/3B, Qwen3-1.7B, Qwen2.5-3B, Gemma-2-2b.
- Auto-detects model type (gemma/llama/qwen) from model name.
- Auto-scales `num_heads_self_attention` and `min_head_dim` based on model size.
- Uses `self_attention` fusion with `--use_amp`.

### `train_all_decoder_only.sh` — All Decoder-Only Models
```bash
bash scripts/train_all_decoder_only.sh [dataset] [decoder_pooling] [lora_rank] \
    [num_epochs] [learning_rate] [max_len] [output_dir]
```
Trains 6 decoder-only models without encoder. Adjusts batch size per model:
- 1B models: batch_size=8
- >1B models: batch_size=4

### `train_all_encoders.sh` — All Encoder-Only Models
```bash
bash scripts/train_all_encoders.sh [dataset] [encoder_pooling] [batch_size] \
    [num_epochs] [learning_rate] [max_len] [output_dir]
```
Models: PhoBERT-v2, XLM-RoBERTa-base, mDeBERTa-v3-base, InfoXLM-base.

### `train_all_datasets.sh` — One Model Pair, All Datasets
```bash
bash scripts/train_all_datasets.sh [encoder_model] [decoder_model] \
    [batch_size] [num_epochs] [learning_rate] [max_len] [output_base]
```
Runs on vianli, vinli, vimednli. Overrides: vimednli uses batch=32, max_len=256; others use batch=16, max_len=512.

## Evaluation Scripts

### `evaluate.sh` — Single Evaluation
```bash
bash scripts/evaluate.sh [dataset] [model_path] [model_mode] \
    [encoder_model] [decoder_model] [fusion_method] [model_type]
```
Runs `main.py --skip_training`.

### `evaluate_decoder_only.sh` — Decoder-Only Evaluation
```bash
bash scripts/evaluate_decoder_only.sh [dataset] [model_path] [model_type] \
    [decoder_model] [batch_size] [output_dir]
```

## Inference Scripts

### `inference.sh` — Classifier Inference with Probabilities
```bash
bash scripts/inference.sh [dataset] [model_path] [model_mode] \
    [encoder_model] [decoder_model] [fusion_method] [model_type] \
    [output_name] [batch_size] [split]
```
Supports `--split dev` by temporarily swapping dev.csv → test.csv.

### `run_llm_inference.sh` — LLM Inference (vLLM)
```bash
bash scripts/run_llm_inference.sh [model] [model_type] [task] [split] \
    [max_samples] [output_dir]
```

### `train_and_infer.sh` — Training + Inference Pipeline
```bash
bash scripts/train_and_infer.sh [dataset] [model_type] [encoder_model] \
    [decoder_model] [fusion_method] ... [output_dir] [extra_args]
```
Two-phase pipeline: trains first, then runs inference with probabilities.

## Utility Scripts

### `run_calc_params.sh` — Parameter Counter
```bash
bash scripts/run_calc_params.sh [encoder_model] [decoder_model]
```
Calls `src/calc_params.py` which estimates trainable parameters for all components and fusion methods without loading models into GPU.
