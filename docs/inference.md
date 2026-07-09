# Inference

Two inference modules: one for the trained classifier models, one for LLM-based inference.

---

## 1. Classifier Inference

**File**: `src/inference.py`

### InferenceEngine

Runs the trained model on the test set and outputs per-sample predictions with **softmax probabilities** for soft voting ensembles.

#### Output CSV Format
```
sample_id, true_label, true_label_name, pred_label, pred_label_name, correct,
prob_entailment, prob_neutral, prob_contradiction
```

#### Usage

```bash
# Via main.py (--save_predictions flag)
python main.py --dataset vianli --skip_training --model_path outputs/best_model.pt --save_predictions

# Via inference.sh
bash scripts/inference.sh vianli outputs/best_model.pt hybrid Fsoft-AIC/videberta-base Qwen/Qwen3-4B-Instruct-2507 self_attention qwen
```

#### Soft Voting

Multiple prediction CSVs can be combined for ensemble:
```bash
python scripts/soft_voting.py --input_files pred1.csv pred2.csv --output ensemble.csv
```

---

## 2. LLM Inference (vLLM / API)

**File**: `src/llm_inference.py`

Runs LLMs in **generative mode** (zero-shot or few-shot) using vLLM for fast inference or an OpenAI-compatible API.

### Architecture

```
Dataset samples
    → build_llm_prompt() (zero-shot / few-shot)
    → vLLM.generate() or OpenAI API
    → parse_label() (extract label from generated text)
    → results CSV + metrics
```

### Supported Backends

| Backend | Flag | Description |
|---------|------|-------------|
| vLLM (local) | default | Fast GPU inference with paged attention |
| OpenAI API | `--use_api` | Remote API with parallel requests (5 workers) |

### Label Parsing

`parse_label()` extracts the predicted label from LLM output in order of priority:
1. `LABEL=xxx` pattern
2. `**LABEL=xxx**` (bold markdown)
3. `LABEL: xxx`
4. Last line matching a valid label
5. Any occurrence of a valid label in text
6. Fallback: first 50 chars (for debugging)

### vLLM Configuration

| Parameter | Default | Description |
|-----------|---------|-------------|
| `tensor_parallel_size` | 1 | Number of GPUs |
| `gpu_memory_utilization` | 1.0 | Fraction of GPU memory (0.0-1.0) |
| `max_model_len` | 2048 | Max context length |
| `quantization` | None | awq / gptq / fp8 / bitsandbytes |
| `temperature` | 0.0 | Greedy decoding |
| `max_tokens` | 1024 | Max generated tokens |

### Multi-Dataset Mode

`--task all` runs inference sequentially on vianli, vinli, vimednli, reusing the vLLM model across datasets to avoid re-loading.

### Output

- **CSV**: `llm_preds_{task}_{model}_{split}_{timestamp}.csv` with columns: `sample_id, true_label, pred_label, pred_text, correct`
- **Confusion Matrix PNG**: `confusion_matrix_{task}_{model}_{timestamp}.png`
- **Experiment Log**: `inference_experiments_log.csv` (appended) with accuracy, F1, time, throughput, VRAM usage.

### Scripts

```bash
# vLLM local
bash scripts/run_llm_inference.sh Qwen/Qwen2.5-3B-Instruct qwen vianli test

# Direct Python
python src/llm_inference.py --model Qwen/Qwen2.5-3B-Instruct --model_type qwen --task vianli
```
