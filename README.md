# ViHLM: Vietnamese Hybrid Language Model for NLI

A flexible architecture supporting three training modes for Vietnamese Natural Language Inference tasks:
- **Hybrid Mode**: Encoder (ViDeBERTa-base) + Decoder (Qwen3-4B-Instruct with LoRA) with fusion
- **Encoder-Only Mode**: Single encoder model (e.g., ViDeBERTa, PhoBERT) with built-in classifier
- **Decoder-Only Mode**: Single decoder model (e.g., Qwen3, Llama) with LoRA and simple classifier

## Features

- **Three Training Modes**: Hybrid (encoder+decoder), Encoder-only, and Decoder-only
- **Dual Architecture (Hybrid)**: Encoder (ViDeBERTa-base) + Decoder (Qwen3-4B-Instruct with LoRA)
- **12 Fusion Methods (Hybrid)**: Multiple fusion strategies including concat, infersent, gated, cross-attention, self-attention, grouped query attention, flash attention, pooling methods, MLP, and Mixture of Experts
- **Flexible Pooling**: Multiple pooling strategies for both encoder and decoder
- **Support for 4 Datasets**: ViANLI, ViNLI, ViMedNLI, VLSP 2021
- **Efficient Training**: LoRA fine-tuning with early stopping and efficiency tracking
- **Automated Scripts**: Bash scripts for training all fusion methods, all decoder models, or single encoder/decoder models
- **Word Segmentation Support**: Automatic word segmentation for PhoBERT models

## Installation

### Prerequisites

- Python 3.8+
- CUDA-capable GPU (recommended)
- HuggingFace account and token

### Install Dependencies

```bash
pip install -r requirements.txt
```

### Optional: Word Segmentation for PhoBERT

If you plan to use PhoBERT as encoder, install word segmentation library:

```bash
pip install underthesea
```

## Quick Start

### Hybrid Mode (Default)

```bash
python main.py \
    --model_mode hybrid \
    --dataset vinli \
    --fusion_method self-atten \
    --encoder_pooling mean \
    --decoder_pooling mean \
    --batch_size 16 \
    --num_epochs 10 \
    --learning_rate 2e-5 \
    --encoder_model microsoft/mdeberta-v3-base \
    --decoder_model Qwen/Qwen2.5-3B-Instruct
```

### Encoder-Only Mode

```bash
python main.py \
    --model_mode encoder_only \
    --dataset vianli \
    --encoder_model vinai/phobert-base \
    --encoder_pooling mean \
    --batch_size 12 \
    --num_epochs 10 \
    --learning_rate 2e-5
```

### Decoder-Only Mode

```bash
python main.py \
    --model_mode decoder_only \
    --dataset vianli \
    --decoder_model Qwen/Qwen3-0.6B \
    --model_type qwen \
    --decoder_pooling mean \
    --batch_size 12 \
    --num_epochs 10 \
    --learning_rate 2e-5
```

### Evaluation Only

```bash
python main.py \
    --dataset vianli \
    --skip_training \
    --model_path outputs/best_model.pt
```

## Usage

### Option 1: Python Command Line

#### Full Example with All Parameters

```bash
python main.py \
    --dataset vianli \
    --model_type qwen \
    --encoder_model FacebookAI/xlm-roberta-base \
    --decoder_model Qwen/Qwen2.5-3B-Instruct \
    --fusion_method self-attention \
    --encoder_pooling mean \
    --decoder_pooling mean \
    --num_labels 3 \
    --lora_rank 32 \
    --dropout_rate 0.05 \
    --num_heads 8 \
    --batch_size 12 \
    --num_epochs 10 \
    --learning_rate 2e-5 \
    --weight_decay 0.01 \
    --warmup_ratio 0.05 \
    --max_grad_norm 1.0 \
    --patience 3 \
    --max_len 512 \
    --device cuda \
    --output_dir outputs
```
### Option 2: Bash Scripts (Linux/Mac)

#### Hybrid Mode Training

**Basic Usage:**
```bash
# Parameters: dataset model_type encoder_model decoder_model fusion_method encoder_pooling decoder_pooling num_labels lora_rank dropout_rate num_heads batch_size num_epochs learning_rate weight_decay warmup_ratio max_grad_norm patience max_len device output_dir
bash scripts/train.sh vianli "" "" "" concat mean mean "" "" "" "" 12 10 2e-5

# With default values (all parameters use defaults)
bash scripts/train.sh
```

**Full Usage:**
```bash
# Example: with all parameters
bash scripts/train.sh vinli qwen FacebookAI/xlm-roberta-base meta-llama/Llama-3.2-1B-Instruct self_attention mean mean 3 32 0.05 2 16 15 2e-5 0.01 0.05 1.0 3 512 cuda outputs

# Skip optional parameters by leaving them empty
bash scripts/train.sh vianli "" Fsoft-AIC/videberta-base google/gemma-3-1b-it
```

#### Encoder-Only Mode Training

```bash
# Basic usage: dataset encoder_model encoder_pooling batch_size num_epochs learning_rate max_len output_dir
bash scripts/train_encoder_only.sh vianli vinai/phobert-base mean 12 10 2e-5 256 outputs

# With default encoder model
bash scripts/train_encoder_only.sh vianli "" mean 12 10 2e-5

# Example: PhoBERT with custom settings
bash scripts/train_encoder_only.sh vimednli vinai/phobert-base cls 16 5 3e-5 256 outputs/phobert_vimednli
```

#### Decoder-Only Mode Training

```bash
# Basic usage: dataset decoder_model model_type decoder_pooling lora_rank batch_size num_epochs learning_rate max_len output_dir
bash scripts/train_decoder_only.sh vianli Qwen/Qwen3-0.6B qwen mean 16 12 10 2e-5 512 outputs

# With default decoder model
bash scripts/train_decoder_only.sh vianli "" qwen mean 16 12 10 2e-5

# Example: Qwen3 with custom settings
bash scripts/train_decoder_only.sh vimednli Qwen/Qwen3-0.6B qwen last 32 8 1 2e-5 256 outputs/qwen3_vimednli
```

#### Single Evaluation

```bash
bash scripts/evaluate.sh vianli outputs/best_model.pt
```

#### Train All Fusion Methods

Train all 12 fusion methods sequentially with configurable pooling for both encoder and decoder:

```bash
# Basic usage (10 parameters: dataset batch_size num_epochs learning_rate max_len encoder_model decoder_model encoder_pooling decoder_pooling output_dir)
bash scripts/train_all_fusions.sh vimednli 32 6 2e-5 256 FacebookAI/xlm-roberta-base Qwen/Qwen2.5-3B-Instruct mean mean outputs

# With different pooling strategies
bash scripts/train_all_fusions.sh vianli 12 10 2e-5 512 Fsoft-AIC/videberta-base Qwen/Qwen3-4B-Instruct-2507 cls mean outputs

# Run on server with nohup (background, survives SSH disconnect)
nohup bash scripts/train_all_fusions.sh vianli 12 10 2e-5 512 Fsoft-AIC/videberta-base Qwen/Qwen3-4B-Instruct-2507 last last outputs > train_all.log 2>&1 &

# Monitor progress
tail -f train_all.log

# Or check individual logs
tail -f outputs/fusion_*/training.log
```

**Note**: The script will continue to the next fusion method even if one fails, and provide a summary at the end.

#### Train All Decoder Models

Train multiple decoder models with a fixed encoder model:

```bash
# Basic usage
bash scripts/train_all_decoders.sh microsoft/mdeberta-v3-base vinli 16 10 2e-5 512 outputs

# Run on server with nohup
nohup bash scripts/train_all_decoders.sh Fsoft-AIC/videberta-base vianli 12 10 2e-5 512 outputs > train_all_decoders.log 2>&1 &

# Monitor progress
tail -f train_all_decoders.log
```

**Note**: The script automatically detects prompt templates for SeaLLMs and Sailor models.

#### Train One Encoder+Decoder Across All Datasets

Run training for a single encoder+decoder pair across the four datasets (`vianli`, `vinli`, `vimednli`, `vlsp2021`). The script creates separate output folders per dataset and saves logs in each folder.

```bash
# Usage:
bash scripts/train_all_datasets.sh <encoder_model> <decoder_model> [batch_size] [num_epochs] [learning_rate] [max_len] [output_base]

# Example:
bash scripts/train_all_datasets.sh FacebookAI/xlm-roberta-base Qwen/Qwen2.5-3B-Instruct 16 10 2e-5 512 outputs
```

#### Train All Decoder-Only Models

Train all decoder-only models (without encoder) sequentially:

```bash
# Basic usage (8 parameters: dataset decoder_pooling lora_rank batch_size num_epochs learning_rate max_len output_dir)
bash scripts/train_all_decoder_only.sh vianli mean 16 4 10 2e-5 512 outputs

# Run on server with nohup
nohup bash scripts/train_all_decoder_only.sh vianli mean 16 12 10 2e-5 512 outputs > train_all_decoder_only.log 2>&1 &

# Monitor progress
tail -f train_all_decoder_only.log
```

**Included Models (22 total):**
- **Base Models**: Gemma-2-2b, Gemma-3-1b-pt, Llama-3.2-1B/3B, Qwen2.5-0.5B/1.5B/3B, Qwen3-0.6B/1.7B-Base, SeaLLMs-v3-1.5B, Sailor2-1B
- **Instruct Models**: All corresponding instruction-tuned versions

**Note**: The script automatically detects model type (gemma/llama/qwen) and applies appropriate prompt templates.

## Command-Line Arguments

### Dataset Arguments

| Argument | Type | Default | Description |
|----------|------|---------|-------------|
| `--dataset` | str | `vianli` | Dataset to use: `vianli`, `vinli`, `vimednli`, `vlsp2021` |
| `--model_type` | str | `qwen` | Model type for prompts (decoder-only): `gemma`, `llama`, `qwen` |
| `--model_mode` | str | `hybrid` | Model mode: `hybrid`, `encoder_only`, `decoder_only` |

### Model Arguments

| Argument | Type | Default | Description |
|----------|------|---------|-------------|
| `--encoder_model` | str | `Fsoft-AIC/videberta-base` | HuggingFace model name for encoder (hybrid/encoder-only) |
| `--decoder_model` | str | `Qwen/Qwen3-4B-Instruct-2507` | HuggingFace model name for decoder (hybrid/decoder-only) |
| `--fusion_method` | str | `concat` | Fusion method for hybrid mode (see [Available Fusion Methods](#available-fusion-methods)) |
| `--encoder_pooling` | str | `mean` | Encoder pooling: `mean`, `max`, `cls`, `last` |
| `--decoder_pooling` | str | `mean` | Decoder pooling: `mean`, `max`, `last` |
| `--num_labels` | int | `3` | Number of labels |
| `--lora_rank` | int | `16` | LoRA rank (hybrid/decoder-only) |
| `--dropout_rate` | float | `0.05` | Dropout rate |
| `--num_heads` | int | `8` | Number of attention heads (for attention-based fusion in hybrid mode) |

### Mode-Specific Notes

- **Hybrid Mode**: Requires both `--encoder_model` and `--decoder_model`. Uses `--fusion_method` to combine representations.
- **Encoder-Only Mode**: Only requires `--encoder_model`. Uses the model's built-in classification head (no custom classifier).
- **Decoder-Only Mode**: Only requires `--decoder_model`. Uses LoRA fine-tuning with a single linear classifier layer.

### Mixture of Experts Arguments

| Argument | Type | Default | Description |
|----------|------|---------|-------------|
| `--moe_num_experts` | int | `4` | Number of experts for MoE fusion |
| `--moe_top_k` | int | `2` | Top-K experts to select in MoE |
| `--moe_noise_std` | float | `1.0` | Noise standard deviation for MoE gating |
| `--moe_aux_loss_weight` | float | `0.01` | Weight for MoE auxiliary loss (load balancing) |

### Training Arguments

| Argument | Type | Default | Description |
|----------|------|---------|-------------|
| `--batch_size` | int | `12` | Batch size |
| `--num_epochs` | int | `10` | Number of epochs |
| `--learning_rate` | float | `2e-5` | Learning rate |
| `--weight_decay` | float | `0.01` | Weight decay |
| `--warmup_ratio` | float | `0.33` | Warmup ratio for learning rate scheduler |
| `--max_grad_norm` | float | `1.0` | Max gradient norm for clipping |
| `--patience` | int | `3` | Early stopping patience |
| `--max_len` | int | `512` | Maximum sequence length |

### Other Arguments

| Argument | Type | Default | Description |
|----------|------|---------|-------------|
| `--device` | str | `auto` | Device to use: `cuda`, `cpu`, or `auto` (auto-detect) |
| `--output_dir` | str | `outputs/` | Output directory for saving models and logs |
| `--skip_training` | flag | `False` | Skip training and only evaluate |
| `--model_path` | str | `best_model.pt` | Path to model checkpoint for evaluation |

## Model Modes

### Hybrid Mode (Default)

Combines encoder and decoder representations using fusion methods. Best for leveraging both understanding (encoder) and generation (decoder) capabilities.

**Architecture:**
- Encoder: ViDeBERTa-base or PhoBERT (768-dim output)
- Decoder: Qwen3/Llama/Gemma with LoRA (3072-dim output)
- Fusion: 12 different fusion strategies
- Classifier: Multi-layer MLP

### Encoder-Only Mode

Uses only the encoder model with its built-in classification head. Lightweight and fast, suitable for baseline comparisons.

**Architecture:**
- Encoder: ViDeBERTa-base, PhoBERT, or any `AutoModelForSequenceClassification`
- Classifier: Built-in model classifier (no custom head)

**Example Models:**
- `Fsoft-AIC/videberta-base`
- `vinai/phobert-base`
- `vinai/phobert-large`

### Decoder-Only Mode

Uses only the decoder model with LoRA fine-tuning. Leverages generative capabilities for classification.

**Architecture:**
- Decoder: Qwen3, Llama, Gemma with LoRA
- Pooling: Mean/Max/Last hidden states
- Classifier: Single linear layer (decoder_hidden -> num_labels)

**Example Models:**
- `Qwen/Qwen3-0.6B`
- `Qwen/Qwen3-1.7B`
- `meta-llama/Llama-3.2-1B-Instruct`
- `google/gemma-2-2b-it`

## Available Fusion Methods (Hybrid Mode Only)

The hybrid mode supports 12 different fusion methods:

### Basic Methods
- **`concat`**: Simple concatenation of encoder and decoder representations
- **`infersent`**: InferSent-style fusion with concatenation, difference, and element-wise multiplication
- **`gated`**: Gated Multimodal Unit (GMU) with learnable gating mechanism

### Attention-Based Methods
- **`cross_attention`**: Cross-attention where encoder is query and decoder is key/value
- **`self_attention`**: Self-attention treating encoder and decoder as sequence tokens
- **`grouped_query_attention`**: Grouped Query Attention (GQA) with shared key/value heads
- **`flash_attention`**: Flash Attention using PyTorch's optimized scaled dot-product attention

### Pooling-Based Methods
- **`max_pooling`**: Element-wise maximum of encoder and decoder representations
- **`mean_pooling`**: Element-wise average of encoder and decoder representations
- **`weighted_sum`**: Learnable weighted sum of encoder and decoder representations

### Advanced Methods
- **`mlp`**: Multi-layer perceptron fusion with concatenated input
- **`mixture_of_experts`**: Mixture of Experts (MoE) with multiple expert networks and gating


## Configuration

### HuggingFace Token

Set your HuggingFace token via environment variable:

```bash
export HF_TOKEN="your_token_here"
```

Or modify `src/config.py` directly (not recommended for production).

### Word Segmentation for PhoBERT

**Important**: If you're using PhoBERT as encoder (e.g., `vinai/phobert-base`), you need to install word segmentation library:

```bash
pip install underthesea
```

PhoBERT requires word segmentation before tokenization, unlike ViDeBERTa which can process raw text directly. The code will automatically detect PhoBERT models and apply word segmentation if `underthesea` is installed.

**Notes**:
- **ViDeBERTa** (default): No word segmentation needed
- **PhoBERT**: Requires `underthesea` for word segmentation
- If `underthesea` is not installed and you use PhoBERT, a basic fallback will be used (may affect performance)

## Output Files

The training process generates the following files in the output directory:

- `best_model.pt`: Best model checkpoint (based on validation accuracy)
- `training.log`: Training log with all output
- `training_metrics_YYYYMMDD_HHMMSS.csv`: Epoch-wise training metrics (loss, accuracy, F1)
- `evaluation_metrics_YYYYMMDD_HHMMSS.csv`: Comprehensive evaluation results (accuracy, F1, classification report, confusion matrix)

