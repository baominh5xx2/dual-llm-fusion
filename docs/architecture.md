# System Architecture

## Overview

ViHLM is a Vietnamese NLI system supporting **three training modes**:

| Mode | Encoder | Decoder | Fusion | Use Case |
|------|---------|---------|--------|----------|
| **Hybrid** | ViDeBERTa-base | Qwen3-4B (QLoRA) | 12 methods | Best accuracy, leverages both understanding + generation |
| **Encoder-Only** | ViDeBERTa / PhoBERT / XLM-R | - | - | Lightweight baseline |
| **Decoder-Only** | - | Qwen / Llama / Gemma (QLoRA) | - | Generative LLM baseline |

## Data Flow

```
Input (premise, hypothesis)
        │
        ├────────────── Encoder Branch ──────────────┐
        │   tokenizer → encoder → pooling → z_enc    │
        │                                             │
        ├────────────── Decoder Branch ──────────────┐│
        │   prompt → tokenizer → decoder → pool → z_dec│
        │                                             ││
        └─────────────── Fusion ─────────────────────┘│
                        │                              │
                   fusion(z_enc, z_dec)                │
                        │                              │
                   classifier head                     │
                        │                              │
                   logits (3 classes)                  │
```

### Encoder-Only Path
```
Input → encoder tokenizer → encoder → built-in classifier → logits
```

### Decoder-Only Path
```
Input → prompt template → decoder tokenizer → decoder (QLoRA) → pooling → linear classifier → logits
```

## Project Structure

```
ViHLM_NLI/
├── main.py                  # Entry point
├── src/
│   ├── config.py            # Constants, defaults, label maps
│   ├── model.py             # ViHLM, EncoderOnlyModel, DecoderOnlyModel
│   ├── fusion.py            # 12 fusion implementations
│   ├── pooling.py           # 4 pooling strategies
│   ├── trainer.py           # Training loop with AMP, early stopping
│   ├── evaluator.py         # Test evaluation, metrics, plots
│   ├── inference.py         # Per-sample predictions with probabilities
│   ├── dataset.py           # Dataset classes for each mode
│   ├── data_loader.py       # Dataset loading (HF + local CSV)
│   ├── tokenizer_utils.py   # Tokenizer setup
│   ├── prompts.py           # Prompt templates (Gemma, Llama, Qwen)
│   ├── prompt_examples.py   # Hardcoded few-shot examples
│   ├── llm_inference.py     # vLLM / OpenAI API inference
│   ├── llm_prompt.py        # LLM-specific prompt builder
│   ├── calc_params.py       # Parameter counter
│   └── utils.py             # Utilities, FLOPs, word segmentation
├── scripts/
│   ├── train.sh             # Hybrid training
│   ├── train_encoder_only.sh
│   ├── train_decoder_only.sh
│   ├── train_all_fusions.sh
│   ├── train_all_decoders.sh
│   ├── train_all_encoder_only.sh
│   ├── train_all_datasets.sh
│   ├── train_and_infer.sh
│   ├── evaluate.sh
│   ├── inference.sh
│   ├── run_llm_inference.sh
│   ├── run_calc_params.sh
│   └── get_samples.py       # Dataset sampler
└── docs/                    # Documentation
```

## Key Design Decisions

1. **4-bit QLoRA** for decoder: Reduces VRAM from ~16GB to ~6GB for a 4B model.
2. **Two-group fusion**: Dimension-agnostic methods (concat, cross-attn, ...) vs dimension-sensitive methods (InferSent, max-pool, ...) that require a projection layer.
3. **Prompt-based decoder input**: Decoder uses chat-formatted prompts (Qwen/Llama/Gemma format) rather than raw text, enabling better representation for NLI.
4. **Encoder uses sentence pairs**: Encoder tokenizes `(premise, hypothesis)` as a pair (standard NLI practice).
5. **Mixed Precision (AMP)**: BF16 on H200/A100, FP16 fallback.
