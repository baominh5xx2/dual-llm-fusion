#!/bin/bash
# LLM inference with vLLM for Vietnamese NLI
#
# Usage:
#   bash scripts/run_llm_inference.sh [model] [model_type] [task] [split] [max_samples] [output_dir]
#
# Examples:
#   bash scripts/run_llm_inference.sh Qwen/Qwen2.5-3B-Instruct qwen vianli test
#   bash scripts/run_llm_inference.sh meta-llama/Llama-3.1-8B-Instruct llama vinli test

MODEL=${1:-Qwen/Qwen2.5-3B-Instruct}
MODEL_TYPE=${2:-qwen}
TASK=${3:-vianli}
SPLIT=${4:-test}
MAX_SAMPLES=${5:-""}
OUTPUT_DIR=${6:-outputs/llm_preds}

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$(cd "$SCRIPT_DIR/.." && pwd)" || exit 1

# ── Config ──
echo "Model: $MODEL | Type: $MODEL_TYPE | Task: $TASK | Split: $SPLIT"

# ── Run ──
CMD="python src/llm_inference.py \
    --model $MODEL \
    --model_type $MODEL_TYPE \
    --task $TASK \
    --split $SPLIT \
    --tensor_parallel_size 1 \
    --gpu_memory_utilization 0.9 \
    --max_model_len 2048 \
    --temperature 0.0 \
    --top_p 1.0 \
    --max_tokens 1024 \
    --output_dir $OUTPUT_DIR"

[ -n "$MAX_SAMPLES" ] && CMD="$CMD --max_samples $MAX_SAMPLES"

eval $CMD
