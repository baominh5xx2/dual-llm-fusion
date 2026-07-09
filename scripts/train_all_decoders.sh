#!/bin/bash
# Train hybrid mode with a fixed encoder across multiple decoder models
# Auto-detects model type (gemma/llama/qwen) from model name.
#
# Usage:
#   bash scripts/train_all_decoders.sh [encoder_model] [dataset] \
#       [batch_size] [num_epochs] [learning_rate] [max_len] [output_dir]
#
# Example:
#   bash scripts/train_all_decoders.sh Fsoft-AIC/videberta-base vianli 12 10 2e-5 512 outputs

ENCODER_MODEL=${1:-Fsoft-AIC/videberta-base}
DATASET=${2:-vianli}
BATCH_SIZE=${3:-32}
NUM_EPOCHS=${4:-10}
LEARNING_RATE=${5:-2e-5}
MAX_LEN=${6:-512}
OUTPUT_BASE_DIR=${7:-outputs}

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$(cd "$SCRIPT_DIR/.." && pwd)" || exit 1

DECODER_MODELS=(
    "google/gemma-3-1b-it"
    "meta-llama/Llama-3.2-1B-Instruct"
    "Qwen/Qwen3-1.7B-Base"
    "Qwen/Qwen2.5-3B-Instruct"
    "meta-llama/Llama-3.2-3B-Instruct"
    "google/gemma-2-2b-it"
)

FUSION_METHOD="self_attention"
ENCODER_POOLING="mean"
DECODER_POOLING="mean"

detect_model_type() {
    local m=$(echo "$1" | tr '[:upper:]' '[:lower:]')
    if [[ "$m" == *"gemma"* ]]; then echo "gemma"
    elif [[ "$m" == *"llama"* ]]; then echo "llama"
    else echo "qwen"
    fi
}

detect_model_size_params() {
    local m=$(echo "$1" | tr '[:upper:]' '[:lower:]')
    if [[ "$m" =~ ([0-9]+\.?[0-9]*)[b] ]]; then
        local size=$(echo "${BASH_REMATCH[1]}" | awk '{printf "%.0f", $1 * 10}')
        if [[ "$size" -le 10 ]]; then echo "2 32"
        elif [[ "$size" -le 20 ]]; then echo "4 32"
        elif [[ "$size" -lt 30 ]]; then echo "8 32"
        else echo "4 32"
        fi
    else
        echo "1 16"
    fi
}

# ── Config ──
echo "=========================================="
echo " Training All Decoder Models (${#DECODER_MODELS[@]})"
echo "=========================================="
echo "Encoder: $ENCODER_MODEL | Dataset: $DATASET"
echo "Fusion: $FUSION_METHOD | Batch: $BATCH_SIZE | Epochs: $NUM_EPOCHS"
echo "=========================================="

mkdir -p "$OUTPUT_BASE_DIR"

SUCCESS=0
FAIL=0
TOTAL=${#DECODER_MODELS[@]}

for DECODER in "${DECODER_MODELS[@]}"; do
    CURRENT=$((SUCCESS + FAIL + 1))
    MODEL_TYPE=$(detect_model_type "$DECODER")

    SIZE_PARAMS=$(detect_model_size_params "$DECODER")
    NUM_HEADS_SELF_ATTN=$(echo "$SIZE_PARAMS" | cut -d' ' -f1)
    MIN_HEAD_DIM=$(echo "$SIZE_PARAMS" | cut -d' ' -f2)

    SAFE_NAME=$(echo "$DECODER" | sed 's/[\/:]/-/g')
    OUTPUT_DIR="$OUTPUT_BASE_DIR/decoder_${SAFE_NAME}"
    mkdir -p "$OUTPUT_DIR"

    echo ""
    echo "── [$CURRENT/$TOTAL] $DECODER (type=$MODEL_TYPE, heads=$NUM_HEADS_SELF_ATTN) ──"

    python main.py \
        --dataset "$DATASET" \
        --encoder_model "$ENCODER_MODEL" \
        --decoder_model "$DECODER" \
        --model_type "$MODEL_TYPE" \
        --fusion_method "$FUSION_METHOD" \
        --encoder_pooling "$ENCODER_POOLING" \
        --decoder_pooling "$DECODER_POOLING" \
        --num_heads_self_attention "$NUM_HEADS_SELF_ATTN" \
        --min_head_dim "$MIN_HEAD_DIM" \
        --batch_size "$BATCH_SIZE" \
        --num_epochs "$NUM_EPOCHS" \
        --learning_rate "$LEARNING_RATE" \
        --max_len "$MAX_LEN" \
        --output_dir "$OUTPUT_DIR" \
        --use_amp \
        --dataloader_num_workers 8 \
        --dataloader_pin_memory \
        2>&1 | tee "$OUTPUT_DIR/training.log"
    EXIT_CODE=${PIPESTATUS[0]}

    if [ $EXIT_CODE -eq 0 ]; then
        SUCCESS=$((SUCCESS + 1))
        echo "OK: $DECODER"
    else
        FAIL=$((FAIL + 1))
        echo "FAIL: $DECODER (exit $EXIT_CODE)"
    fi

    python -c "import torch; torch.cuda.empty_cache() if torch.cuda.is_available() else None" 2>/dev/null
    sleep 2
done

echo ""
echo "=========================================="
echo " Done: $SUCCESS/$TOTAL succeeded, $FAIL failed"
echo " Output: $OUTPUT_BASE_DIR"
echo "=========================================="
