#!/bin/bash
# Train all decoder-only models (no encoder) sequentially
# Auto-detects model type and adjusts batch size per model.
#
# Usage:
#   bash scripts/train_all_decoder_only.sh [dataset] [decoder_pooling] \
#       [lora_rank] [num_epochs] [learning_rate] [max_len] [output_dir]
#
# Example:
#   bash scripts/train_all_decoder_only.sh vianli mean 16 10 2e-5 512 outputs
#   nohup bash scripts/train_all_decoder_only.sh ... > train.log 2>&1 &

DATASET=${1:-vianli}
DECODER_POOLING=${2:-mean}
LORA_RANK=${3:-16}
NUM_EPOCHS=${4:-10}
LEARNING_RATE=${5:-2e-5}
MAX_LEN=${6:-512}
OUTPUT_BASE_DIR=${7:-outputs}

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$(cd "$SCRIPT_DIR/.." && pwd)" || exit 1

# Format: "model_name|batch_size"
DECODER_MODELS=(
    "Qwen/Qwen3-1.7B-Base|4"
    "Qwen/Qwen2.5-3B-Instruct|4"
    "meta-llama/Llama-3.2-3B-Instruct|4"
    "meta-llama/Llama-3.2-1B-Instruct|8"
    "google/gemma-2-2b-it|4"
    "google/gemma-3-1b-it|8"
)

detect_model_type() {
    local m=$(echo "$1" | tr '[:upper:]' '[:lower:]')
    if [[ "$m" == *"gemma"* ]]; then echo "gemma"
    elif [[ "$m" == *"llama"* ]]; then echo "llama"
    else echo "qwen"
    fi
}

# ── Config ──
echo "=========================================="
echo " Training All Decoder-Only Models (${#DECODER_MODELS[@]})"
echo "=========================================="
echo "Dataset: $DATASET | Pooling: $DECODER_POOLING | LoRA Rank: $LORA_RANK"
echo "Epochs: $NUM_EPOCHS | LR: $LEARNING_RATE | Max Len: $MAX_LEN"
echo "=========================================="

mkdir -p "$OUTPUT_BASE_DIR"

SUCCESS=0
FAIL=0
TOTAL=${#DECODER_MODELS[@]}

for ENTRY in "${DECODER_MODELS[@]}"; do
    CURRENT=$((SUCCESS + FAIL + 1))
    DECODER="${ENTRY%|*}"
    MODEL_BATCH="${ENTRY#*|}"
    MODEL_TYPE=$(detect_model_type "$DECODER")

    SAFE_NAME=$(echo "$DECODER" | sed 's/[\/:]/-/g')
    OUTPUT_DIR="$OUTPUT_BASE_DIR/decoder_only_${SAFE_NAME}"
    mkdir -p "$OUTPUT_DIR"

    echo ""
    echo "── [$CURRENT/$TOTAL] $DECODER (type=$MODEL_TYPE, batch=$MODEL_BATCH) ──"

    python main.py \
        --model_mode decoder_only \
        --dataset "$DATASET" \
        --decoder_model "$DECODER" \
        --model_type "$MODEL_TYPE" \
        --decoder_pooling "$DECODER_POOLING" \
        --lora_rank "$LORA_RANK" \
        --batch_size "$MODEL_BATCH" \
        --num_epochs "$NUM_EPOCHS" \
        --learning_rate "$LEARNING_RATE" \
        --max_len "$MAX_LEN" \
        --output_dir "$OUTPUT_DIR" \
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
