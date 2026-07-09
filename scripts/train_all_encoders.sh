#!/bin/bash
# Train all encoder-only models sequentially
#
# Usage:
#   bash scripts/train_all_encoders.sh [dataset] [encoder_pooling] \
#       [batch_size] [num_epochs] [learning_rate] [max_len] [output_dir]
#
# Example:
#   bash scripts/train_all_encoders.sh vianli mean 16 10 5e-5 512 outputs
#   nohup bash scripts/train_all_encoders.sh ... > train.log 2>&1 &

DATASET=${1:-vianli}
ENCODER_POOLING=${2:-mean}
BATCH_SIZE=${3:-16}
NUM_EPOCHS=${4:-10}
LEARNING_RATE=${5:-5e-5}
MAX_LEN=${6:-512}
OUTPUT_BASE_DIR=${7:-outputs}

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$(cd "$SCRIPT_DIR/.." && pwd)" || exit 1

ENCODER_MODELS=(
    "vinai/phobert-base-v2"
    "FacebookAI/xlm-roberta-base"
    "microsoft/mdeberta-v3-base"
    "microsoft/infoxlm-base"
)

# ── Config ──
echo "=========================================="
echo " Training All Encoder-Only Models (${#ENCODER_MODELS[@]})"
echo "=========================================="
echo "Dataset: $DATASET | Pooling: $ENCODER_POOLING"
echo "Batch: $BATCH_SIZE | Epochs: $NUM_EPOCHS | LR: $LEARNING_RATE"
echo "=========================================="

mkdir -p "$OUTPUT_BASE_DIR"

SUCCESS=0
FAIL=0
TOTAL=${#ENCODER_MODELS[@]}

for ENCODER in "${ENCODER_MODELS[@]}"; do
    CURRENT=$((SUCCESS + FAIL + 1))
    SAFE_NAME=$(echo "$ENCODER" | sed 's/[\/:]/-/g')
    OUTPUT_DIR="$OUTPUT_BASE_DIR/encoder_${SAFE_NAME}"
    mkdir -p "$OUTPUT_DIR"

    echo ""
    echo "── [$CURRENT/$TOTAL] $ENCODER ──"

    python main.py \
        --model_mode encoder_only \
        --dataset "$DATASET" \
        --encoder_model "$ENCODER" \
        --encoder_pooling "$ENCODER_POOLING" \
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
        echo "OK: $ENCODER"
    else
        FAIL=$((FAIL + 1))
        echo "FAIL: $ENCODER (exit $EXIT_CODE)"
    fi
done

echo ""
echo "=========================================="
echo " Done: $SUCCESS/$TOTAL succeeded, $FAIL failed"
echo " Output: $OUTPUT_BASE_DIR"
echo "=========================================="
