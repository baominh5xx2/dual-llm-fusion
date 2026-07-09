#!/bin/bash
# Train all 12 fusion methods sequentially
# Continues on failure, prints summary at end.
#
# Usage:
#   bash scripts/train_all_fusions.sh [dataset] [batch_size] [num_epochs] \
#       [learning_rate] [max_len] [encoder_model] [decoder_model] \
#       [encoder_pooling] [decoder_pooling] [output_dir] [extra_args]
#
# Example:
#   bash scripts/train_all_fusions.sh vianli 12 10 2e-5 512 \
#       Fsoft-AIC/videberta-base Qwen/Qwen3-4B-Instruct-2507 last last outputs
#
#   nohup bash scripts/train_all_fusions.sh ... > train_all.log 2>&1 &

DATASET=${1:-vianli}
BATCH_SIZE=${2:-12}
NUM_EPOCHS=${3:-10}
LEARNING_RATE=${4:-2e-5}
MAX_LEN=${5:-512}
ENCODER_MODEL=${6:-""}
DECODER_MODEL=${7:-""}
ENCODER_POOLING=${8:-last}
DECODER_POOLING=${9:-last}
OUTPUT_BASE_DIR=${10:-outputs}
EXTRA_ARGS=${11:-""}

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$(cd "$SCRIPT_DIR/.." && pwd)" || exit 1

FUSION_METHODS=(
    "self_attention" "concat" "infersent" "gated"
    "flash_attention" "grouped_query_attention" "weighted_sum" "cross_attention"
)

# ── Config ──
echo "=========================================="
echo " Training All Fusion Methods (${#FUSION_METHODS[@]})"
echo "=========================================="
echo "Dataset: $DATASET | Batch: $BATCH_SIZE | Epochs: $NUM_EPOCHS | LR: $LEARNING_RATE"
echo "Encoder Pooling: $ENCODER_POOLING | Decoder Pooling: $DECODER_POOLING"
[ -n "$ENCODER_MODEL" ] && echo "Encoder: $ENCODER_MODEL"
[ -n "$DECODER_MODEL" ] && echo "Decoder: $DECODER_MODEL"
echo "=========================================="

mkdir -p "$OUTPUT_BASE_DIR"

SUCCESS=0
FAIL=0
TOTAL=${#FUSION_METHODS[@]}

for FUSION in "${FUSION_METHODS[@]}"; do
    CURRENT=$((SUCCESS + FAIL + 1))
    echo ""
    echo "── [$CURRENT/$TOTAL] $FUSION ──"

    OUTPUT_DIR="$OUTPUT_BASE_DIR/fusion_${FUSION}_${ENCODER_POOLING}_${DECODER_POOLING}"
    mkdir -p "$OUTPUT_DIR"

    CMD="python main.py \
        --dataset $DATASET \
        --fusion_method $FUSION \
        --encoder_pooling $ENCODER_POOLING \
        --decoder_pooling $DECODER_POOLING \
        --batch_size $BATCH_SIZE \
        --num_epochs $NUM_EPOCHS \
        --learning_rate $LEARNING_RATE \
        --max_len $MAX_LEN \
        --save_predictions \
        --output_dir $OUTPUT_DIR"

    [ -n "$ENCODER_MODEL" ] && CMD="$CMD --encoder_model $ENCODER_MODEL"
    [ -n "$DECODER_MODEL" ] && CMD="$CMD --decoder_model $DECODER_MODEL"
    [ -n "$EXTRA_ARGS" ] && CMD="$CMD $EXTRA_ARGS"

    if [ "$FUSION" = "mixture_of_experts" ]; then
        CMD="$CMD --moe_num_experts 16 --moe_top_k 4 --moe_noise_std 1.0 --moe_aux_loss_weight 0.01"
    fi

    eval "$CMD" 2>&1 | tee "$OUTPUT_DIR/training.log"
    EXIT_CODE=${PIPESTATUS[0]}

    if [ $EXIT_CODE -eq 0 ]; then
        SUCCESS=$((SUCCESS + 1))
        echo "OK: $FUSION"
    else
        FAIL=$((FAIL + 1))
        echo "FAIL: $FUSION (exit $EXIT_CODE) — see $OUTPUT_DIR/training.log"
    fi

    python -c "import torch; torch.cuda.empty_cache() if torch.cuda.is_available() else None" 2>/dev/null
    sleep 2
done

echo ""
echo "=========================================="
echo " Done: $SUCCESS/$TOTAL succeeded, $FAIL failed"
echo " Output: $OUTPUT_BASE_DIR"
echo "=========================================="
