#!/bin/bash
# Train encoder-only model (ViDeBERTa, PhoBERT, XLM-R, etc.)
#
# Usage:
#   bash scripts/train_encoder_only.sh [dataset] [encoder_model] [encoder_pooling] \
#       [batch_size] [num_epochs] [learning_rate] [max_len] [output_dir] \
#       [weight_decay] [warmup_ratio] [patience]
#
# Example:
#   bash scripts/train_encoder_only.sh vianli vinai/phobert-base mean 16 10 5e-5 512

DATASET=${1:-vianli}
ENCODER_MODEL=${2:-""}
ENCODER_POOLING=${3:-mean}
BATCH_SIZE=${4:-16}
NUM_EPOCHS=${5:-10}
LEARNING_RATE=${6:-5e-5}
MAX_LEN=${7:-512}
OUTPUT_DIR=${8:-""}
WEIGHT_DECAY=${9:-0.01}
WARMUP_RATIO=${10:-0.06}
PATIENCE=${11:-5}

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$(cd "$SCRIPT_DIR/.." && pwd)" || exit 1

[ -z "$OUTPUT_DIR" ] && OUTPUT_DIR="$(pwd)/outputs"

# ── Config ──
echo "Dataset: $DATASET | Pooling: $ENCODER_POOLING | Batch: $BATCH_SIZE | Epochs: $NUM_EPOCHS | LR: $LEARNING_RATE"
[ -n "$ENCODER_MODEL" ] && echo "Encoder: $ENCODER_MODEL"

# ── Build command ──
CMD="python main.py \
    --model_mode encoder_only \
    --dataset $DATASET \
    --encoder_pooling $ENCODER_POOLING \
    --batch_size $BATCH_SIZE \
    --num_epochs $NUM_EPOCHS \
    --learning_rate $LEARNING_RATE \
    --weight_decay $WEIGHT_DECAY \
    --warmup_ratio $WARMUP_RATIO \
    --patience $PATIENCE \
    --max_len $MAX_LEN \
    --dropout_rate 0.3 \
    --output_dir $OUTPUT_DIR"

[ -n "$ENCODER_MODEL" ] && CMD="$CMD --encoder_model $ENCODER_MODEL"

eval $CMD
