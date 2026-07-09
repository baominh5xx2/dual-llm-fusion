#!/bin/bash
# Train decoder-only model (Qwen3, Llama, Gemma with LoRA)
#
# Usage:
#   bash scripts/train_decoder_only.sh [dataset] [decoder_model] [model_type] \
#       [decoder_pooling] [lora_rank] [batch_size] [num_epochs] [learning_rate] [max_len] [output_dir]
#
# Example:
#   bash scripts/train_decoder_only.sh vianli Qwen/Qwen3-0.6B qwen mean 16 12 10 2e-5 512

DATASET=${1:-vianli}
DECODER_MODEL=${2:-""}
MODEL_TYPE=${3:-qwen}
DECODER_POOLING=${4:-mean}
LORA_RANK=${5:-16}
BATCH_SIZE=${6:-12}
NUM_EPOCHS=${7:-10}
LEARNING_RATE=${8:-2e-5}
MAX_LEN=${9:-512}
OUTPUT_DIR=${10:-""}

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$(cd "$SCRIPT_DIR/.." && pwd)" || exit 1

# ── Config ──
echo "Dataset: $DATASET | Model Type: $MODEL_TYPE | Pooling: $DECODER_POOLING | Batch: $BATCH_SIZE | Epochs: $NUM_EPOCHS"
[ -n "$DECODER_MODEL" ] && echo "Decoder: $DECODER_MODEL"

# ── Build command ──
CMD="python main.py \
    --model_mode decoder_only \
    --dataset $DATASET \
    --model_type $MODEL_TYPE \
    --decoder_pooling $DECODER_POOLING \
    --lora_rank $LORA_RANK \
    --batch_size $BATCH_SIZE \
    --num_epochs $NUM_EPOCHS \
    --learning_rate $LEARNING_RATE \
    --max_len $MAX_LEN"

[ -n "$DECODER_MODEL" ] && CMD="$CMD --decoder_model $DECODER_MODEL"
[ -n "$OUTPUT_DIR" ] && CMD="$CMD --output_dir $OUTPUT_DIR"

eval $CMD
