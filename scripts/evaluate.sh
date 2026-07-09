#!/bin/bash
# Evaluate a trained model checkpoint
#
# Usage:
#   bash scripts/evaluate.sh [dataset] [model_path] [model_mode] \
#       [encoder_model] [decoder_model] [fusion_method] [model_type] [batch_size] [output_dir]
#
# Examples:
#   bash scripts/evaluate.sh vianli outputs/best_model.pt hybrid
#   bash scripts/evaluate.sh vianli outputs/best_model.pt encoder_only vinai/phobert-base
#   bash scripts/evaluate.sh vianli outputs/best_model.pt decoder_only "" Qwen/Qwen2.5-3B-Instruct "" qwen 4 outputs

DATASET=${1:-vianli}
MODEL_PATH=${2:-best_model.pt}
MODEL_MODE=${3:-hybrid}
ENCODER_MODEL=${4:-Fsoft-AIC/videberta-base}
DECODER_MODEL=${5:-Qwen/Qwen3-4B-Instruct-2507}
FUSION_METHOD=${6:-self_attention}
MODEL_TYPE=${7:-qwen}
BATCH_SIZE=${8:-""}
OUTPUT_DIR=${9:-outputs}

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$(cd "$SCRIPT_DIR/.." && pwd)" || exit 1

if [ ! -f "$MODEL_PATH" ]; then
    echo "ERROR: Model not found at $MODEL_PATH"
    exit 1
fi

echo "Dataset: $DATASET | Mode: $MODEL_MODE | Checkpoint: $MODEL_PATH"

CMD="python main.py --dataset $DATASET --skip_training --model_path $MODEL_PATH --model_mode $MODEL_MODE"

if [ "$MODEL_MODE" == "encoder_only" ]; then
    CMD="$CMD --encoder_model $ENCODER_MODEL"
elif [ "$MODEL_MODE" == "decoder_only" ]; then
    CMD="$CMD --decoder_model $DECODER_MODEL --model_type $MODEL_TYPE"
elif [ "$MODEL_MODE" == "hybrid" ]; then
    CMD="$CMD --encoder_model $ENCODER_MODEL --decoder_model $DECODER_MODEL --fusion_method $FUSION_METHOD"
else
    echo "ERROR: Invalid model_mode: $MODEL_MODE"
    exit 1
fi

[ -n "$BATCH_SIZE" ] && CMD="$CMD --batch_size $BATCH_SIZE"
[ -n "$OUTPUT_DIR" ] && CMD="$CMD --output_dir $OUTPUT_DIR"

eval $CMD
