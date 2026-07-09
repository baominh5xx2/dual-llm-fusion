#!/bin/bash
# Run inference with per-sample probabilities (for soft voting ensemble)
#
# Usage:
#   bash scripts/inference.sh [dataset] [model_path] [model_mode] \
#       [encoder_model] [decoder_model] [fusion_method] [model_type] \
#       [output_name] [batch_size] [split]
#
# Examples:
#   bash scripts/inference.sh vianli outputs/best_model.pt hybrid \
#       Fsoft-AIC/videberta-base Qwen/Qwen3-4B-Instruct-2507 self_attention qwen
#
#   bash scripts/inference.sh vianli outputs/best_model.pt encoder_only vinai/phobert-base
#
#   bash scripts/inference.sh vianli outputs/best_model.pt decoder_only "" Qwen/Qwen2.5-3B-Instruct "" qwen

DATASET=${1:-vianli}
MODEL_PATH=${2:-best_model.pt}
MODEL_MODE=${3:-hybrid}
ENCODER_MODEL=${4:-Fsoft-AIC/videberta-base}
DECODER_MODEL=${5:-Qwen/Qwen3-4B-Instruct-2507}
FUSION_METHOD=${6:-self_attention}
MODEL_TYPE=${7:-qwen}
OUTPUT_NAME=${8:-""}
BATCH_SIZE=${9:-16}
SPLIT=${10:-test}

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$(cd "$SCRIPT_DIR/.." && pwd)" || exit 1

# ── Validate ──
if [ ! -f "$MODEL_PATH" ]; then
    echo "ERROR: Model file not found at $MODEL_PATH"
    exit 1
fi

# ── Config ──
echo "Dataset: $DATASET | Mode: $MODEL_MODE | Split: $SPLIT | Batch: $BATCH_SIZE"

# ── Build command ──
CMD="python main.py --dataset $DATASET --skip_training --model_path $MODEL_PATH \
    --model_mode $MODEL_MODE --batch_size $BATCH_SIZE --save_predictions"

if [ "$MODEL_MODE" == "encoder_only" ]; then
    CMD="$CMD --encoder_model $ENCODER_MODEL"
elif [ "$MODEL_MODE" == "decoder_only" ]; then
    CMD="$CMD --decoder_model $DECODER_MODEL --model_type $MODEL_TYPE"
elif [ "$MODEL_MODE" == "hybrid" ]; then
    CMD="$CMD --encoder_model $ENCODER_MODEL --decoder_model $DECODER_MODEL \
        --fusion_method $FUSION_METHOD --model_type $MODEL_TYPE"
else
    echo "ERROR: Invalid model_mode: $MODEL_MODE"
    exit 1
fi

# ── Dev split support (swap dev.csv → test.csv for local CSV datasets) ──
TEST_CSV="data/$DATASET/test.csv"
DEV_CSV="data/$DATASET/dev.csv"
BAK_CSV="data/$DATASET/test.csv.__bak"
SWAPPED=0

restore_test() {
    if [ "$SWAPPED" -eq 1 ] && [ -f "$BAK_CSV" ]; then
        mv -f "$BAK_CSV" "$TEST_CSV"
        echo "Restored original test.csv"
    fi
}

if [ "$SPLIT" == "dev" ]; then
    if [ -f "$DEV_CSV" ] && [ -f "$TEST_CSV" ]; then
        cp "$TEST_CSV" "$BAK_CSV"
        cp "$DEV_CSV" "$TEST_CSV"
        SWAPPED=1
        trap restore_test EXIT
    else
        echo "ERROR: split=dev requires local CSV datasets with both dev.csv and test.csv"
        exit 1
    fi
elif [ "$SPLIT" != "test" ]; then
    echo "ERROR: Invalid split: $SPLIT (must be test or dev)"
    exit 1
fi

eval $CMD
EXIT_CODE=$?

restore_test
exit $EXIT_CODE
