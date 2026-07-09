#!/bin/bash
# Train one encoder+decoder pair across all datasets (vianli, vinli, vimednli)
#
# Usage:
#   bash scripts/train_all_datasets.sh [encoder_model] [decoder_model] \
#       [batch_size] [num_epochs] [learning_rate] [max_len] [output_base]
#
# Example:
#   bash scripts/train_all_datasets.sh FacebookAI/xlm-roberta-base Qwen/Qwen2.5-3B-Instruct 16 10 2e-5 512 outputs

ENCODER_MODEL=${1:-FacebookAI/xlm-roberta-base}
DECODER_MODEL=${2:-Qwen/Qwen2.5-3B-Instruct}
BATCH_SIZE=${3:-32}
NUM_EPOCHS=${4:-10}
LEARNING_RATE=${5:-2e-5}
MAX_LEN=${6:-256}
OUTPUT_BASE=${7:-outputs}

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$(cd "$SCRIPT_DIR/.." && pwd)" || exit 1

DATASETS=(vianli vinli vimednli)

echo "=========================================="
echo " Training Across All Datasets (${#DATASETS[@]})"
echo "=========================================="
echo "Encoder: $ENCODER_MODEL | Decoder: $DECODER_MODEL"
echo "Batch: $BATCH_SIZE | Epochs: $NUM_EPOCHS | LR: $LEARNING_RATE"
echo "=========================================="

mkdir -p "$OUTPUT_BASE_DIR"

SUCCESS=0
FAIL=0
TOTAL=${#DATASETS[@]}

SAFE_ENC=$(echo "$ENCODER_MODEL" | sed 's/[\/ :]/-/g')
SAFE_DEC=$(echo "$DECODER_MODEL" | sed 's/[\/ :]/-/g')

for DS in "${DATASETS[@]}"; do
    IDX=$((SUCCESS + FAIL + 1))
    OUTPUT_DIR="$OUTPUT_BASE/${DS}/enc_${SAFE_ENC}__dec_${SAFE_DEC}"
    mkdir -p "$OUTPUT_DIR"

    # Per-dataset overrides
    if [[ "$DS" == "vimednli" ]]; then
        EFFECTIVE_BATCH=32
        EFFECTIVE_MAX_LEN=256
    else
        EFFECTIVE_BATCH=16
        EFFECTIVE_MAX_LEN=512
    fi

    echo ""
    echo "── [$IDX/$TOTAL] Dataset: $DS (batch=$EFFECTIVE_BATCH, max_len=$EFFECTIVE_MAX_LEN) ──"

    python main.py \
        --dataset "$DS" \
        --encoder_model "$ENCODER_MODEL" \
        --decoder_model "$DECODER_MODEL" \
        --fusion_method self_attention \
        --encoder_pooling last \
        --decoder_pooling last \
        --batch_size "$EFFECTIVE_BATCH" \
        --num_epochs "$NUM_EPOCHS" \
        --learning_rate "$LEARNING_RATE" \
        --max_len "$EFFECTIVE_MAX_LEN" \
        --output_dir "$OUTPUT_DIR" \
        --use_amp \
        --dataloader_num_workers 8 \
        --dataloader_pin_memory \
        2>&1 | tee "$OUTPUT_DIR/training.log"
    EXIT_CODE=${PIPESTATUS[0]}

    if [ $EXIT_CODE -eq 0 ]; then
        SUCCESS=$((SUCCESS + 1))
        echo "OK: $DS"
    else
        FAIL=$((FAIL + 1))
        echo "FAIL: $DS (exit $EXIT_CODE)"
    fi

    python -c "import torch; torch.cuda.empty_cache() if torch.cuda.is_available() else None" 2>/dev/null
    sleep 2
done

echo ""
echo "=========================================="
echo " Done: $SUCCESS/$TOTAL succeeded, $FAIL failed"
echo " Output: $OUTPUT_BASE"
echo "=========================================="
