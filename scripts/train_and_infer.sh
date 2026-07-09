#!/bin/bash
# Two-phase pipeline: train model, then run inference with per-sample probabilities
#
# Usage:
#   bash scripts/train_and_infer.sh [OPTIONS...]
#
# Examples:
#   bash scripts/train_and_infer.sh vianli qwen Fsoft-AIC/videberta-base Qwen/Qwen3-4B-Instruct-2507 \
#       self_attention mean mean 3 32 0.05 8 16 10 2e-5
#
#   bash scripts/train_and_infer.sh vianli "" Fsoft-AIC/videberta-base "" "" mean "" "" "" "" \
#       32 10 2e-5 "" "" "" 3 256 "" outputs/enc --model_mode encoder_only

DATASET=${1:-vianli}
MODEL_TYPE=${2:-qwen}
ENCODER_MODEL=${3:-Fsoft-AIC/videberta-base}
DECODER_MODEL=${4:-Qwen/Qwen3-4B-Instruct-2507}
FUSION_METHOD=${5:-self_attention}
ENCODER_POOLING=${6:-mean}
DECODER_POOLING=${7:-mean}
NUM_LABELS=${8:-3}
LORA_RANK=${9:-16}
DROPOUT_RATE=${10:-0.05}
NUM_HEADS=${11:-2}
BATCH_SIZE=${12:-16}
NUM_EPOCHS=${13:-10}
LEARNING_RATE=${14:-2e-5}
WEIGHT_DECAY=${15:-0.01}
WARMUP_RATIO=${16:-0.33}
MAX_GRAD_NORM=${17:-1.0}
PATIENCE=${18:-3}
MAX_LEN=${19:-512}
DEVICE=${20:-auto}
OUTPUT_DIR=${21:-outputs}
EXTRA_ARGS=${22:-""}

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$(cd "$SCRIPT_DIR/.." && pwd)" || exit 1

# Detect model mode from extra args
MODEL_MODE="hybrid"
[[ "$EXTRA_ARGS" == *"encoder_only"* ]] && MODEL_MODE="encoder_only"
[[ "$EXTRA_ARGS" == *"decoder_only"* ]] && MODEL_MODE="decoder_only"

echo "=========================================="
echo " Train + Inference Pipeline"
echo "=========================================="
echo "Dataset: $DATASET | Mode: $MODEL_MODE | Batch: $BATCH_SIZE | Epochs: $NUM_EPOCHS"
echo "=========================================="

mkdir -p "$OUTPUT_DIR"

# ── Phase 1: Training ──
echo ""
echo "── Phase 1: Training ──"

TRAIN_CMD="python main.py \
    --dataset $DATASET \
    --batch_size $BATCH_SIZE \
    --num_epochs $NUM_EPOCHS \
    --learning_rate $LEARNING_RATE \
    --max_len $MAX_LEN \
    --patience $PATIENCE \
    --output_dir $OUTPUT_DIR \
    --use_amp \
    --dataloader_num_workers 8 \
    --dataloader_pin_memory"

[ -n "$MODEL_TYPE" ] && TRAIN_CMD="$TRAIN_CMD --model_type $MODEL_TYPE"
[ -n "$ENCODER_MODEL" ] && [ "$MODEL_MODE" != "decoder_only" ] && TRAIN_CMD="$TRAIN_CMD --encoder_model $ENCODER_MODEL"
[ -n "$DECODER_MODEL" ] && [ "$MODEL_MODE" != "encoder_only" ] && TRAIN_CMD="$TRAIN_CMD --decoder_model $DECODER_MODEL"
[ "$MODEL_MODE" == "hybrid" ] && TRAIN_CMD="$TRAIN_CMD --fusion_method $FUSION_METHOD"
[ -n "$ENCODER_POOLING" ] && TRAIN_CMD="$TRAIN_CMD --encoder_pooling $ENCODER_POOLING"
[ -n "$DECODER_POOLING" ] && TRAIN_CMD="$TRAIN_CMD --decoder_pooling $DECODER_POOLING"
[ -n "$LORA_RANK" ] && TRAIN_CMD="$TRAIN_CMD --lora_rank $LORA_RANK"
[ -n "$DROPOUT_RATE" ] && TRAIN_CMD="$TRAIN_CMD --dropout_rate $DROPOUT_RATE"
[ -n "$WEIGHT_DECAY" ] && TRAIN_CMD="$TRAIN_CMD --weight_decay $WEIGHT_DECAY"
[ -n "$WARMUP_RATIO" ] && TRAIN_CMD="$TRAIN_CMD --warmup_ratio $WARMUP_RATIO"
[ -n "$MAX_GRAD_NORM" ] && TRAIN_CMD="$TRAIN_CMD --max_grad_norm $MAX_GRAD_NORM"
[ -n "$DEVICE" ] && TRAIN_CMD="$TRAIN_CMD --device $DEVICE"
[ -n "$EXTRA_ARGS" ] && TRAIN_CMD="$TRAIN_CMD $EXTRA_ARGS"

eval $TRAIN_CMD
if [ $? -ne 0 ]; then
    echo "FAIL: Training failed"
    exit 1
fi

# ── Phase 2: Inference ──
echo ""
echo "── Phase 2: Inference ──"

MODEL_PATH="$OUTPUT_DIR/best_model.pt"
if [ ! -f "$MODEL_PATH" ]; then
    echo "ERROR: Model not found at $MODEL_PATH"
    exit 1
fi

INFER_CMD="python -m src.inference \
    --dataset $DATASET \
    --model_path $MODEL_PATH \
    --model_mode $MODEL_MODE \
    --batch_size $BATCH_SIZE \
    --max_len $MAX_LEN \
    --output_dir $OUTPUT_DIR"

[ -n "$MODEL_TYPE" ] && INFER_CMD="$INFER_CMD --model_type $MODEL_TYPE"
[ -n "$ENCODER_MODEL" ] && [ "$MODEL_MODE" != "decoder_only" ] && INFER_CMD="$INFER_CMD --encoder_model $ENCODER_MODEL"
[ -n "$DECODER_MODEL" ] && [ "$MODEL_MODE" != "encoder_only" ] && INFER_CMD="$INFER_CMD --decoder_model $DECODER_MODEL"
[ "$MODEL_MODE" == "hybrid" ] && INFER_CMD="$INFER_CMD --fusion_method $FUSION_METHOD"
[ -n "$ENCODER_POOLING" ] && INFER_CMD="$INFER_CMD --encoder_pooling $ENCODER_POOLING"
[ -n "$DECODER_POOLING" ] && INFER_CMD="$INFER_CMD --decoder_pooling $DECODER_POOLING"
[ -n "$DEVICE" ] && INFER_CMD="$INFER_CMD --device $DEVICE"

eval $INFER_CMD
if [ $? -ne 0 ]; then
    echo "FAIL: Inference failed"
    exit 1
fi

echo ""
echo "Done. Output files in $OUTPUT_DIR:"
echo "  - best_model.pt"
echo "  - training_metrics_*.csv"
echo "  - evaluation_metrics_*.csv"
echo "  - predictions_*.csv"
