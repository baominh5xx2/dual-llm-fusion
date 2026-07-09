#!/bin/bash
# Train ViHLM hybrid mode (encoder + decoder with fusion)
#
# Usage:
#   bash scripts/train.sh [OPTIONS...]
#
# Example:
#   bash scripts/train.sh vianli qwen Fsoft-AIC/videberta-base Qwen/Qwen3-4B-Instruct-2507 \
#       self_attention mean mean 3 32 0.05 8 16 10 2e-5

DATASET=${1:-vianli}
MODEL_TYPE=${2:-""}
ENCODER_MODEL=${3:-""}
DECODER_MODEL=${4:-""}
FUSION_METHOD=${5:-concat}
ENCODER_POOLING=${6:-mean}
DECODER_POOLING=${7:-mean}
NUM_LABELS=${8:-""}
LORA_RANK=${9:-""}
DROPOUT_RATE=${10:-""}
NUM_HEADS=${11:-""}
BATCH_SIZE=${12:-12}
NUM_EPOCHS=${13:-10}
LEARNING_RATE=${14:-2e-5}
WEIGHT_DECAY=${15:-""}
WARMUP_RATIO=${16:-""}
MAX_GRAD_NORM=${17:-""}
PATIENCE=${18:-""}
MAX_LEN=${19:-512}
DEVICE=${20:-""}
OUTPUT_DIR=${21:-""}
MOE_NUM_EXPERTS=${22:-""}
MOE_TOP_K=${23:-""}
MOE_NOISE_STD=${24:-""}
MOE_AUX_LOSS_WEIGHT=${25:-""}
SEED=${26:-""}
EXTRA_ARGS=${27:-""}

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$(cd "$SCRIPT_DIR/.." && pwd)" || exit 1

# ── Config ──
echo "Dataset: $DATASET | Fusion: $FUSION_METHOD | Batch: $BATCH_SIZE | Epochs: $NUM_EPOCHS | LR: $LEARNING_RATE"
[ -n "$ENCODER_MODEL" ] && echo "Encoder: $ENCODER_MODEL"
[ -n "$DECODER_MODEL" ] && echo "Decoder: $DECODER_MODEL"

# ── Build command ──
CMD="python main.py \
    --dataset $DATASET \
    --fusion_method $FUSION_METHOD \
    --encoder_pooling $ENCODER_POOLING \
    --decoder_pooling $DECODER_POOLING \
    --batch_size $BATCH_SIZE \
    --num_epochs $NUM_EPOCHS \
    --learning_rate $LEARNING_RATE \
    --max_len $MAX_LEN \
    --use_amp \
    --save_predictions \
    --dataloader_num_workers 8 \
    --dataloader_pin_memory"

[ -n "$MODEL_TYPE" ] && CMD="$CMD --model_type $MODEL_TYPE"
[ -n "$ENCODER_MODEL" ] && CMD="$CMD --encoder_model $ENCODER_MODEL"
[ -n "$DECODER_MODEL" ] && CMD="$CMD --decoder_model $DECODER_MODEL"
[ -n "$NUM_LABELS" ] && CMD="$CMD --num_labels $NUM_LABELS"
[ -n "$LORA_RANK" ] && CMD="$CMD --lora_rank $LORA_RANK"
[ -n "$DROPOUT_RATE" ] && CMD="$CMD --dropout_rate $DROPOUT_RATE"
[ -n "$NUM_HEADS" ] && CMD="$CMD --num_heads $NUM_HEADS"
[ -n "$WEIGHT_DECAY" ] && CMD="$CMD --weight_decay $WEIGHT_DECAY"
[ -n "$WARMUP_RATIO" ] && CMD="$CMD --warmup_ratio $WARMUP_RATIO"
[ -n "$MAX_GRAD_NORM" ] && CMD="$CMD --max_grad_norm $MAX_GRAD_NORM"
[ -n "$PATIENCE" ] && CMD="$CMD --patience $PATIENCE"
[ -n "$DEVICE" ] && CMD="$CMD --device $DEVICE"
[ -n "$OUTPUT_DIR" ] && CMD="$CMD --output_dir $OUTPUT_DIR"
[ -n "$MOE_NUM_EXPERTS" ] && CMD="$CMD --moe_num_experts $MOE_NUM_EXPERTS"
[ -n "$MOE_TOP_K" ] && CMD="$CMD --moe_top_k $MOE_TOP_K"
[ -n "$MOE_NOISE_STD" ] && CMD="$CMD --moe_noise_std $MOE_NOISE_STD"
[ -n "$MOE_AUX_LOSS_WEIGHT" ] && CMD="$CMD --moe_aux_loss_weight $MOE_AUX_LOSS_WEIGHT"
[ -n "$SEED" ] && CMD="$CMD --seed $SEED"
[ -n "$EXTRA_ARGS" ] && CMD="$CMD $EXTRA_ARGS"

eval $CMD
