#!/bin/bash
# Calculate trainable parameters for all components (no GPU needed)
#
# Usage:
#   bash scripts/run_calc_params.sh [encoder_model] [decoder_model]
#
# Example:
#   bash scripts/run_calc_params.sh Fsoft-AIC/videberta-base Qwen/Qwen3-4B-Instruct-2507

ENCODER=${1:-Fsoft-AIC/videberta-base}
DECODER=${2:-Qwen/Qwen3-4B-Instruct-2507}

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$(cd "$SCRIPT_DIR/.." && pwd)" || exit 1

python src/calc_params.py --encoder "$ENCODER" --decoder "$DECODER"
