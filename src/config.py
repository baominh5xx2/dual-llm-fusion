import os
from pathlib import Path

# Project root directory
PROJECT_ROOT = Path(__file__).parent.parent

# Data directory
DATA_DIR = PROJECT_ROOT / "data"

# Output directory
OUTPUT_DIR = PROJECT_ROOT / "outputs"

# HuggingFace Token (load from environment variable)
HF_TOKEN = os.getenv("HF_TOKEN", "")

# Default model names
ENCODER_MODEL = "Fsoft-AIC/videberta-base"
DECODER_MODEL = "Qwen/Qwen3-4B-Instruct-2507"

# Dataset paths
DATASET_PATHS = {
    "vinli": DATA_DIR / "vinli",
    "vimednli": DATA_DIR / "vimednli",
    "vianli": DATA_DIR / "vianli",  # Assuming vianli exists or uses similar structure
    "vlsp2021": DATA_DIR / "vlsp2021",
}

# Label mappings (label -> id)
LABEL_MAPS = {
    "vinli": {"entailment": 0, "contradiction": 1, "neutral": 2},
    "vimednli": {"entailment": 0, "neutral": 1, "contradiction": 2},
    "vianli": {"entailment": 0, "neutral": 1, "contradiction": 2},
    "vlsp2021": {"contradiction": 0, "neutral": 1, "entailment": 2},
}

# Model configurations (default)
DEFAULT_MAX_LENGTH = 256
DEFAULT_BATCH_SIZE = 16

DEFAULT_MODEL_CONFIG = {
    "num_heads": 8,
    "num_heads_self_attention": 8,
    "num_kv_groups": 4,
    "min_head_dim": 32,
}

DEFAULT_TRAIN_CONFIG = {
    "batch_size": 16,
    "num_epochs": 10,
    "learning_rate": 1e-5,
    "weight_decay": 0.01,
    "warmup_ratio": 0.05,
    "max_grad_norm": 1.0,
}

# System Instruction (Legacy/General usage)
SYSTEM_INSTR = "Bạn là một mô hình ngôn ngữ phân loại NLI tiếng Việt."
