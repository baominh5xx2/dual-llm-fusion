import os
import sys

sys.stdout.reconfigure(line_buffering=True)
sys.stderr.reconfigure(line_buffering=True)

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['TRANSFORMERS_NO_ADVISORY_WARNINGS'] = 'true'

try:
    import torch
    import torch.nn as nn
    from transformers import AutoConfig, AutoModel, AutoModelForCausalLM

    sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

    from src.config import ENCODER_MODEL as DEFAULT_ENCODER, DECODER_MODEL as DEFAULT_DECODER
    from src.fusion import (
        InferSentFusion, GatedFusion, CrossAttentionFusion, SelfAttentionFusion,
        MaxPoolingFusion, MeanPoolingFusion, WeightedSumFusion, ConcatFusion, MLPFusion,
        MixtureOfExpertsFusion, GroupedQueryAttentionFusion, FlashAttentionFusion
    )

except ImportError as e:
    print(f"ERROR: Import failed: {e}", file=sys.stderr)
    sys.exit(1)
except Exception as e:
    print(f"ERROR: {e}", file=sys.stderr)
    sys.exit(1)

def count_parameters(model):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable

def format_number(num):
    if num >= 1_000_000_000:
        return f"{num/1_000_000_000:.2f}B"
    elif num >= 1_000_000:
        return f"{num/1_000_000:.2f}M"
    elif num >= 1_000:
        return f"{num/1_000:.2f}K"
    return str(num)

def estimate_lora_params(config, rank, alpha, target_modules=None):
    """Estimate LoRA parameters manually to avoid PEFT overhead/issues."""
    if target_modules is None:
        target_modules = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    
    hidden_size = config.hidden_size # e.g. 3072 or 4096
    
    # Simple count logic per layer
    # For a linear layer of shape (in, out):
    # LoRA adds: (in * r) + (r * out) params.
    # In Transformers, most projections are hidden_size -> hidden_size (or similar)
    
    # Qwen/Llama structures:
    # q, k, v, o: (hidden, hidden)
    # gate, up: (hidden, intermediate)
    # down: (intermediate, hidden)
    
    # We need intermediate size
    intermediate_size = getattr(config, 'intermediate_size', hidden_size * 4)
    num_hidden_layers = getattr(config, 'num_hidden_layers', 24)
    
    params_per_layer = 0
    
    # Attention Projections (Q, K, V, O) - usually hidden->hidden
    # Note: K, V might be smaller if GQA.
    num_heads = getattr(config, 'num_attention_heads', 32)
    num_kv_heads = getattr(config, 'num_key_value_heads', num_heads)
    head_dim = hidden_size // num_heads
    
    # q_proj: hidden -> hidden
    if "q_proj" in target_modules:
        params_per_layer += (hidden_size * rank) + (rank * hidden_size)
    
    # k_proj: hidden -> (num_kv_heads * head_dim)
    kv_dim = num_kv_heads * head_dim
    if "k_proj" in target_modules:
        params_per_layer += (hidden_size * rank) + (rank * kv_dim)
        
    # v_proj: hidden -> kv_dim
    if "v_proj" in target_modules:
        params_per_layer += (hidden_size * rank) + (rank * kv_dim)
        
    # o_proj: hidden -> hidden (input is hidden size after attention concatenation)
    if "o_proj" in target_modules:
         params_per_layer += (hidden_size * rank) + (rank * hidden_size)
         
    # MLP Projections
    # gate, up: hidden -> intermediate
    if "gate_proj" in target_modules:
        params_per_layer += (hidden_size * rank) + (rank * intermediate_size)
    if "up_proj" in target_modules:
        params_per_layer += (hidden_size * rank) + (rank * intermediate_size)
        
    # down: intermediate -> hidden
    if "down_proj" in target_modules:
        params_per_layer += (intermediate_size * rank) + (rank * hidden_size)
        
    total_lora = params_per_layer * num_hidden_layers
    return total_lora

def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--encoder", type=str, default=DEFAULT_ENCODER)
    parser.add_argument("--decoder", type=str, default=DEFAULT_DECODER)
    parser.add_argument("--lora_rank", type=int, default=32, help="LoRA rank (r)")
    parser.add_argument("--lora_alpha", type=int, default=64, help="LoRA alpha")
    args = parser.parse_args()

    print("="*80)
    print("      ViHLM TRAINABLE PARAMETER CALCULATOR")
    print(f"      Context: Encoder (Full FT) + Decoder (QLoRA r={args.lora_rank}/{args.lora_alpha}) + Fusion + Head")
    print("="*80)
    
    # 1. Backbones
    print(f"Loading Encoder Config: {args.encoder}", file=sys.stderr)
    enc_trainable = 110_000_000 # Default
    encoder_hidden = 768 # Default
    
    try:
        enc_config = AutoConfig.from_pretrained(args.encoder, trust_remote_code=True)
        encoder_hidden = enc_config.hidden_size
        
        # Approximate trainable params based on model type if not loading full model
        if " Roberta" in str(enc_config) or "Bert" in str(enc_config):
             # 12 layers * (12*64*64*4 + 768*3072*2) ... typical base is ~110M, large ~340M
             if enc_config.hidden_size == 768: enc_trainable = 105_000_000
             elif enc_config.hidden_size == 1024: enc_trainable = 335_000_000
             
        # Try accurate count
        print("INFO: Attempting accurate encoder param count via meta-init...", file=sys.stderr)
        from accelerate import init_empty_weights
        with init_empty_weights():
            enc_model = AutoModel.from_config(enc_config, trust_remote_code=True)
        enc_trainable = sum(p.numel() for p in enc_model.parameters())
    except Exception as e:
        print(f"WARN: Could not load encoder metadata ({e}). Using estimate.", file=sys.stderr)
        # Use config for approx
        if encoder_hidden == 1024: enc_trainable = 340_000_000

    print(f"Loading Decoder Config: {args.decoder}", file=sys.stderr)
    dec_trainable = 0
    decoder_hidden = 3072 # Default
    
    try:
        dec_config = AutoConfig.from_pretrained(args.decoder, trust_remote_code=True)
        decoder_hidden = dec_config.hidden_size
        
        # Calculate LoRA params manually or via PEFT
        print("INFO: Calculating LoRA params...", file=sys.stderr)
        dec_trainable = estimate_lora_params(dec_config, args.lora_rank, args.lora_alpha)
        
    except Exception as e:
        print(f"WARN: Could not load decoder config ({e}). Using estimate.", file=sys.stderr)
        dec_trainable = 60_000_000 # Fallback estimate

    print(f"INFO: Calc completed. Generating table...", file=sys.stderr)
    
    print("-" * 80)
    print(f"{'COMPONENT':<25} | {'TRAINABLE PARAMS':<15}")
    print("-" * 80)
    print(f"{'Encoder (Full)':<25} | {format_number(enc_trainable):<15} (Config: {args.encoder})")
    print(f"{'Decoder (LoRA)':<25} | {format_number(dec_trainable):<15} (Rank: {args.lora_rank})")
    
    # 2. Classifier Head Params
    fusion_output_dim = encoder_hidden
    num_labels = 3
    dropout_rate = 0.1
    classifier = nn.Sequential(
        nn.Dropout(dropout_rate),
        nn.Linear(fusion_output_dim, 768),
        nn.ReLU(),
        nn.Dropout(dropout_rate),
        nn.Linear(768, 256),
        nn.ReLU(),
        nn.Dropout(dropout_rate),
        nn.Linear(256, 64),
        nn.ReLU(),
        nn.Dropout(dropout_rate),
        nn.Linear(64, num_labels)
    )
    head_trainable, _ = count_parameters(classifier)
    print(f"{'Classifier Head':<25} | {format_number(head_trainable):<15}")
    print("-" * 80)

    # 3. Fusion Methods
    NO_PROJ_METHODS = ['concat', 'mlp', 'mixture_of_experts', 'gated', 'cross_attention', 'grouped_query_attention', 'flash_attention']
    FUSION_METHODS = ['concat', 'infersent', 'gated', 'cross_attention', 'self_attention', 'max_pooling', 'mean_pooling', 'weighted_sum', 'mlp', 'mixture_of_experts', 'grouped_query_attention', 'flash_attention']

    print(f"{'FUSION METHOD':<25} | {'FUSION (P)':<12} | {'TOTAL TRAINABLE':<20}")
    print(f"{'':<25} | {'':<12} | {'(Enc+Dec+Fusion+Head)':<20}")
    print("-" * 80)

    # Base trainable before fusion
    base_trainable = enc_trainable + dec_trainable + head_trainable

    for method in FUSION_METHODS:
        decoder_proj_params = 0
        if method in NO_PROJ_METHODS:
            if method == 'concat': fusion = ConcatFusion(encoder_hidden, decoder_hidden, fusion_output_dim)
            elif method == 'mlp': fusion = MLPFusion(encoder_hidden, decoder_hidden, fusion_output_dim)
            elif method == 'gated': fusion = GatedFusion(encoder_hidden, decoder_hidden, fusion_output_dim)
            elif method == 'mixture_of_experts': fusion = MixtureOfExpertsFusion(encoder_hidden, decoder_hidden, fusion_output_dim)
            elif method == 'cross_attention': fusion = CrossAttentionFusion(encoder_hidden, decoder_hidden, fusion_output_dim)
            elif method == 'grouped_query_attention': fusion = GroupedQueryAttentionFusion(encoder_hidden, decoder_hidden, fusion_output_dim)
            elif method == 'flash_attention': fusion = FlashAttentionFusion(encoder_hidden, decoder_hidden, fusion_output_dim)
        else:
            proj_layer = nn.Linear(decoder_hidden, encoder_hidden, bias=False)
            decoder_proj_params = count_parameters(proj_layer)[0]
            common_dim = encoder_hidden
            if method == 'infersent': fusion = InferSentFusion(common_dim, fusion_output_dim)
            elif method == 'max_pooling': fusion = MaxPoolingFusion(common_dim, fusion_output_dim)
            elif method == 'mean_pooling': fusion = MeanPoolingFusion(common_dim, fusion_output_dim)
            elif method == 'weighted_sum': fusion = WeightedSumFusion(common_dim, fusion_output_dim)
            elif method == 'self_attention': fusion = SelfAttentionFusion(common_dim, fusion_output_dim, num_heads=2)

        fusion_trainable, _ = count_parameters(fusion)
        total_fusion_module = fusion_trainable + decoder_proj_params
        grand_total_trainable = base_trainable + total_fusion_module
        
        print(f"{method:<25} | {format_number(total_fusion_module):<12} | {format_number(grand_total_trainable):<20} ({grand_total_trainable:,})")

    print("="*80)
    print("Done.", file=sys.stderr)

if __name__ == "__main__":
    main()
