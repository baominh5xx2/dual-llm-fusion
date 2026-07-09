#!/usr/bin/env python3
"""
Main entry point for ViHLM training and evaluation
"""
import argparse
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from huggingface_hub import login

from src.config import (
    HF_TOKEN, DEFAULT_TRAIN_CONFIG, DEFAULT_MODEL_CONFIG, DATASET_PATHS, OUTPUT_DIR
)
from src.data_loader import load_dataset_by_name, get_label_map
from src.tokenizer_utils import setup_tokenizers
from src.dataset import DualEncoderDecoderDataset, EncoderOnlyDataset, DecoderOnlyDataset
from src.model import ViHLM, EncoderOnlyModel, DecoderOnlyModel
from src.trainer import Trainer
from src.evaluator import Evaluator
from src.inference import InferenceEngine
from src.utils import collate_fn, collate_fn_encoder_only, collate_fn_decoder_only


def parse_args():
    """Parse command line arguments"""
    parser = argparse.ArgumentParser(description='ViHLM: Vietnamese Hybrid Language Model for NLI')
    
    # Dataset arguments
    parser.add_argument('--dataset', type=str, default='vianli',
                       choices=['vianli', 'vinli', 'vimednli', 'vlsp2021', 'mock'],
                       help='Dataset to use')
    parser.add_argument('--model_type', type=str, default='qwen',
                       choices=['gemma', 'llama', 'qwen'],
                       help='Model type for prompts')
    parser.add_argument('--model_mode', type=str, default='hybrid',
                       choices=['hybrid', 'encoder_only', 'decoder_only'],
                       help='Model mode: hybrid (encoder+decoder), encoder_only, or decoder_only')
    
    # Model arguments
    parser.add_argument('--encoder_model', type=str, default=None,
                       help='HuggingFace model name for encoder (default: Fsoft-AIC/videberta-base)')
    parser.add_argument('--decoder_model', type=str, default=None,
                       help='HuggingFace model name for decoder (default: Qwen/Qwen3-4B-Instruct-2507)')
    parser.add_argument('--fusion_method', type=str, default='concat',
                       choices=ViHLM.FUSION_METHODS,
                       help='Fusion method to use')
    parser.add_argument('--encoder_pooling', type=str, default='mean',
                       choices=ViHLM.ENCODER_POOLING,
                       help='Encoder pooling strategy')
    parser.add_argument('--decoder_pooling', type=str, default='mean',
                       choices=ViHLM.DECODER_POOLING,
                       help='Decoder pooling strategy')
    parser.add_argument('--num_labels', type=int, default=3,
                       help='Number of labels')
    parser.add_argument('--lora_rank', type=int, default=32,
                       help='LoRA rank')
    parser.add_argument('--dropout_rate', type=float, default=0.15,
                       help='Dropout rate')
    parser.add_argument('--num_heads', type=int, default=DEFAULT_MODEL_CONFIG.get('num_heads', 8),
                       help='Number of attention heads (for cross/flash/grouped attention fusions)')
    parser.add_argument('--num_heads_self_attention', type=int, default=DEFAULT_MODEL_CONFIG.get('num_heads_self_attention', 4),
                       help='Number of attention heads for self_attention fusion')
    parser.add_argument('--num_kv_groups', type=int, default=DEFAULT_MODEL_CONFIG.get('num_kv_groups', 4),
                       help='Number of KV groups for grouped_query_attention fusion')
    parser.add_argument('--min_head_dim', type=int, default=DEFAULT_MODEL_CONFIG.get('min_head_dim', 32),
                       help='Minimum per-head dimension used for auto head selection (where supported)')
    parser.add_argument('--moe_num_experts', type=int, default=4,
                       help='Number of experts for Mixture of Experts fusion (default: 4)')
    parser.add_argument('--moe_top_k', type=int, default=2,
                       help='Top-K experts to select in MoE (default: 2)')
    parser.add_argument('--moe_noise_std', type=float, default=1.0,
                       help='Noise standard deviation for MoE gating (default: 1.0)')
    parser.add_argument('--moe_aux_loss_weight', type=float, default=0.01,
                       help='Weight for MoE auxiliary loss (load balancing, default: 0.01)')
    
    # Training arguments (defaults optimized for encoder-only NLI)
    parser.add_argument('--batch_size', type=int, default=16,
                       help='Batch size')
    parser.add_argument('--num_epochs', type=int, default=10,
                       help='Number of epochs')
    parser.add_argument('--learning_rate', type=float, default=1e-5,
                       help='Learning rate')
    parser.add_argument('--weight_decay', type=float, default=0.01,
                       help='Weight decay')
    parser.add_argument('--adam_epsilon', type=float, default=1e-8,
                       help='Adam epsilon for numerical stability')
    parser.add_argument('--warmup_ratio', type=float, default=0.05,
                       help='Warmup ratio (fraction of total training steps)')
    parser.add_argument('--max_grad_norm', type=float, default=1.0,
                       help='Max gradient norm for clipping')
    parser.add_argument('--patience', type=int, default=10,
                       help='Early stopping patience')
    parser.add_argument('--max_len', type=int, default=512,
                       help='Maximum sequence length')
    
    # Other arguments
    parser.add_argument('--device', type=str, default=None,
                       help='Device to use (cuda/cpu). Auto-detect if not specified')
    parser.add_argument('--output_dir', type=str, default=None,
                       help='Output directory for saving models')
    parser.add_argument('--skip_training', action='store_true',
                       help='Skip training and only evaluate')
    parser.add_argument('--model_path', type=str, default='best_model.pt',
                       help='Path to model checkpoint for evaluation')
    parser.add_argument('--use_amp', action='store_true',
                       help='Use Automatic Mixed Precision (AMP) with BF16 for H200/FP16 otherwise')
    parser.add_argument('--dataloader_num_workers', type=int, default=4,
                       help='Number of DataLoader workers (default: 4, recommended: 4-8 for H200)')
    parser.add_argument('--dataloader_pin_memory', action='store_true', default=True,
                       help='Pin memory in DataLoader for faster GPU transfer (default: True)')
    parser.add_argument('--save_predictions', action='store_true',
                       help='Save per-sample predictions with probabilities (for soft voting)')
    parser.add_argument('--seed', type=int, default=42,
                       help='Random seed for reproducibility')
    
    return parser.parse_args()


from transformers import set_seed

def main():
    args = parse_args()
    
    # Set random seed
    set_seed(args.seed)
    print(f"Set random seed to: {args.seed}")
    
    # Setup device
    if args.device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    print(f"Using device: {device}")
    print(f"Model mode: {args.model_mode}")
    
    # Print optimization settings
    if args.use_amp:
        if torch.cuda.is_available() and torch.cuda.is_bf16_supported():
            print("✓ Mixed Precision: BF16 (native support for H200/A100)")
        else:
            print("✓ Mixed Precision: FP16")
    print(f"✓ DataLoader: num_workers={args.dataloader_num_workers}, pin_memory={args.dataloader_pin_memory}")
    
    # Login to HuggingFace
    try:
        login(token=HF_TOKEN)
        print("✓ Logged in to HuggingFace")
    except Exception as e:
        print(f"Warning: Could not login to HuggingFace: {e}")
    
    # Load dataset
    print(f"\nLoading dataset: {args.dataset}")
    train_data, val_data, test_data = load_dataset_by_name(args.dataset)
    label_map = get_label_map(args.dataset)
    
    # Model names
    encoder_model_name = args.encoder_model or "Fsoft-AIC/videberta-base"
    decoder_model_name = args.decoder_model or "Qwen/Qwen3-4B-Instruct-2507"
    
    # Setup tokenizers based on model mode
    print("Setting up tokenizers...")
    if args.model_mode == 'encoder_only':
        encoder_tokenizer, _ = setup_tokenizers(
            encoder_model=args.encoder_model,
            decoder_model=None  # Not needed for encoder-only
        )
        decoder_tokenizer = None
    elif args.model_mode == 'decoder_only':
        _, decoder_tokenizer = setup_tokenizers(
            encoder_model=None,  # Not needed for decoder-only
            decoder_model=args.decoder_model
        )
        encoder_tokenizer = None
    else:  # hybrid
        encoder_tokenizer, decoder_tokenizer = setup_tokenizers(
            encoder_model=args.encoder_model,
            decoder_model=args.decoder_model
        )
    
    # Create datasets based on model mode
    print("Creating datasets...")
    if args.model_mode == 'encoder_only':
        train_dataset = EncoderOnlyDataset(
            encoder_tokenizer, train_data,
            task=args.dataset, max_len=args.max_len, 
            label_map=label_map, encoder_model_name=encoder_model_name
        )
        val_dataset = EncoderOnlyDataset(
            encoder_tokenizer, val_data,
            task=args.dataset, max_len=args.max_len,
            label_map=label_map, encoder_model_name=encoder_model_name
        )
        test_dataset = EncoderOnlyDataset(
            encoder_tokenizer, test_data,
            task=args.dataset, max_len=args.max_len,
            label_map=label_map, encoder_model_name=encoder_model_name
        )
        current_collate_fn = collate_fn_encoder_only
        
    elif args.model_mode == 'decoder_only':
        train_dataset = DecoderOnlyDataset(
            decoder_tokenizer, train_data,
            task=args.dataset, model_type=args.model_type,
            max_len=args.max_len, label_map=label_map
        )
        val_dataset = DecoderOnlyDataset(
            decoder_tokenizer, val_data,
            task=args.dataset, model_type=args.model_type,
            max_len=args.max_len, label_map=label_map
        )
        test_dataset = DecoderOnlyDataset(
            decoder_tokenizer, test_data,
            task=args.dataset, model_type=args.model_type,
            max_len=args.max_len, label_map=label_map
        )
        current_collate_fn = collate_fn_decoder_only
        
    else:  # hybrid
        train_dataset = DualEncoderDecoderDataset(
            encoder_tokenizer, decoder_tokenizer, train_data,
            task=args.dataset, model_type=args.model_type,
            max_len=args.max_len, label_map=label_map,
            encoder_model_name=encoder_model_name
        )
        val_dataset = DualEncoderDecoderDataset(
            encoder_tokenizer, decoder_tokenizer, val_data,
            task=args.dataset, model_type=args.model_type,
            max_len=args.max_len, label_map=label_map,
            encoder_model_name=encoder_model_name
        )
        test_dataset = DualEncoderDecoderDataset(
            encoder_tokenizer, decoder_tokenizer, test_data,
            task=args.dataset, model_type=args.model_type,
            max_len=args.max_len, label_map=label_map,
            encoder_model_name=encoder_model_name
        )
        current_collate_fn = collate_fn
    
    # Create DataLoaders with optimization for H200
    train_loader = DataLoader(
        train_dataset, 
        batch_size=args.batch_size, 
        shuffle=True, 
        collate_fn=current_collate_fn,
        num_workers=args.dataloader_num_workers,
        pin_memory=args.dataloader_pin_memory,
        persistent_workers=True if args.dataloader_num_workers > 0 else False
    )
    val_loader = DataLoader(
        val_dataset, 
        batch_size=args.batch_size, 
        shuffle=False, 
        collate_fn=current_collate_fn,
        num_workers=args.dataloader_num_workers,
        pin_memory=args.dataloader_pin_memory,
        persistent_workers=True if args.dataloader_num_workers > 0 else False
    )
    test_loader = DataLoader(
        test_dataset, 
        batch_size=args.batch_size, 
        shuffle=False, 
        collate_fn=current_collate_fn,
        num_workers=args.dataloader_num_workers,
        pin_memory=args.dataloader_pin_memory,
        persistent_workers=True if args.dataloader_num_workers > 0 else False
    )
    
    # Initialize model based on mode
    print(f"\nInitializing model ({args.model_mode}):")
    
    if args.model_mode == 'encoder_only':
        print(f"  Encoder: {encoder_model_name}")
        print(f"  Encoder pooling: {args.encoder_pooling}")
        model = EncoderOnlyModel(
            num_labels=args.num_labels,
            dropout_rate=args.dropout_rate,
            encoder_pooling=args.encoder_pooling,
            encoder_model=args.encoder_model
        ).to(device)  # Encoder-only can be moved to device normally
        
    elif args.model_mode == 'decoder_only':
        print(f"  Decoder: {decoder_model_name}")
        print(f"  Decoder pooling: {args.decoder_pooling}")
        print(f"  LoRA rank: {args.lora_rank}")
        print(f"  Quantization: 4-bit (NF4)")
        model = DecoderOnlyModel(
            num_labels=args.num_labels,
            lora_rank=args.lora_rank,
            dropout_rate=args.dropout_rate,
            decoder_pooling=args.decoder_pooling,
            decoder_model=args.decoder_model
        )
        model.classifier = model.classifier.to(device)
        model.decoder_pooler = model.decoder_pooler.to(device)
        
    else:  # hybrid
        print(f"  Encoder: {encoder_model_name}")
        print(f"  Decoder: {decoder_model_name}")
        print(f"  Fusion method: {args.fusion_method}")
        print(f"  Encoder pooling: {args.encoder_pooling}")
        print(f"  Decoder pooling: {args.decoder_pooling}")
        print(f"  Quantization: 4-bit (NF4)")
        if args.fusion_method in ['cross_attention', 'grouped_query_attention']:
            print(f"  Num heads: {args.num_heads}")
        if args.fusion_method == 'self_attention':
            print(f"  Num heads (self-attention): {args.num_heads_self_attention}")
        if args.fusion_method == 'grouped_query_attention':
            print(f"  Num KV groups: {args.num_kv_groups}")
        model = ViHLM(
            num_labels=args.num_labels,
            lora_rank=args.lora_rank,
            dropout_rate=args.dropout_rate,
            fusion_method=args.fusion_method,
            encoder_pooling=args.encoder_pooling,
            decoder_pooling=args.decoder_pooling,
            num_heads=args.num_heads,
            num_heads_self_attention=args.num_heads_self_attention,
            num_kv_groups=args.num_kv_groups,
            min_head_dim=args.min_head_dim,
            moe_num_experts=args.moe_num_experts,
            moe_top_k=args.moe_top_k,
            moe_noise_std=args.moe_noise_std,
            moe_aux_loss_weight=args.moe_aux_loss_weight,
            encoder_model=args.encoder_model,
            decoder_model=args.decoder_model
        )
        # Move encoder and other components to device (decoder is already on GPU via device_map)
        # Move encoder, fusion, and classifier to device (decoder already on GPU via device_map)
        model.encoder = model.encoder.to(device)
        model.encoder_pooler = model.encoder_pooler.to(device)
        model.decoder_pooler = model.decoder_pooler.to(device)
        model.classifier = model.classifier.to(device)
        model.fusion = model.fusion.to(device)
        if hasattr(model, 'decoder_proj') and not isinstance(model.decoder_proj, nn.Identity):
            model.decoder_proj = model.decoder_proj.to(device)
    
    # Get label names based on dataset
    if args.dataset == 'vlsp2021':
        label_names = ['agree', 'disagree', 'neutral']
    else:
        label_names = ['entailment', 'neutral', 'contradiction']
    
    # Prepare configuration dict for CSV logging
    config = {
        'dataset': args.dataset,
        'model_mode': args.model_mode,
        'encoder_model': encoder_model_name if args.model_mode != 'decoder_only' else 'N/A',
        'decoder_model': decoder_model_name if args.model_mode != 'encoder_only' else 'N/A',
        'fusion_method': args.fusion_method if args.model_mode == 'hybrid' else 'N/A',
        'encoder_pooling': args.encoder_pooling if args.model_mode != 'decoder_only' else 'N/A',
        'decoder_pooling': args.decoder_pooling if args.model_mode != 'encoder_only' else 'N/A',
        'lora_rank': args.lora_rank if args.model_mode != 'encoder_only' else 'N/A',
        'batch_size': args.batch_size,
        'learning_rate': args.learning_rate,
        'num_epochs': args.num_epochs,
        'dropout_rate': args.dropout_rate,
        'num_heads': args.num_heads if args.fusion_method in ['cross_attention', 'grouped_query_attention', 'flash_attention'] else 'N/A',
        'num_heads_self_attn': args.num_heads_self_attention if args.fusion_method == 'self_attention' else 'N/A',
        'min_head_dim': args.min_head_dim,
        'weight_decay': args.weight_decay,
        'warmup_ratio': args.warmup_ratio,
        'max_grad_norm': args.max_grad_norm,
        'patience': args.patience,
        'max_len': args.max_len,
        'adam_epsilon': args.adam_epsilon,
        'use_amp': args.use_amp,
        'dataloader_num_workers': args.dataloader_num_workers,
        'dataloader_pin_memory': args.dataloader_pin_memory
    }
    
    # Print full configuration
    print("\n" + "="*80)
    print("FULL CONFIGURATION")
    print("="*80)
    
    # Model Architecture
    print("\n📦 MODEL ARCHITECTURE:")
    print(f"  {'Model Mode':<25}: {args.model_mode}")
    if args.model_mode != 'decoder_only':
        print(f"  {'Encoder Model':<25}: {encoder_model_name}")
        print(f"  {'Encoder Pooling':<25}: {args.encoder_pooling}")
    if args.model_mode != 'encoder_only':
        print(f"  {'Decoder Model':<25}: {decoder_model_name}")
        print(f"  {'Decoder Pooling':<25}: {args.decoder_pooling}")
        print(f"  {'LoRA Rank':<25}: {args.lora_rank}")
    if args.model_mode == 'hybrid':
        print(f"  {'Fusion Method':<25}: {args.fusion_method}")
        if args.fusion_method in ['cross_attention', 'grouped_query_attention', 'flash_attention']:
            print(f"  {'Num Heads':<25}: {args.num_heads}")
        if args.fusion_method == 'self_attention':
            print(f"  {'Num Heads (Self-Attn)':<25}: {args.num_heads_self_attention}")
        if args.fusion_method == 'grouped_query_attention':
            print(f"  {'Num KV Groups':<25}: {args.num_kv_groups}")
        if args.fusion_method == 'mixture_of_experts':
            print(f"  {'MoE Num Experts':<25}: {args.moe_num_experts}")
            print(f"  {'MoE Top-K':<25}: {args.moe_top_k}")
            print(f"  {'MoE Noise Std':<25}: {args.moe_noise_std}")
            print(f"  {'MoE Aux Loss Weight':<25}: {args.moe_aux_loss_weight}")
    print(f"  {'Num Labels':<25}: {args.num_labels}")
    print(f"  {'Dropout Rate':<25}: {args.dropout_rate}")
    
    # Training Hyperparameters
    print("\n🎯 TRAINING HYPERPARAMETERS:")
    print(f"  {'Dataset':<25}: {args.dataset}")
    print(f"  {'Batch Size':<25}: {args.batch_size}")
    print(f"  {'Num Epochs':<25}: {args.num_epochs}")
    print(f"  {'Max Sequence Length':<25}: {args.max_len}")
    print(f"  {'Early Stopping Patience':<25}: {args.patience}")
    
    # Optimizer Settings
    print("\n⚙️ OPTIMIZER SETTINGS:")
    print(f"  {'Learning Rate':<25}: {args.learning_rate}")
    print(f"  {'Weight Decay':<25}: {args.weight_decay}")
    print(f"  {'Adam Epsilon':<25}: {args.adam_epsilon}")
    print(f"  {'Warmup Ratio':<25}: {args.warmup_ratio}")
    print(f"  {'Max Grad Norm':<25}: {args.max_grad_norm}")
    
    # Performance Optimization
    print("\n🚀 PERFORMANCE OPTIMIZATION:")
    print(f"  {'Mixed Precision (AMP)':<25}: {args.use_amp}")
    print(f"  {'DataLoader Workers':<25}: {args.dataloader_num_workers}")
    print(f"  {'Pin Memory':<25}: {args.dataloader_pin_memory}")
    
    # Dataset Stats
    print("\n📊 DATASET STATISTICS:")
    print(f"  {'Train Samples':<25}: {len(train_dataset)}")
    print(f"  {'Validation Samples':<25}: {len(val_dataset)}")
    print(f"  {'Test Samples':<25}: {len(test_dataset)}")
    print(f"  {'Train Batches':<25}: {len(train_loader)}")
    print(f"  {'Label Names':<25}: {label_names}")
    
    print("\n" + "="*80)
    
    # Training
    if not args.skip_training:
        print("\n" + "="*80)
        print("STARTING TRAINING")
        print("="*80)
        trainer = Trainer(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            device=device,
            learning_rate=args.learning_rate,
            weight_decay=args.weight_decay,
            num_epochs=args.num_epochs,
            warmup_ratio=args.warmup_ratio,
            max_grad_norm=args.max_grad_norm,
            patience=args.patience,
            label_names=label_names,
            output_dir=args.output_dir,
            config=config,
            model_mode=args.model_mode,
            adam_epsilon=args.adam_epsilon,
            use_amp=args.use_amp
        )
        efficiency_metrics, best_f1_macro = trainer.train()
        model_path = trainer.best_model_path
    else:
        model_path = args.model_path
    
    # Evaluation
    print("\n" + "="*80)
    print("STARTING EVALUATION")
    print("="*80)
    evaluator = Evaluator(
        model=model,
        test_loader=test_loader,
        device=device,
        label_names=label_names,
        output_dir=args.output_dir,
        config=config,
        model_mode=args.model_mode
    )
    results = evaluator.evaluate(model_path=model_path)
    
    # Inference with probabilities (for soft voting ensemble)
    if hasattr(args, 'save_predictions') and args.save_predictions:
        print("\n" + "="*80)
        print("SAVING PER-SAMPLE PREDICTIONS WITH PROBABILITIES")
        print("="*80)
        inference_engine = InferenceEngine(
            model=model,
            test_loader=test_loader,
            device=device,
            label_names=label_names,
            output_dir=args.output_dir,
            config=config,
            model_mode=args.model_mode
        )
        predictions_df, predictions_path = inference_engine.predict_with_probabilities(
            model_path=None  # Model already loaded
        )
        print(f"\n✓ Predictions saved to: {predictions_path}")
        print("  Use for soft voting: python scripts/soft_voting.py --input_files <csv1> <csv2> --output ensemble.csv")
    
    print("\n✓ Training and evaluation completed!")


if __name__ == "__main__":
    main()

