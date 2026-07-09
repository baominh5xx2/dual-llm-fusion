"""
Inference module for per-sample predictions with probabilities
Outputs CSV with sample-level predictions for soft voting ensemble
"""
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm
import pandas as pd
from datetime import datetime
from pathlib import Path


class InferenceEngine:
    """Inference engine with probability outputs for soft voting"""
    
    def __init__(self, model, test_loader, device, label_names=None, output_dir=None, 
                 config=None, model_mode='hybrid'):
        self.model = model
        self.test_loader = test_loader
        self.device = device
        self.label_names = label_names or ['entailment', 'neutral', 'contradiction']
        self.config = config or {}
        self.model_mode = model_mode
        
        # Setup output directory
        if output_dir is None:
            from src.config import OUTPUT_DIR
            output_dir = OUTPUT_DIR
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
    
    def predict_with_probabilities(self, model_path=None, output_name=None):
        """
        Run inference and output per-sample predictions with probabilities
        
        Args:
            model_path: Path to model checkpoint
            output_name: Optional name for output file (default: auto-generated)
        
        Returns:
            DataFrame with predictions and probabilities
        """
        # Load model checkpoint if provided
        if model_path:
            print(f"\n{'='*80}")
            print("LOADING MODEL CHECKPOINT")
            print(f"{'='*80}")
            print(f"Loading from: {model_path}")
            
            checkpoint = torch.load(model_path, map_location=self.device)
            state_dict = checkpoint['model_state_dict']
            
            # Filter and load state dict (handle 4-bit quantization)
            if self.model_mode in ['decoder_only', 'hybrid']:
                filtered_state_dict = {}
                for key, value in state_dict.items():
                    if any(skip in key for skip in ['absmax', 'quant_map', 'quant_state', 'nested_']):
                        continue
                    filtered_state_dict[key] = value
                self.model.load_state_dict(filtered_state_dict, strict=False)
            else:
                self.model.load_state_dict(state_dict, strict=False)
            
            print(f"✓ Model loaded successfully")
            print(f"{'='*80}\n")
        
        self.model.eval()
        
        print(f"\n{'='*80}")
        print("RUNNING INFERENCE WITH PROBABILITIES")
        print(f"{'='*80}\n")
        
        all_predictions = []
        all_labels = []
        all_probs = []
        sample_idx = 0
        
        with torch.no_grad():
            pbar = tqdm(self.test_loader, desc="Inference")
            for batch in pbar:
                # Forward pass based on model mode
                if self.model_mode == 'encoder_only':
                    output = self.model(
                        input_ids_enc=batch['input_ids_encoder'].to(self.device),
                        attention_mask_enc=batch['attention_mask_encoder'].to(self.device)
                    )
                elif self.model_mode == 'decoder_only':
                    output = self.model(
                        input_ids_dec=batch['input_ids_decoder'].to(self.device),
                        attention_mask_dec=batch['attention_mask_decoder'].to(self.device)
                    )
                else:  # hybrid
                    output = self.model(
                        input_ids_enc=batch['input_ids_encoder'].to(self.device),
                        attention_mask_enc=batch['attention_mask_encoder'].to(self.device),
                        input_ids_dec=batch['input_ids_decoder'].to(self.device),
                        attention_mask_dec=batch['attention_mask_decoder'].to(self.device)
                    )
                
                logits = output['logits']
                
                # Get probabilities using softmax
                probs = F.softmax(logits, dim=1)
                
                # Get predictions
                preds = torch.argmax(logits, dim=1)
                labels = batch['label'].to(self.device)
                
                # Store results
                batch_size = preds.size(0)
                for i in range(batch_size):
                    all_predictions.append(preds[i].item())
                    all_labels.append(labels[i].item())
                    all_probs.append(probs[i].cpu().numpy())
                    sample_idx += 1
        
        # Create DataFrame with results
        results_data = {
            'sample_id': list(range(len(all_predictions))),
            'true_label': all_labels,
            'true_label_name': [self.label_names[l] for l in all_labels],
            'pred_label': all_predictions,
            'pred_label_name': [self.label_names[p] for p in all_predictions],
            'correct': [1 if p == l else 0 for p, l in zip(all_predictions, all_labels)]
        }
        
        # Add probability columns for each class
        for i, label_name in enumerate(self.label_names):
            results_data[f'prob_{label_name}'] = [prob[i] for prob in all_probs]
        
        results_df = pd.DataFrame(results_data)
        
        # Calculate metrics
        accuracy = results_df['correct'].mean() * 100
        
        # Generate output filename
        if output_name:
            filename = f"{output_name}.csv"
        else:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            dataset = self.config.get('dataset', 'unknown')
            model_mode = self.config.get('model_mode', 'hybrid')
            fusion = self.config.get('fusion_method', 'none')
            
            if model_mode == 'hybrid' and fusion != 'none':
                filename = f"predictions_{dataset}_{model_mode}_{fusion}_{timestamp}.csv"
            else:
                filename = f"predictions_{dataset}_{model_mode}_{timestamp}.csv"
        
        # Save to CSV
        output_path = self.output_dir / filename
        results_df.to_csv(output_path, index=False)
        
        # Print summary
        print(f"\n{'='*80}")
        print("INFERENCE RESULTS SUMMARY")
        print(f"{'='*80}")
        print(f"Total Samples:     {len(all_predictions)}")
        print(f"Correct:           {results_df['correct'].sum()}")
        print(f"Accuracy:          {accuracy:.2f}%")
        print(f"\nPer-class accuracy:")
        for label_name in self.label_names:
            class_samples = results_df[results_df['true_label_name'] == label_name]
            if len(class_samples) > 0:
                class_acc = class_samples['correct'].mean() * 100
                print(f"  {label_name}: {class_acc:.2f}% ({class_samples['correct'].sum()}/{len(class_samples)})")
        
        print(f"\n✓ Results saved to: {output_path}")
        print(f"{'='*80}\n")
        
        # Show sample output
        print("Sample output (first 5 rows):")
        print(results_df.head().to_string(index=False))
        print()
        
        return results_df, output_path


def run_inference(args):
    """Run inference with command-line arguments"""
    import torch
    from torch.utils.data import DataLoader
    
    from src.data_loader import load_dataset_by_name, get_label_map
    from src.tokenizer_utils import setup_tokenizers
    from src.config import LABEL_MAPS
    from src.utils import collate_fn, collate_fn_encoder_only, collate_fn_decoder_only
    
    # Determine device
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    print(f"Using device: {device}")
    
    # Load dataset
    print(f"\nLoading dataset: {args.dataset}")
    train_data, val_data, test_data = load_dataset_by_name(args.dataset)
    label_map = get_label_map(args.dataset)
    label_names = list(label_map.keys())
    print(f"Test samples: {len(test_data)}")
    
    # Setup tokenizers and create dataset based on model mode
    if args.model_mode == 'encoder_only':
        from src.dataset import EncoderOnlyDataset
        encoder_tokenizer, _ = setup_tokenizers(
            encoder_model=args.encoder_model,
            decoder_model=args.decoder_model
        )
        test_dataset = EncoderOnlyDataset(
            encoder_tokenizer=encoder_tokenizer,
            data=test_data,
            task=args.dataset,
            max_len=args.max_len,
            label_map=label_map,
            encoder_model_name=args.encoder_model
        )
        test_loader = DataLoader(test_dataset, batch_size=args.batch_size, 
                                 shuffle=False, collate_fn=collate_fn_encoder_only)
        
        # Create model
        from src.model import EncoderOnlyModel
        model = EncoderOnlyModel(
            num_labels=args.num_labels,
            dropout_rate=args.dropout_rate,
            encoder_pooling=args.encoder_pooling,
            encoder_model=args.encoder_model
        )
        
    elif args.model_mode == 'decoder_only':
        from src.dataset import DecoderOnlyDataset
        _, decoder_tokenizer = setup_tokenizers(
            encoder_model=args.encoder_model,
            decoder_model=args.decoder_model
        )
        test_dataset = DecoderOnlyDataset(
            decoder_tokenizer=decoder_tokenizer,
            data=test_data,
            task=args.dataset,
            model_type=args.model_type,
            max_len=args.max_len,
            label_map=label_map
        )
        test_loader = DataLoader(test_dataset, batch_size=args.batch_size, 
                                 shuffle=False, collate_fn=collate_fn_decoder_only)
        
        # Create model
        from src.model import DecoderOnlyModel
        model = DecoderOnlyModel(
            num_labels=args.num_labels,
            lora_rank=args.lora_rank,
            dropout_rate=args.dropout_rate,
            decoder_pooling=args.decoder_pooling,
            decoder_model=args.decoder_model
        )
        
    else:  # hybrid
        from src.dataset import DualEncoderDecoderDataset
        encoder_tokenizer, decoder_tokenizer = setup_tokenizers(
            encoder_model=args.encoder_model,
            decoder_model=args.decoder_model
        )
        test_dataset = DualEncoderDecoderDataset(
            encoder_tokenizer=encoder_tokenizer,
            decoder_tokenizer=decoder_tokenizer,
            data=test_data,
            task=args.dataset,
            model_type=args.model_type,
            max_len=args.max_len,
            label_map=label_map,
            encoder_model_name=args.encoder_model
        )
        test_loader = DataLoader(test_dataset, batch_size=args.batch_size, 
                                 shuffle=False, collate_fn=collate_fn)
        
        # Create model
        from src.model import ViHLM
        model = ViHLM(
            num_labels=args.num_labels,
            lora_rank=args.lora_rank,
            dropout_rate=args.dropout_rate,
            fusion_method=args.fusion_method,
            encoder_pooling=args.encoder_pooling,
            decoder_pooling=args.decoder_pooling,
            num_heads=args.num_heads,
            encoder_model=args.encoder_model,
            decoder_model=args.decoder_model
        )
    
    # Prepare config for logging
    config = {
        'dataset': args.dataset,
        'model_mode': args.model_mode,
        'encoder_model': args.encoder_model,
        'decoder_model': args.decoder_model,
        'fusion_method': args.fusion_method if args.model_mode == 'hybrid' else 'N/A',
        'model_type': args.model_type,
        'batch_size': args.batch_size,
        'max_len': args.max_len
    }
    
    # Create inference engine and run
    engine = InferenceEngine(
        model=model,
        test_loader=test_loader,
        device=device,
        label_names=label_names,
        output_dir=args.output_dir,
        config=config,
        model_mode=args.model_mode
    )
    
    results_df, output_path = engine.predict_with_probabilities(
        model_path=args.model_path,
        output_name=args.output_name
    )
    
    return results_df, output_path


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="ViHLM Inference with Probabilities")
    
    # Dataset arguments
    parser.add_argument("--dataset", type=str, default="vianli",
                        choices=["vianli", "vinli", "vimednli", "vlsp2021", "mock"])
    parser.add_argument("--model_type", type=str, default="qwen",
                        choices=["gemma", "llama", "qwen"])
    parser.add_argument("--model_mode", type=str, default="hybrid",
                        choices=["hybrid", "encoder_only", "decoder_only"])
    
    # Model arguments
    parser.add_argument("--encoder_model", type=str, default="Fsoft-AIC/videberta-base")
    parser.add_argument("--decoder_model", type=str, default="Qwen/Qwen3-4B-Instruct-2507")
    parser.add_argument("--fusion_method", type=str, default="concat")
    parser.add_argument("--encoder_pooling", type=str, default="mean")
    parser.add_argument("--decoder_pooling", type=str, default="mean")
    parser.add_argument("--num_labels", type=int, default=3)
    parser.add_argument("--lora_rank", type=int, default=16)
    parser.add_argument("--dropout_rate", type=float, default=0.05)
    parser.add_argument("--num_heads", type=int, default=2)
    
    # Inference arguments
    parser.add_argument("--model_path", type=str, required=True,
                        help="Path to model checkpoint")
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--max_len", type=int, default=512)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--output_dir", type=str, default="outputs")
    parser.add_argument("--output_name", type=str, default=None,
                        help="Custom output filename (without .csv)")
    
    args = parser.parse_args()
    run_inference(args)
