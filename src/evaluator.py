"""
Evaluation utilities for test set
"""
import torch
from tqdm import tqdm
from sklearn.metrics import classification_report, confusion_matrix, f1_score
import time
import pandas as pd
from datetime import datetime
from pathlib import Path
import matplotlib
matplotlib.use('Agg')  # non-interactive backend, safe for servers
import matplotlib.pyplot as plt

from src.utils import estimate_flops


class Evaluator:
    """Evaluator class for test evaluation (supports hybrid, encoder_only, decoder_only modes)"""
    
    def __init__(self, model, test_loader, device, label_names=None, output_dir=None, config=None, model_mode='hybrid'):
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
    
    def evaluate(self, model_path=None):
        """Evaluate on test set"""
        if model_path:
            print(f"\n{'='*80}")
            print("LOADING MODEL CHECKPOINT")
            print(f"{'='*80}")
            print(f"Loading from: {model_path}")
            
            checkpoint = torch.load(model_path, map_location=self.device)
            state_dict = checkpoint['model_state_dict']
            
            # Try to detect model_mode from checkpoint if available
            saved_model_mode = checkpoint.get('model_mode', None)
            saved_config = checkpoint.get('config', {})
            
            if saved_model_mode:
                if saved_model_mode != self.model_mode:
                    print(f"\n⚠️  WARNING: Model mode mismatch detected!")
                    print(f"   Checkpoint was saved with model_mode: {saved_model_mode}")
                    print(f"   Current model_mode: {self.model_mode}")
                    print(f"   This may cause evaluation to fail!")
                    print(f"   Recommendation: Re-run with --model_mode {saved_model_mode}")
                    print()
                else:
                    print(f"✓ Model mode matches: {self.model_mode}")
            
            # Also detect from state_dict keys as fallback
            state_dict_keys = list(state_dict.keys())
            has_encoder = any('encoder' in k and 'pooler' not in k for k in state_dict_keys)
            has_decoder = any('decoder' in k and 'pooler' not in k and 'proj' not in k for k in state_dict_keys)
            has_fusion = any('fusion' in k for k in state_dict_keys)
            
            detected_from_keys = None
            if has_encoder and has_decoder and has_fusion:
                detected_from_keys = 'hybrid'
            elif has_encoder and not has_decoder:
                detected_from_keys = 'encoder_only'
            elif has_decoder and not has_encoder:
                detected_from_keys = 'decoder_only'
            
            if detected_from_keys and detected_from_keys != self.model_mode:
                print(f"⚠️  Detected model_mode from state_dict keys: {detected_from_keys}")
                print(f"   Current model_mode: {self.model_mode}")
                if not saved_model_mode:  # Only warn if checkpoint doesn't have model_mode saved
                    print(f"   Recommendation: Use --model_mode {detected_from_keys}")
                    print()
            
            # Get all parameter names from current model
            model_param_names = set()
            model_param_dict = {}
            for name, param in self.model.named_parameters():
                model_param_names.add(name)
                model_param_dict[name] = param
            
            # For models with 4-bit quantization (DecoderOnlyModel, ViHLM with decoder)
            if self.model_mode in ['decoder_only', 'hybrid']:
                # Filter out quantization-related keys from bitsandbytes
                filtered_state_dict = {}
                skipped_keys = []
                loaded_keys = []
                
                for key, value in state_dict.items():
                    # Skip quantization-related keys (absmax, quant_map, quant_state, nested_*)
                    if any(skip in key for skip in ['absmax', 'quant_map', 'quant_state', 'nested_']):
                        continue
                    
                    # Check if key exists in current model
                    if key in model_param_names:
                        # Check shape compatibility
                        current_param = model_param_dict[key]
                        if value.shape == current_param.shape:
                            filtered_state_dict[key] = value
                            loaded_keys.append(key)
                        else:
                            skipped_keys.append(f"{key}: saved={value.shape}, current={current_param.shape}")
                    else:
                        # Key not in current model - might be from different architecture
                        skipped_keys.append(f"{key}: not found in current model")
                
                # Load state dict in parts for better error handling
                print(f"\nLoading weights:")
                print(f"  Total keys in checkpoint: {len(state_dict)}")
                print(f"  Compatible keys: {len(filtered_state_dict)}")
                print(f"  Skipped keys: {len(skipped_keys)}")
                
                if skipped_keys:
                    # Separate base model keys (expected) from other skipped keys
                    base_model_keys = [k for k in skipped_keys if 'lm_head' in k or 'embed_tokens' in k]
                    other_skipped = [k for k in skipped_keys if k not in base_model_keys]
                    
                    if base_model_keys:
                        print(f"\nℹ️  Skipped {len(base_model_keys)} base model keys (expected, not used in fine-tuning):")
                        for key in base_model_keys[:3]:
                            print(f"   - {key}")
                        if len(base_model_keys) > 3:
                            print(f"   ... and {len(base_model_keys) - 3} more")
                    
                    if other_skipped:
                        print(f"\n⚠️  Skipped {len(other_skipped)} incompatible keys:")
                        for key in other_skipped[:10]:  # Show first 10
                            print(f"   - {key}")
                        if len(other_skipped) > 10:
                            print(f"   ... and {len(other_skipped) - 10} more")
                
                # Try loading all compatible weights
                try:
                    missing_keys, unexpected_keys = self.model.load_state_dict(filtered_state_dict, strict=False)
                    print(f"\n✓ Successfully loaded {len(loaded_keys)} weights")
                    if missing_keys:
                        # Separate base model keys from other missing keys
                        base_model_missing = [k for k in missing_keys if 'lm_head' in k or 'embed_tokens' in k]
                        other_missing = [k for k in missing_keys if k not in base_model_missing and not any(skip in k for skip in ['absmax', 'quant_map', 'quant_state', 'nested_'])]
                        
                        if base_model_missing:
                            print(f"  Missing keys (base model, expected): {len(base_model_missing)}")
                        if other_missing:
                            print(f"  ⚠️  Important missing keys: {len(other_missing)}")
                            for key in other_missing[:5]:
                                print(f"    - {key}")
                            if len(other_missing) > 5:
                                print(f"    ... and {len(other_missing) - 5} more")
                        elif not base_model_missing:
                            # All missing are quantization-related
                            print(f"  Missing keys (quantization metadata, expected): {len(missing_keys)}")
                    if unexpected_keys:
                        print(f"  Unexpected keys: {len(unexpected_keys)}")
                except Exception as e:
                    print(f"\n⚠️  Error loading full state dict: {e}")
                    print("Attempting to load weights by component...")
                    
                    # Try loading by component
                    components = {
                        'classifier': [k for k, v in filtered_state_dict.items() if 'classifier' in k],
                        'fusion': [k for k, v in filtered_state_dict.items() if 'fusion' in k],
                        'encoder_pooler': [k for k, v in filtered_state_dict.items() if 'encoder_pooler' in k],
                        'decoder_pooler': [k for k, v in filtered_state_dict.items() if 'decoder_pooler' in k],
                        'decoder_proj': [k for k, v in filtered_state_dict.items() if 'decoder_proj' in k],
                        'encoder': [k for k, v in filtered_state_dict.items() if 'encoder' in k and 'pooler' not in k],
                        'decoder': [k for k, v in filtered_state_dict.items() if 'decoder' in k and 'pooler' not in k and 'proj' not in k]
                    }
                    
                    total_loaded = 0
                    for comp_name, comp_keys in components.items():
                        if comp_keys:
                            comp_dict = {k: filtered_state_dict[k] for k in comp_keys}
                            try:
                                self.model.load_state_dict(comp_dict, strict=False)
                                print(f"  ✓ Loaded {len(comp_keys)} {comp_name} weights")
                                total_loaded += len(comp_keys)
                            except Exception as e2:
                                print(f"  ✗ Failed to load {comp_name}: {e2}")
                    
                    if total_loaded > 0:
                        print(f"\n✓ Loaded {total_loaded} weights by component")
                    else:
                        print("\n⚠️  Could not load any weights. Model will use random initialization.")
            else:
                # EncoderOnlyModel doesn't use quantization - load normally
                try:
                    missing_keys, unexpected_keys = self.model.load_state_dict(state_dict, strict=False)
                    print(f"✓ Successfully loaded model weights")
                    if missing_keys:
                        print(f"  Missing keys: {len(missing_keys)}")
                    if unexpected_keys:
                        print(f"  Unexpected keys: {len(unexpected_keys)}")
                except Exception as e:
                    print(f"⚠️  Error loading state dict: {e}")
                    print("Model will use random initialization.")
            
            print(f"{'='*80}\n")
        
        self.model.eval()
        
        print(f"\n{'='*80}")
        print("TEST EVALUATION")
        print(f"{'='*80}\n")
        
        correct = 0
        total = 0
        all_preds = []
        all_labels = []
        test_start_time = time.time()
        test_flops = 0
        
        with torch.no_grad():
            pbar = tqdm(self.test_loader, desc="Testing")
            for batch in pbar:
                # Forward pass based on model mode
                if self.model_mode == 'encoder_only':
                    output = self.model(
                        input_ids_enc=batch['input_ids_encoder'].to(self.device),
                        attention_mask_enc=batch['attention_mask_encoder'].to(self.device)
                    )
                    batch_size = batch['input_ids_encoder'].shape[0]
                    enc_seq_len = batch['input_ids_encoder'].shape[1]
                    dec_seq_len = 0
                    encoder_hidden = getattr(self.model, 'encoder_hidden', 768)
                    decoder_hidden = 0
                    
                elif self.model_mode == 'decoder_only':
                    output = self.model(
                        input_ids_dec=batch['input_ids_decoder'].to(self.device),
                        attention_mask_dec=batch['attention_mask_decoder'].to(self.device)
                    )
                    batch_size = batch['input_ids_decoder'].shape[0]
                    enc_seq_len = 0
                    dec_seq_len = batch['input_ids_decoder'].shape[1]
                    encoder_hidden = 0
                    decoder_hidden = getattr(self.model, 'decoder_hidden', 3072)
                    
                else:  # hybrid
                    output = self.model(
                        input_ids_enc=batch['input_ids_encoder'].to(self.device),
                        attention_mask_enc=batch['attention_mask_encoder'].to(self.device),
                        input_ids_dec=batch['input_ids_decoder'].to(self.device),
                        attention_mask_dec=batch['attention_mask_decoder'].to(self.device)
                    )
                    batch_size = batch['input_ids_encoder'].shape[0]
                    enc_seq_len = batch['input_ids_encoder'].shape[1]
                    dec_seq_len = batch['input_ids_decoder'].shape[1]
                    encoder_hidden = getattr(self.model, 'encoder_hidden', 768)
                    decoder_hidden = getattr(self.model, 'decoder_hidden', 3072)
                
                logits = output['logits']
                preds = torch.argmax(logits, dim=1)
                labels = batch['label'].to(self.device)
                
                correct += (preds == labels).sum().item()
                total += labels.size(0)
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
                
                # Estimate FLOPs for test batch
                flops = estimate_flops(
                    batch_size, enc_seq_len, dec_seq_len, 
                    encoder_hidden, decoder_hidden, 
                    self.model.num_labels, mode=self.model_mode
                )
                test_flops += flops
        
        test_time = time.time() - test_start_time
        test_accuracy = correct / total * 100
        
        # Compute F1 scores
        f1_macro = f1_score(all_labels, all_preds, average='macro')
        f1_weighted = f1_score(all_labels, all_preds, average='weighted')
        
        # Print results
        print(f"\n{'='*80}")
        print("TEST RESULTS - ACCURACY & METRICS")
        print(f"{'='*80}")
        print(f"Test Accuracy: {test_accuracy:.2f}% ({correct}/{total})")
        print(f"Test Time:     {test_time:.2f}s")
        print(f"Test FLOPs:    {test_flops/1e9:.2f} GFLOPs")
        print(f"Inference Speed: {total/test_time:.2f} samples/sec")
        print(f"{'='*80}\n")
        
        print("CLASSIFICATION REPORT:")
        print("="*80)
        report = classification_report(all_labels, all_preds,
                                      target_names=self.label_names,
                                      digits=4,
                                      zero_division=0)
        print(report)
        print("="*80)
        
        # Confusion Matrix
        cm = confusion_matrix(all_labels, all_preds)
        print("\nCONFUSION MATRIX:")
        print("="*80)
        print("       Pred: Entailment  Neutral  Contradiction")
        for i, label_name in enumerate(self.label_names):
            print(f"True {label_name:13}: {cm[i][0]:6d}    {cm[i][1]:6d}    {cm[i][2]:6d}")
        print("="*80)
        
        # Summary statistics
        print(f"\n{'='*80}")
        print("FINAL TEST SUMMARY")
        print(f"{'='*80}")
        print(f"Overall Accuracy:     {test_accuracy:.4f}%")
        print(f"F1-Score (Macro):     {f1_macro:.4f}")
        print(f"F1-Score (Weighted):  {f1_weighted:.4f}")
        print(f"Total Samples:        {total}")
        print(f"Test Time:            {test_time:.2f}s")
        print(f"Throughput:           {total/test_time:.2f} samples/sec")
        print(f"{'='*80}\n")
        
        # Shared timestamp for all output files of this run
        _ts = datetime.now().strftime("%Y%m%d_%H%M%S")

        # Save evaluation metrics to CSV
        self._save_evaluation_metrics_csv(
            test_accuracy, f1_macro, f1_weighted, total, correct,
            test_time, test_flops, cm, all_labels, all_preds, timestamp=_ts
        )

        # Save per-sample predictions CSV (true_label / pred_label per row)
        self._save_predictions_csv(all_labels, all_preds, timestamp=_ts)

        # Save confusion matrix as PNG image
        self._save_confusion_matrix_plot(cm, timestamp=_ts)

        return {
            'accuracy': test_accuracy,
            'f1_macro': f1_macro,
            'f1_weighted': f1_weighted,
            'predictions': all_preds,
            'labels': all_labels,
            'confusion_matrix': cm,
            'test_time': test_time,
            'test_flops': test_flops
        }
    
    def _save_evaluation_metrics_csv(self, test_accuracy, f1_macro, f1_weighted, total, correct,
                                     test_time, test_flops, cm, all_labels, all_preds, timestamp=None):
        """Save evaluation metrics to CSV file with timestamp"""
        timestamp = timestamp or datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # Get model info for filename
        dataset = self.config.get('dataset', 'unknown')
        model_mode = self.config.get('model_mode', 'hybrid')
        fusion_method = self.config.get('fusion_method', 'none')
        
        # Create filename with model info
        if fusion_method != 'N/A' and fusion_method != 'none':
            filename = f"evaluation_metrics_{dataset}_{model_mode}_{fusion_method}_{timestamp}.csv"
        else:
            filename = f"evaluation_metrics_{dataset}_{model_mode}_{timestamp}.csv"
        
        # Get classification report as dict
        report_dict = classification_report(
            all_labels, all_preds,
            target_names=self.label_names,
            output_dict=True,
            zero_division=0
        )
        
        # Create comprehensive metrics DataFrame
        metrics_data = {
            'Metric': [],
            'Value': []
        }
        
        # Configuration info
        metrics_data['Metric'].extend([
            'Dataset',
            'Encoder_Model',
            'Decoder_Model',
            'Fusion_Method',
            'Encoder_Pooling',
            'Decoder_Pooling',
            'LoRA_Rank',
            'Batch_Size',
            'Learning_Rate',
            'Max_Len'
        ])
        metrics_data['Value'].extend([
            str(self.config.get('dataset', 'N/A')),
            str(self.config.get('encoder_model', 'N/A')),
            str(self.config.get('decoder_model', 'N/A')),
            str(self.config.get('fusion_method', 'N/A')),
            str(self.config.get('encoder_pooling', 'N/A')),
            str(self.config.get('decoder_pooling', 'N/A')),
            str(self.config.get('lora_rank', 'N/A')),
            str(self.config.get('batch_size', 'N/A')),
            str(self.config.get('learning_rate', 'N/A')),
            str(self.config.get('max_len', 'N/A'))
        ])
        
        # Overall metrics
        metrics_data['Metric'].extend([
            'Test_Accuracy_Percent',
            'Test_F1_Macro',
            'Test_F1_Weighted',
            'Total_Test_Samples',
            'Correct_Predictions',
            'Wrong_Predictions',
            'Test_Time_Seconds',
            'Test_FLOPs_GFLOPs',
            'Inference_Speed_SamplesPerSec',
            'Average_Inference_Time_Per_Sample_ms'
        ])
        metrics_data['Value'].extend([
            f"{test_accuracy:.4f}",
            f"{f1_macro:.4f}",
            f"{f1_weighted:.4f}",
            str(total),
            str(correct),
            str(total - correct),
            f"{test_time:.2f}",
            f"{test_flops/1e9:.2f}",
            f"{total/test_time:.2f}",
            f"{(test_time/total)*1000:.2f}"
        ])
        
        # Per-class metrics
        for class_name in self.label_names:
            metrics_data['Metric'].extend([
                f'{class_name}_Precision',
                f'{class_name}_Recall',
                f'{class_name}_F1_Score',
                f'{class_name}_Support'
            ])
            metrics_data['Value'].extend([
                f"{report_dict[class_name]['precision']:.6f}",
                f"{report_dict[class_name]['recall']:.6f}",
                f"{report_dict[class_name]['f1-score']:.6f}",
                f"{int(report_dict[class_name]['support'])}"
            ])
        
        # Macro and weighted averages
        metrics_data['Metric'].extend([
            'Macro_Avg_Precision',
            'Macro_Avg_Recall',
            'Macro_Avg_F1_Score',
            'Weighted_Avg_Precision',
            'Weighted_Avg_Recall',
            'Weighted_Avg_F1_Score',
            'Accuracy'
        ])
        metrics_data['Value'].extend([
            f"{report_dict['macro avg']['precision']:.6f}",
            f"{report_dict['macro avg']['recall']:.6f}",
            f"{report_dict['macro avg']['f1-score']:.6f}",
            f"{report_dict['weighted avg']['precision']:.6f}",
            f"{report_dict['weighted avg']['recall']:.6f}",
            f"{report_dict['weighted avg']['f1-score']:.6f}",
            f"{report_dict['accuracy']:.6f}"
        ])
        
        # Confusion matrix
        for i, true_label in enumerate(self.label_names):
            for j, pred_label in enumerate(self.label_names):
                metrics_data['Metric'].append(f'ConfusionMatrix_True_{true_label}_Pred_{pred_label}')
                metrics_data['Value'].append(str(int(cm[i][j])))
        
        # Save to CSV
        metrics_df = pd.DataFrame(metrics_data)
        csv_path = self.output_dir / filename
        metrics_df.to_csv(csv_path, index=False)
        
        print(f"\n{'='*80}")
        print("SAVING EVALUATION METRICS TO CSV")
        print(f"{'='*80}")
        print(f"✓ Evaluation metrics saved: {csv_path}")
        print(f"\n{metrics_df.to_string(index=False)}")
        print(f"{'='*80}\n")

    # ------------------------------------------------------------------
    # Helper: per-sample predictions CSV
    # ------------------------------------------------------------------
    def _save_predictions_csv(self, all_labels, all_preds, timestamp=None):
        """Save one row per test sample with true_label and pred_label."""
        timestamp = timestamp or datetime.now().strftime("%Y%m%d_%H%M%S")

        dataset      = self.config.get('dataset', 'unknown')
        model_mode   = self.config.get('model_mode', 'hybrid')
        fusion_method = self.config.get('fusion_method', 'none')

        if fusion_method not in ('N/A', 'none', None):
            filename = f"predictions_{dataset}_{model_mode}_{fusion_method}_{timestamp}.csv"
        else:
            filename = f"predictions_{dataset}_{model_mode}_{timestamp}.csv"

        df = pd.DataFrame({
            'sample_id':        list(range(len(all_labels))),
            'true_label':       all_labels,
            'true_label_name':  [self.label_names[l] for l in all_labels],
            'pred_label':       all_preds,
            'pred_label_name':  [self.label_names[p] for p in all_preds],
            'correct':          [int(p == l) for p, l in zip(all_preds, all_labels)],
        })

        csv_path = self.output_dir / filename
        df.to_csv(csv_path, index=False)
        print(f"✓ Per-sample predictions saved: {csv_path}")

    # ------------------------------------------------------------------
    # Helper: confusion matrix PNG
    # ------------------------------------------------------------------
    def _save_confusion_matrix_plot(self, cm, timestamp=None):
        """Save confusion matrix as a PNG image."""
        timestamp = timestamp or datetime.now().strftime("%Y%m%d_%H%M%S")

        dataset       = self.config.get('dataset', 'unknown')
        model_mode    = self.config.get('model_mode', 'hybrid')
        fusion_method = self.config.get('fusion_method', 'none')

        if fusion_method not in ('N/A', 'none', None):
            filename = f"confusion_matrix_{dataset}_{model_mode}_{fusion_method}_{timestamp}.png"
        else:
            filename = f"confusion_matrix_{dataset}_{model_mode}_{timestamp}.png"

        try:
            fig, ax = plt.subplots(figsize=(7, 5))

            try:
                import seaborn as sns
                sns.heatmap(
                    cm, annot=True, fmt='d', cmap='Blues',
                    xticklabels=self.label_names,
                    yticklabels=self.label_names,
                    ax=ax
                )
            except ImportError:
                # Fallback: plain matplotlib
                im = ax.imshow(cm, interpolation='nearest', cmap='Blues')
                plt.colorbar(im, ax=ax)
                tick_marks = range(len(self.label_names))
                ax.set_xticks(tick_marks)
                ax.set_yticks(tick_marks)
                ax.set_xticklabels(self.label_names, rotation=45, ha='right')
                ax.set_yticklabels(self.label_names)
                thresh = cm.max() / 2.0
                for i in range(cm.shape[0]):
                    for j in range(cm.shape[1]):
                        ax.text(j, i, str(cm[i, j]),
                                ha='center', va='center',
                                color='white' if cm[i, j] > thresh else 'black')

            ax.set_xlabel('Predicted Label', fontsize=12)
            ax.set_ylabel('True Label', fontsize=12)
            ax.set_title(f'Confusion Matrix — {dataset} ({model_mode})', fontsize=13)

            png_path = self.output_dir / filename
            plt.tight_layout()
            plt.savefig(png_path, dpi=150, bbox_inches='tight')
            plt.close(fig)
            print(f"✓ Confusion matrix plot saved: {png_path}")
        except Exception as exc:
            print(f"⚠️  Could not save confusion matrix plot: {exc}")

