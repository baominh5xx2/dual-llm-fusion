"""
Training loop with early stopping and efficiency tracking
"""
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.optim import AdamW
from torch.amp import autocast, GradScaler
from transformers import get_linear_schedule_with_warmup
from tqdm import tqdm
from sklearn.metrics import classification_report, f1_score
import time
import pandas as pd
from datetime import datetime

from src.utils import (
    count_parameters, get_gpu_max_memory, reset_gpu_memory_stats, estimate_flops, collate_fn
)


class Trainer:
    """Trainer class for ViHLM model (supports hybrid, encoder_only, decoder_only modes)"""
    
    def __init__(
        self,
        model,
        train_loader,
        val_loader,
        device,
        learning_rate=2e-5,
        weight_decay=0.01,
        num_epochs=10,
        warmup_ratio=0.33,
        max_grad_norm=1.0,
        patience=3,
        label_names=None,
        output_dir=None,
        config=None,
        model_mode='hybrid',
        adam_epsilon=1e-8,
        use_amp=False
    ):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = device
        self.num_epochs = num_epochs
        self.patience = patience
        self.label_names = label_names or ['entailment', 'neutral', 'contradiction']
        self.config = config or {}
        self.model_mode = model_mode
        self.use_amp = use_amp
        
        # Setup Mixed Precision Training (AMP)
        if self.use_amp:
            # Use BF16 for H200/A100, FP16 otherwise
            if torch.cuda.is_available() and torch.cuda.is_bf16_supported():
                self.amp_dtype = torch.bfloat16
                print("✓ Using BF16 Mixed Precision (native support for H200/A100)")
            else:
                self.amp_dtype = torch.float16
                print("✓ Using FP16 Mixed Precision")
            self.scaler = GradScaler(enabled=(self.amp_dtype == torch.float16))
        else:
            self.amp_dtype = None
            self.scaler = None
        
        # Setup output directory
        from pathlib import Path
        if output_dir is None:
            from src.config import OUTPUT_DIR
            output_dir = OUTPUT_DIR
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Setup optimizer and scheduler
        self.optimizer = AdamW(
            model.parameters(), 
            lr=learning_rate, 
            weight_decay=weight_decay,
            betas=(0.9, 0.999),  # Standard for transformers
            eps=adam_epsilon
        )
        num_training_steps = len(train_loader) * num_epochs
        num_warmup_steps = int(num_training_steps * warmup_ratio)
        
        self.scheduler = get_linear_schedule_with_warmup(
            self.optimizer,
            num_warmup_steps=num_warmup_steps,
            num_training_steps=num_training_steps
        )
        
        self.max_grad_norm = max_grad_norm
        
        # Initialize tracking
        self.efficiency_metrics = {
            'epoch': [],
            'train_loss': [],
            'val_acc': [],
            'val_f1_macro': [],
            'epoch_time': [],
            'peak_gpu_mb': [],
            'total_flops': []
        }
        
        self.best_f1_macro = 0
        self.patience_counter = 0
        self.best_model_path = str(self.output_dir / "best_model.pt")
        
        # Count parameters
        self.total_params, self.trainable_params = count_parameters(model)
    
    def train_epoch(self, epoch):
        """Train for one epoch"""
        self.model.train()
        total_loss = 0
        total_epoch_flops = 0
        
        pbar = tqdm(self.train_loader, desc=f"Epoch {epoch+1}/{self.num_epochs}")
        for batch in pbar:
            self.optimizer.zero_grad()
            
            # Forward pass with Mixed Precision (AMP) if enabled
            with autocast(device_type='cuda', dtype=self.amp_dtype, enabled=self.use_amp):
                # Forward pass based on model mode
                if self.model_mode == 'encoder_only':
                    output = self.model(
                        input_ids_enc=batch['input_ids_encoder'].to(self.device),
                        attention_mask_enc=batch['attention_mask_encoder'].to(self.device),
                        labels=batch['label'].to(self.device)
                    )
                    batch_size = batch['input_ids_encoder'].shape[0]
                    enc_seq_len = batch['input_ids_encoder'].shape[1]
                    dec_seq_len = 0
                    encoder_hidden = getattr(self.model, 'encoder_hidden', 768)
                    decoder_hidden = 0
                    
                elif self.model_mode == 'decoder_only':
                    output = self.model(
                        input_ids_dec=batch['input_ids_decoder'].to(self.device),
                        attention_mask_dec=batch['attention_mask_decoder'].to(self.device),
                        labels=batch['label'].to(self.device)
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
                        attention_mask_dec=batch['attention_mask_decoder'].to(self.device),
                        labels=batch['label'].to(self.device)
                    )
                    batch_size = batch['input_ids_encoder'].shape[0]
                    enc_seq_len = batch['input_ids_encoder'].shape[1]
                    dec_seq_len = batch['input_ids_decoder'].shape[1]
                    encoder_hidden = getattr(self.model, 'encoder_hidden', 768)
                    decoder_hidden = getattr(self.model, 'decoder_hidden', 3072)
                
                loss = output['loss']
            
            # Backward pass with scaler for FP16, direct for BF16
            if self.use_amp and self.scaler is not None:
                self.scaler.scale(loss).backward()
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=self.max_grad_norm)
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=self.max_grad_norm)
                self.optimizer.step()
            
            self.scheduler.step()
            
            total_loss += loss.item()
            
            # Estimate FLOPs for this batch
            flops = estimate_flops(
                batch_size, enc_seq_len, dec_seq_len, 
                encoder_hidden, decoder_hidden, 
                self.model.num_labels, mode=self.model_mode
            )
            total_epoch_flops += flops
            
            pbar.set_postfix({'loss': f"{loss.item():.4f}"})
        
        avg_loss = total_loss / len(self.train_loader)
        return avg_loss, total_epoch_flops
    
    def validate(self):
        """Validate the model"""
        self.model.eval()
        total_correct, total_samples = 0, 0
        all_preds = []
        all_labels = []
        
        with torch.no_grad():
            for batch in self.val_loader:
                # Forward pass with Mixed Precision (AMP) if enabled
                with autocast(device_type='cuda', dtype=self.amp_dtype, enabled=self.use_amp):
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
                preds = torch.argmax(logits, dim=1)
                labels = batch['label'].to(self.device)
                
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
                
                total_correct += (preds == labels).sum().item()
                total_samples += labels.size(0)
        
        val_acc = total_correct / total_samples
        val_f1_macro = f1_score(all_labels, all_preds, average='macro', zero_division=0)
        
        return val_acc, val_f1_macro, all_labels, all_preds
    
    def train(self):
        """Main training loop"""
        training_start_time = time.time()
        reset_gpu_memory_stats()
        
        for epoch in range(self.num_epochs):
            epoch_start_time = time.time()
            reset_gpu_memory_stats()
            
            # Training phase
            avg_loss, total_epoch_flops = self.train_epoch(epoch)
            
            # Validation phase
            val_acc, val_f1_macro, all_labels, all_preds = self.validate()
            
            # Collect efficiency metrics
            epoch_time = time.time() - epoch_start_time
            peak_gpu_memory = get_gpu_max_memory()
            
            self.efficiency_metrics['epoch'].append(epoch + 1)
            self.efficiency_metrics['train_loss'].append(avg_loss)
            self.efficiency_metrics['val_acc'].append(val_acc * 100)
            self.efficiency_metrics['val_f1_macro'].append(val_f1_macro * 100)
            self.efficiency_metrics['epoch_time'].append(epoch_time)
            self.efficiency_metrics['peak_gpu_mb'].append(peak_gpu_memory)
            self.efficiency_metrics['total_flops'].append(total_epoch_flops / 1e9)
            
            # Print epoch results
            print(f"\n{'='*80}")
            print(f"EPOCH {epoch+1}/{self.num_epochs}")
            print(f"{'='*80}")
            print(f"Loss: {avg_loss:.4f} | Val Acc: {val_acc*100:.2f}% | Val F1-Macro: {val_f1_macro*100:.2f}%")
            print(f"\n⏱️  EFFICIENCY METRICS:")
            print(f"  • Time:          {epoch_time:.2f}s ({epoch_time/60:.2f}m)")
            print(f"  • Peak GPU Mem:  {peak_gpu_memory:.0f} MB ({peak_gpu_memory/1024:.2f} GB)")
            print(f"  • FLOPs/Epoch:   {total_epoch_flops/1e9:.2f} GFLOPs")
            print(f"{'='*80}\n")
            
            print("CLASSIFICATION REPORT:")
            print("="*80)
            print(classification_report(all_labels, all_preds, target_names=self.label_names, digits=4, zero_division=0))
            print("="*80)
            
            # Save best model and early stopping
            if val_f1_macro > self.best_f1_macro:
                self.best_f1_macro = val_f1_macro
                self.patience_counter = 0
                torch.save({
                    'model_state_dict': self.model.state_dict(),
                    'optimizer_state_dict': self.optimizer.state_dict(),
                    'scheduler_state_dict': self.scheduler.state_dict(),
                    'epoch': epoch,
                    'best_f1_macro': self.best_f1_macro,
                    'efficiency_metrics': self.efficiency_metrics,
                    'config': self.config,  # Save config for evaluation
                    'model_mode': self.model_mode  # Save model_mode for easy detection
                }, self.best_model_path)
                print(f"✓ Model saved with F1-Macro: {self.best_f1_macro*100:.2f}%")
            else:
                self.patience_counter += 1
                if self.patience_counter >= self.patience:
                    print(f"Early stopping at epoch {epoch+1}")
                    break
        
        # Calculate total training metrics
        total_training_time = time.time() - training_start_time
        total_training_time_hours = total_training_time / 3600
        total_flops = sum(self.efficiency_metrics['total_flops'])
        
        print(f"\n{'='*80}")
        print(f"TRAINING COMPLETED - EFFICIENCY SUMMARY")
        print(f"{'='*80}")
        print(f"Total Training Time:   {total_training_time:.2f}s ({total_training_time_hours:.4f}h)")
        print(f"Avg Time per Epoch:    {total_training_time / len(self.efficiency_metrics['epoch']):.2f}s")
        print(f"Total FLOPs:           {total_flops:.2f} GFLOPs ({total_flops/1e3:.4f} TFLOPs)")
        print(f"Peak GPU Memory:       {max(self.efficiency_metrics['peak_gpu_mb']):.0f} MB ({max(self.efficiency_metrics['peak_gpu_mb'])/1024:.2f} GB)")
        print(f"\nBest F1-Macro:         {self.best_f1_macro*100:.2f}%")
        print(f"Trainable Parameters:  {self.trainable_params:,} ({self.trainable_params/1e6:.2f}M)")
        print(f"Total Parameters:      {self.total_params:,} ({self.total_params/1e6:.2f}M)")
        print(f"{'='*80}\n")
        
        # Save training metrics to CSV
        self._save_training_metrics_csv(total_training_time, total_training_time_hours, total_flops)
        
        return self.efficiency_metrics, self.best_f1_macro
    
    def _save_training_metrics_csv(self, total_training_time, total_training_time_hours, total_flops):
        """Save training metrics to CSV file with timestamp"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # Get model info for filename
        dataset = self.config.get('dataset', 'unknown')
        model_mode = self.config.get('model_mode', 'hybrid')
        fusion_method = self.config.get('fusion_method', 'none')
        
        # Create filename with model info
        if fusion_method != 'N/A' and fusion_method != 'none':
            filename = f"training_metrics_{dataset}_{model_mode}_{fusion_method}_{timestamp}.csv"
        else:
            filename = f"training_metrics_{dataset}_{model_mode}_{timestamp}.csv"
        
        # Per-epoch metrics with configuration info
        metrics_df = pd.DataFrame({
            'Dataset': [self.config.get('dataset', 'N/A')] * len(self.efficiency_metrics['epoch']),
            'Encoder_Model': [self.config.get('encoder_model', 'N/A')] * len(self.efficiency_metrics['epoch']),
            'Decoder_Model': [self.config.get('decoder_model', 'N/A')] * len(self.efficiency_metrics['epoch']),
            'Fusion_Method': [self.config.get('fusion_method', 'N/A')] * len(self.efficiency_metrics['epoch']),
            'Encoder_Pooling': [self.config.get('encoder_pooling', 'N/A')] * len(self.efficiency_metrics['epoch']),
            'Decoder_Pooling': [self.config.get('decoder_pooling', 'N/A')] * len(self.efficiency_metrics['epoch']),
            'LoRA_Rank': [self.config.get('lora_rank', 'N/A')] * len(self.efficiency_metrics['epoch']),
            'Batch_Size': [self.config.get('batch_size', 'N/A')] * len(self.efficiency_metrics['epoch']),
            'Learning_Rate': [self.config.get('learning_rate', 'N/A')] * len(self.efficiency_metrics['epoch']),
            'Weight_Decay': [self.config.get('weight_decay', 'N/A')] * len(self.efficiency_metrics['epoch']),
            'Warmup_Ratio': [self.config.get('warmup_ratio', 'N/A')] * len(self.efficiency_metrics['epoch']),
            'Patience': [self.config.get('patience', 'N/A')] * len(self.efficiency_metrics['epoch']),
            'Max_Len': [self.config.get('max_len', 'N/A')] * len(self.efficiency_metrics['epoch']),
            'Epoch': self.efficiency_metrics['epoch'],
            'Train_Loss': self.efficiency_metrics['train_loss'],
            'Val_Accuracy': self.efficiency_metrics['val_acc'],
            'Val_F1_Macro': self.efficiency_metrics['val_f1_macro'],
            'Epoch_Time_Seconds': self.efficiency_metrics['epoch_time'],
            'Peak_GPU_MB': self.efficiency_metrics['peak_gpu_mb'],
            'Peak_GPU_GB': [mb/1024 for mb in self.efficiency_metrics['peak_gpu_mb']],
            'GFLOPs': self.efficiency_metrics['total_flops']
        })
        
        csv_path = self.output_dir / filename
        metrics_df.to_csv(csv_path, index=False)
        
        print(f"\n{'='*80}")
        print("SAVING TRAINING METRICS TO CSV")
        print(f"{'='*80}")
        print(f"✓ Training metrics saved: {csv_path}")
        print(f"\n{metrics_df.to_string(index=False)}")
        print(f"{'='*80}\n")

