"""
Utility functions for training and evaluation
Including word segmentation utilities for Vietnamese models (PhoBERT)
"""
import torch
import re


def count_parameters(model):
    """Count total and trainable parameters"""
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total_params, trainable_params


def get_gpu_memory():
    """Get current GPU memory usage in MB"""
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        return torch.cuda.memory_allocated() / 1024 / 1024  # Convert to MB
    return 0


def get_gpu_max_memory():
    """Get peak GPU memory usage in MB"""
    if torch.cuda.is_available():
        return torch.cuda.max_memory_allocated() / 1024 / 1024  # Convert to MB
    return 0


def reset_gpu_memory_stats():
    """Reset GPU memory tracking"""
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()


def estimate_flops(batch_size, seq_len_enc, seq_len_dec, encoder_hidden, decoder_hidden, num_labels, mode='hybrid'):
    """
    Rough FLOP estimation for forward pass
    FLOPs ≈ 2 * (encoder computation + decoder computation + classifier computation)
    
    Args:
        batch_size: Batch size
        seq_len_enc: Encoder sequence length (can be 0 for decoder-only)
        seq_len_dec: Decoder sequence length (can be 0 for encoder-only)
        encoder_hidden: Encoder hidden dimension
        decoder_hidden: Decoder hidden dimension
        num_labels: Number of output labels
        mode: 'hybrid', 'encoder_only', or 'decoder_only'
    """
    encoder_flops = 0
    decoder_flops = 0
    classifier_flops = 0
    
    if mode in ['hybrid', 'encoder_only']:
        # Encoder: transformer with self-attention + FFN
        encoder_flops = batch_size * seq_len_enc * encoder_hidden * seq_len_enc * 2 + \
                        batch_size * seq_len_enc * encoder_hidden * encoder_hidden * 4
    
    if mode in ['hybrid', 'decoder_only']:
        # Decoder: similar to encoder
        decoder_flops = batch_size * seq_len_dec * decoder_hidden * seq_len_dec * 2 + \
                        batch_size * seq_len_dec * decoder_hidden * decoder_hidden * 4
    
    # Classifier computation based on mode
    if mode == 'hybrid':
        fusion_dim = encoder_hidden + decoder_hidden
        classifier_flops = batch_size * fusion_dim * 768 + \
                          batch_size * 768 * 256 + \
                          batch_size * 256 * 64 + \
                          batch_size * 64 * num_labels
    elif mode == 'encoder_only':
        # Encoder-only: uses built-in classifier head (included in encoder_flops)
        classifier_flops = 0
    elif mode == 'decoder_only':
        # Decoder-only: single linear layer (decoder_hidden -> num_labels)
        classifier_flops = batch_size * decoder_hidden * num_labels
    
    total_flops = (encoder_flops + decoder_flops + classifier_flops) * 2  # x2 for backward
    return total_flops


def collate_fn(batch):
    """Collate function for batch processing (hybrid mode - dual encoder-decoder)"""
    return {
        'input_ids_encoder': torch.stack([x['input_ids_encoder'] for x in batch]),
        'attention_mask_encoder': torch.stack([x['attention_mask_encoder'] for x in batch]),
        'input_ids_decoder': torch.stack([x['input_ids_decoder'] for x in batch]),
        'attention_mask_decoder': torch.stack([x['attention_mask_decoder'] for x in batch]),
        'label': torch.stack([x['label'] for x in batch])
    }


def collate_fn_encoder_only(batch):
    """Collate function for encoder-only mode"""
    return {
        'input_ids_encoder': torch.stack([x['input_ids_encoder'] for x in batch]),
        'attention_mask_encoder': torch.stack([x['attention_mask_encoder'] for x in batch]),
        'label': torch.stack([x['label'] for x in batch])
    }


def collate_fn_decoder_only(batch):
    """Collate function for decoder-only mode"""
    return {
        'input_ids_decoder': torch.stack([x['input_ids_decoder'] for x in batch]),
        'attention_mask_decoder': torch.stack([x['attention_mask_decoder'] for x in batch]),
        'label': torch.stack([x['label'] for x in batch])
    }


# ============================================================================
# Word Segmentation Utilities for Vietnamese Models (PhoBERT)
# ============================================================================

def is_phobert_model(model_name):
    """
    Check if the model is PhoBERT-based
    
    Args:
        model_name: HuggingFace model name
    
    Returns:
        bool: True if model is PhoBERT
    """
    if model_name is None:
        return False
    model_name_lower = model_name.lower()
    return 'phobert' in model_name_lower or 'vinai/phobert' in model_name_lower


def segment_text(text, segmenter=None):
    """
    Segment Vietnamese text for PhoBERT
    
    Args:
        text: Input Vietnamese text
        segmenter: Word segmenter function (if None, will try to use underthesea)
    
    Returns:
        Segmented text with spaces between words
    """
    if segmenter is None:
        # Try to use underthesea if available
        try:
            from underthesea import word_tokenize
            return word_tokenize(text, format="text")
        except ImportError:
            # Fallback: simple space-based segmentation (not ideal but works)
            # Note: This is a basic fallback. For best results, install underthesea:
            # pip install underthesea
            return _simple_segmentation(text)
    else:
        return segmenter(text)


def _simple_segmentation(text):
    """
    Simple fallback segmentation (not ideal for Vietnamese)
    This is a basic implementation. For best results, use underthesea.
    """
    # Basic cleaning and space normalization
    text = re.sub(r'\s+', ' ', text.strip())
    return text


def setup_word_segmenter(model_name):
    """
    Setup word segmenter based on model requirements
    
    Args:
        model_name: HuggingFace model name
    
    Returns:
        Word segmenter function or None if not needed
    """
    if is_phobert_model(model_name):
        try:
            from underthesea import word_tokenize
            print(f"✓ Using underthesea for word segmentation (required for {model_name})")
            return lambda text: word_tokenize(text, format="text")
        except ImportError:
            print(f"⚠ Warning: underthesea not found. PhoBERT ({model_name}) requires word segmentation.")
            print("  Install with: pip install underthesea")
            print("  Using basic segmentation (may affect performance)")
            return _simple_segmentation
    return None

