"""
Tokenizer setup for encoder and decoder models
"""
from transformers import AutoTokenizer
from src.config import ENCODER_MODEL as DEFAULT_ENCODER_MODEL, DECODER_MODEL as DEFAULT_DECODER_MODEL


def setup_tokenizers(encoder_model=None, decoder_model=None):
    """
    Setup encoder and decoder tokenizers
    
    Args:
        encoder_model: HuggingFace model name for encoder (default: from config)
        decoder_model: HuggingFace model name for decoder (default: from config)
    
    Returns:
        Tuple of (encoder_tokenizer, decoder_tokenizer)
    """
    # Use provided models or defaults
    encoder_model_name = encoder_model or DEFAULT_ENCODER_MODEL
    decoder_model_name = decoder_model or DEFAULT_DECODER_MODEL
    
    # Encoder: ViDeBERTa-base (monolingual Vietnamese, 768 hidden, SOTA NLI ViNLI 92%+)
    encoder_tokenizer = AutoTokenizer.from_pretrained(
        encoder_model_name,
        trust_remote_code=True
    )
    
    # Decoder: Qwen3-4B-Instruct (Vietnamese LLM, generative for fusion HLM)
    decoder_tokenizer = AutoTokenizer.from_pretrained(
        decoder_model_name,
        trust_remote_code=True
    )
    
    # Set pad_token if None (standard for MPT/Llama-like series)
    if decoder_tokenizer.pad_token is None:
        decoder_tokenizer.pad_token = decoder_tokenizer.eos_token
    
    return encoder_tokenizer, decoder_tokenizer

