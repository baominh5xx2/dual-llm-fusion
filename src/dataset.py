"""
Dataset classes for dual encoder-decoder, encoder-only, and decoder-only modes.
"""
import torch
from torch.utils.data import Dataset
from src.prompts import gemma_prompt, llama_prompt, qwen_prompt
from src.utils import is_phobert_model, setup_word_segmenter


def _clean(s):
    """Normalize whitespace in a string."""
    return ' '.join(str(s).split())


class DualEncoderDecoderDataset(Dataset):
    """Dual Encoder-Decoder dataset with task-specific prompts."""

    TASK_TO_METHOD = {
        'vianli': 'vianli_prompt',
        'vinli': 'vinli_prompt',
        'vimednli': 'vimednli_prompt',
        'vlsp2021': 'vlsp2021_prompt',
        'mock': 'vinli_prompt'  # Use vinli prompt format for mock dataset
    }
    
    # Mapping from model type to prompt instance
    MODEL_PROMPTS = {
        'gemma': gemma_prompt,
        'llama': llama_prompt,
        'qwen': qwen_prompt
    }
    
    def __init__(self, encoder_tokenizer, decoder_tokenizer, data, task='vianli', 
                 model_type='qwen', max_len=512, label_map=None, encoder_model_name=None):
        self.encoder_tokenizer = encoder_tokenizer
        self.decoder_tokenizer = decoder_tokenizer
        self.data = data
        self.task = task
        self.model_type = model_type
        self.max_len = max_len
        self.label_map = label_map or {"entailment": 0, "neutral": 1, "contradiction": 2}
        
        # Setup word segmentation if needed (for PhoBERT)
        self.encoder_model_name = encoder_model_name
        self.word_segmenter = None
        if encoder_model_name and is_phobert_model(encoder_model_name):
            # PhoBERT supports <=258 positions, so cap tokenization length to avoid runtime errors.
            self.max_len = min(self.max_len, 256)
            print(f"✓ Detected PhoBERT encoder. Capping encoder max_len to {self.max_len}.")
            self.word_segmenter = setup_word_segmenter(encoder_model_name)
        
        # Validate task
        if task not in self.TASK_TO_METHOD:
            raise ValueError(f"Task '{task}' not supported. Choose from {list(self.TASK_TO_METHOD.keys())}")
        
        # Validate model type
        if model_type not in self.MODEL_PROMPTS:
            raise ValueError(f"Model type '{model_type}' not supported. Choose from {list(self.MODEL_PROMPTS.keys())}")
        
        # Get prompt instance and method
        self.prompt_instance = self.MODEL_PROMPTS[model_type]
        self.prompt_method = getattr(self.prompt_instance, self.TASK_TO_METHOD[task])
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        item = self.data[idx]

        prem = _clean(item['sentence1'] if 'sentence1' in item else item.get('premise', ''))
        hyp = _clean(item['sentence2'] if 'sentence2' in item else item.get('hypothesis', ''))
        
        # Apply word segmentation for PhoBERT if needed
        if self.word_segmenter is not None:
            prem = self.word_segmenter(prem)
            hyp = self.word_segmenter(hyp)
        
        encoder_enc = self.encoder_tokenizer(
            prem,
            hyp,
            max_length=self.max_len,
            truncation=True,
            padding='max_length',
            return_tensors='pt'
        )
        
        # Use model-specific and task-specific prompt method
        decoder_text = self.prompt_method(prem, hyp)
        
        decoder_enc = self.decoder_tokenizer(
            decoder_text,
            max_length=self.max_len,
            truncation=True,
            padding='max_length',
            return_tensors='pt'
        )
        
        # Label
        label_val = item['label']
        if isinstance(label_val, str):
            label = self.label_map[label_val]
        else:
            label = int(label_val)
        
        return {
            'input_ids_encoder': encoder_enc['input_ids'].squeeze(0),
            'attention_mask_encoder': encoder_enc['attention_mask'].squeeze(0),
            'input_ids_decoder': decoder_enc['input_ids'].squeeze(0),
            'attention_mask_decoder': decoder_enc['attention_mask'].squeeze(0),
            'label': torch.tensor(label, dtype=torch.long)
        }


class EncoderOnlyDataset(Dataset):
    """
    Encoder-only dataset for NLI tasks.
    Only tokenizes with encoder tokenizer, no decoder/prompt processing.
    """
    
    def __init__(self, encoder_tokenizer, data, task='vianli', 
                 max_len=512, label_map=None, encoder_model_name=None):
        self.encoder_tokenizer = encoder_tokenizer
        self.data = data
        self.task = task
        self.max_len = max_len
        self.label_map = label_map or {"entailment": 0, "neutral": 1, "contradiction": 2}
        
        # Setup word segmentation if needed (for PhoBERT)
        self.encoder_model_name = encoder_model_name
        self.word_segmenter = None
        if encoder_model_name and is_phobert_model(encoder_model_name):
            self.max_len = min(self.max_len, 256)
            print(f"✓ Detected PhoBERT encoder. Capping encoder max_len to {self.max_len}.")
            self.word_segmenter = setup_word_segmenter(encoder_model_name)
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        item = self.data[idx]

        prem = _clean(item['sentence1'] if 'sentence1' in item else item.get('premise', ''))
        hyp = _clean(item['sentence2'] if 'sentence2' in item else item.get('hypothesis', ''))
        
        # Apply word segmentation for PhoBERT if needed
        if self.word_segmenter is not None:
            prem = self.word_segmenter(prem)
            hyp = self.word_segmenter(hyp)
        
        encoder_enc = self.encoder_tokenizer(
            prem,
            hyp,
            max_length=self.max_len,
            truncation=True,
            padding='max_length',
            return_tensors='pt'
        )
        
        # Label
        label_val = item['label']
        if isinstance(label_val, str):
            label = self.label_map[label_val]
        else:
            label = int(label_val)
        
        return {
            'input_ids_encoder': encoder_enc['input_ids'].squeeze(0),
            'attention_mask_encoder': encoder_enc['attention_mask'].squeeze(0),
            'label': torch.tensor(label, dtype=torch.long)
        }


class DecoderOnlyDataset(Dataset):
    """
    Decoder-only dataset for NLI tasks.
    Only tokenizes with decoder tokenizer using prompts.
    """
    
    # Mapping from task name to method name in prompt classes
    TASK_TO_METHOD = {
        'vianli': 'vianli_prompt',
        'vinli': 'vinli_prompt',
        'vimednli': 'vimednli_prompt',
        'vlsp2021': 'vlsp2021_prompt',
        'mock': 'vinli_prompt'  # Use vinli prompt format for mock dataset
    }
    
    # Mapping from model type to prompt instance
    MODEL_PROMPTS = {
        'gemma': gemma_prompt,
        'llama': llama_prompt,
        'qwen': qwen_prompt
    }
    
    def __init__(self, decoder_tokenizer, data, task='vianli', 
                 model_type='qwen', max_len=512, label_map=None):
        self.decoder_tokenizer = decoder_tokenizer
        self.data = data
        self.task = task
        self.model_type = model_type
        self.max_len = max_len
        self.label_map = label_map or {"entailment": 0, "neutral": 1, "contradiction": 2}
        
        # Validate task
        if task not in self.TASK_TO_METHOD:
            raise ValueError(f"Task '{task}' not supported. Choose from {list(self.TASK_TO_METHOD.keys())}")
        
        # Validate model type
        if model_type not in self.MODEL_PROMPTS:
            raise ValueError(f"Model type '{model_type}' not supported. Choose from {list(self.MODEL_PROMPTS.keys())}")
        
        # Get prompt instance and method
        self.prompt_instance = self.MODEL_PROMPTS[model_type]
        self.prompt_method = getattr(self.prompt_instance, self.TASK_TO_METHOD[task])
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        item = self.data[idx]

        prem = _clean(item['sentence1'] if 'sentence1' in item else item.get('premise', ''))
        hyp = _clean(item['sentence2'] if 'sentence2' in item else item.get('hypothesis', ''))
        
        # Use model-specific and task-specific prompt method
        decoder_text = self.prompt_method(prem, hyp)
        
        decoder_enc = self.decoder_tokenizer(
            decoder_text,
            max_length=self.max_len,
            truncation=True,
            padding='max_length',
            return_tensors='pt'
        )
        
        # Label
        label_val = item['label']
        if isinstance(label_val, str):
            label = self.label_map[label_val]
        else:
            label = int(label_val)
        
        return {
            'input_ids_decoder': decoder_enc['input_ids'].squeeze(0),
            'attention_mask_decoder': decoder_enc['attention_mask'].squeeze(0),
            'label': torch.tensor(label, dtype=torch.long)
        }
