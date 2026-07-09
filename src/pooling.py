"""
Pooling strategies for extracting sentence embeddings from token-level outputs
"""
import torch
import torch.nn as nn


class PoolingStrategy(nn.Module):
    """
    Universal pooling strategy for extracting sentence embeddings from token-level outputs.
    
    Supports:
    - 'mean': Mean pooling (average all tokens with attention mask)
    - 'max': Max pooling (take max value per dimension)
    - 'cls': CLS token pooling (use first token, for BERT-like models)
    - 'last': Last token pooling (use last token, for GPT-like models)
    
    Papers:
    - Mean pooling: Sentence-BERT (Reimers & Gurevych, 2019)
    - CLS token: BERT (Devlin et al., 2019)
    - Max pooling: InferSent (Conneau et al., 2017)
    """
    
    VALID_METHODS = ['mean', 'max', 'cls', 'last']
    
    def __init__(self, method='mean'):
        super().__init__()
        if method not in self.VALID_METHODS:
            raise ValueError(f"method must be one of {self.VALID_METHODS}, got '{method}'")
        self.method = method
    
    def forward(self, hidden_states, attention_mask):
        """
        Args:
            hidden_states: (batch_size, seq_len, hidden_dim) - token-level representations
            attention_mask: (batch_size, seq_len) - attention mask (1 for real tokens, 0 for padding)
        
        Returns:
            pooled: (batch_size, hidden_dim) - sentence-level representation
        """
        if self.method == 'mean':
            return self._mean_pooling(hidden_states, attention_mask)
        elif self.method == 'max':
            return self._max_pooling(hidden_states, attention_mask)
        elif self.method == 'cls':
            return self._cls_pooling(hidden_states)
        elif self.method == 'last':
            return self._last_token_pooling(hidden_states, attention_mask)
    
    @staticmethod
    def _mean_pooling(hidden_states, attention_mask):
        """
        Mean pooling: Average all token embeddings, ignoring padding.
        
        Formula: sum(h_i * mask_i) / sum(mask_i)
        """
        # Expand mask to match hidden_states dimensions
        mask = attention_mask.unsqueeze(-1).float()  # (batch, seq_len, 1)
        
        # Mask out padding tokens
        masked_hidden = hidden_states * mask  # (batch, seq_len, hidden_dim)
        
        # Sum over sequence length
        summed = masked_hidden.sum(dim=1)  # (batch, hidden_dim)
        
        # Count non-padding tokens
        counts = mask.sum(dim=1).clamp(min=1e-9)  # (batch, 1), avoid division by zero
        
        # Average
        mean_pooled = summed / counts  # (batch, hidden_dim)
        return mean_pooled
    
    @staticmethod
    def _max_pooling(hidden_states, attention_mask):
        """
        Max pooling: Take maximum value per dimension across all tokens.
        
        Padding tokens are masked to -inf before taking max.
        """
        # Expand mask
        mask = attention_mask.unsqueeze(-1).float()  # (batch, seq_len, 1)
        
        # Mask padding tokens with very negative values
        masked_hidden = hidden_states.masked_fill(mask == 0, -1e9)
        
        # Take max over sequence dimension
        max_pooled, _ = masked_hidden.max(dim=1)  # (batch, hidden_dim)
        return max_pooled
    
    @staticmethod
    def _cls_pooling(hidden_states):
        """
        CLS token pooling: Use the first token ([CLS]) representation.
        
        Common for BERT-based models.
        """
        return hidden_states[:, 0, :]  # (batch, hidden_dim)
    
    @staticmethod
    def _last_token_pooling(hidden_states, attention_mask):
        """
        Last token pooling: Use the last non-padding token representation.
        
        Useful for GPT-like models where the last token contains summary.
        """
        batch_size, seq_len, hidden_dim = hidden_states.shape
        
        # Find the index of the last non-padding token for each sequence
        # attention_mask: (batch, seq_len), 1 for real tokens, 0 for padding
        sequence_lengths = attention_mask.sum(dim=1) - 1  # (batch,) - indices are 0-indexed
        sequence_lengths = sequence_lengths.clamp(min=0)  # Ensure non-negative
        
        # Gather last token for each sequence
        batch_indices = torch.arange(batch_size, device=hidden_states.device)
        last_hidden = hidden_states[batch_indices, sequence_lengths, :]  # (batch, hidden_dim)
        
        return last_hidden

