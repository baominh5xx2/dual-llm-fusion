# Pooling Strategies

**File**: `src/pooling.py`

Extracts a single sentence-level vector from token-level hidden states `(B, seq_len, hidden_dim)`.

## Supported Methods

### Mean Pooling
**Paper**: Reimers & Gurevych, 2019 (Sentence-BERT)

```python
f = sum(h_i * mask_i) / sum(mask_i)
```
Averages all real token embeddings, ignoring padding. Most robust for sentence embeddings.

### Max Pooling
**Paper**: Conneau et al., 2017 (InferSent)

```python
f = max(h_i)  # after masking padding to -inf
```
Takes the maximum value per dimension across all tokens.

### CLS Pooling
**Paper**: Devlin et al., 2019 (BERT)

```python
f = h[0]   # First token ([CLS])
```
Uses the first token's representation. Common for BERT-class models.

### Last Token Pooling

```python
f = h[last_real_token]   # Last non-padding token
```
Takes the last real token. Useful for GPT-class models where the last token attends to all preceding tokens.

## Usage in Models

| Model | Encoder Pooling | Decoder Pooling |
|-------|----------------|-----------------|
| ViHLM (Hybrid) | mean / max / cls / last | mean / max / last |
| EncoderOnlyModel | Built-in classifier head (no custom pooling) | N/A |
| DecoderOnlyModel | N/A | mean / max / last |

## Implementation Notes

- All methods handle padding via `attention_mask`.
- Mean pooling uses `.clamp(min=1e-9)` to avoid division by zero.
- Max pooling masks padding with `-1e9` before taking max.
- Last token finds the index via `attention_mask.sum(dim=1) - 1`.
