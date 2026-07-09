# Fusion Methods

**File**: `src/fusion.py`

12 fusion strategies to combine encoder (768-dim) and decoder (3072-dim) representations.

## Two Groups

The fusion methods are split into two groups based on whether they natively support different input dimensions:

### Group 1: Dimension-Agnostic (`NO_PROJ_METHODS`)

These handle `d_enc != d_dec` internally via learnable projections. No external `decoder_proj` is needed.

| Method | Input | Output | Learnable Params |
|--------|-------|--------|-----------------|
| `concat` | `[u; v]` | `Linear(d1+d2, out)` | Projection layer |
| `mlp` | `[u; v]` | 3-layer MLP | MLP weights |
| `gated` | `u, v` | `z * tanh(W_u*u) + (1-z) * tanh(W_v*v)` | W_u, W_v, W_z |
| `cross_attention` | `Q=u, KV=v` | MultiheadAttention | MHA + output proj |
| `grouped_query_attention` | `Q=u, KV=v` | GQA with shared KV | Q/K/V projections |
| `flash_attention` | `Q=u, KV=v` | SDPA (Flash) | Q/K/V projections |
| `mixture_of_experts` | `[u; v]` | Top-K gating over N experts | Gate + expert MLPs |

### Group 2: Dimension-Sensitive

Require `decoder_proj: Linear(3072, 768)` to align dimensions first. Then both inputs have the same size `d = 768`.

| Method | Operation | Formula |
|--------|-----------|---------|
| `infersent` | `[u; v; \|u-v\|; u*v]` | 4-way concat → Linear |
| `max_pooling` | Element-wise max | `max(u, v) → Linear` |
| `mean_pooling` | Element-wise mean | `(u+v)/2 → Linear` |
| `weighted_sum` | Learnable weight | `σ(α)*u + (1-σ(α))*v → Linear` |
| `self_attention` | Transformer over [u, v] | `TransformerEncoderLayer → mean pool → Linear` |

---

## Detailed Descriptions

### ConcatFusion
```
f = ReLU(Dropout(Linear([u; v], output_dim)))
```
Simple concatenation followed by a linear projection with dropout and ReLU.

### MLPFusion
```
f = Linear(Linear(Linear([u; v], hidden), hidden//2), output_dim)
```
Three-layer MLP over the concatenated vector.

### GatedFusion (GMU)
**Paper**: Arevalo et al., 2017 — Gated Multimodal Unit.
```
h_u = tanh(W_u * u)
h_v = tanh(W_v * v)
z   = sigmoid(W_z * [u; v])
f   = Dropout(z * h_u + (1-z) * h_v)
```
The gate `z` learns to balance encoder vs decoder contributions per dimension.

### CrossAttentionFusion
**Paper**: Vaswani et al., 2017 — Multi-Head Attention.
```
Q = u.unsqueeze(1)    # (B, 1, d_enc)
K = v.unsqueeze(1)    # (B, 1, d_dec)
V = v.unsqueeze(1)
attn_out = MHA(Q, K, V)   # PyTorch handles W_Q, W_K, W_V internally
f = output_proj(attn_out)
```
Uses PyTorch's `nn.MultiheadAttention` with `kdim` and `vdim` set to the decoder dimension.

### GroupedQueryAttentionFusion
**Paper**: Ainslie et al., 2023 — GQA.

Shares KV heads across groups of query heads to reduce computation:
```
Q = W_q(u) → (B, 1, H, d_head)
K = W_k(v) → (B, 1, G, d_head)   # G = num_kv_groups
V = W_v(v) → (B, 1, G, d_head)
# Repeat KV: (B, 1, G, d_head) → (B, 1, H, d_head)
attn = softmax(Q @ K^T / sqrt(d_head)) @ V
f = out_proj(attn)
```

### FlashAttentionFusion
**Paper**: Dao et al., 2022.

Uses PyTorch's `F.scaled_dot_product_attention` which auto-selects FlashAttention on CUDA:
```python
with torch.backends.cuda.sdp_kernel(enable_flash=True, enable_math=True, enable_mem_efficient=True):
    context = F.scaled_dot_product_attention(q, k, val)
```

### MixtureOfExpertsFusion
**Paper**: Shazeer et al., 2017.

```
x = [u; v]
logits = gate(x) + noise * softplus(x @ W_noise)
top_k_gates = softmax(top_k(logits, K))
f = Σ_k gate_k * expert_k(x)
aux_loss = (std(importance) / mean(importance))^2   # Load balancing
```

Returns `(fused_output, aux_loss)`. The auxiliary loss is added to the main cross-entropy loss weighted by `moe_aux_loss_weight`.

### InferSentFusion
**Paper**: Conneau et al., 2017.
```
f = Linear([u; v; |u-v|; u*v], output_dim)
```
The 4-way feature vector captures similarity, difference, and element-wise interaction.

### SelfAttentionFusion
Treats encoder and decoder as a 2-token sequence:
```
seq = stack([u, v], dim=1)    # (B, 2, d)
out = TransformerEncoderLayer(seq)   # Pre-norm (norm_first=True)
f = output_proj(mean_pool(out))      # Average both tokens
```
Uses LayerNorm on input and pre-normalization for stability.

### MaxPoolingFusion
```
f = ReLU(Dropout(Linear(max(u, v))))
```

### MeanPoolingFusion
```
f = ReLU(Dropout(Linear((u + v) / 2)))
```

### WeightedSumFusion
```
w = sigmoid(learnable_scalar)
f = ReLU(Dropout(Linear(w * u + (1-w) * v)))
```

---

## Helper: `_choose_num_heads`

For attention-based methods (cross, GQA, flash), the system auto-selects a valid number of heads that:
1. Divides the embed dimension (PyTorch requirement)
2. Keeps per-head dimension >= `min_head_dim` (default 32)

```python
for h in range(cap, 0, -1):
    if embed_dim % h == 0:
        return h
```
