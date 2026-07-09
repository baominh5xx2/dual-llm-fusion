"""
Fusion methods for combining encoder and decoder representations.
Each fusion method follows its original paper's formulation.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


def _choose_num_heads(embed_dim: int, requested_heads: int, min_head_dim: int = 16) -> int:
    """Pick a Multi-Head Attention head count that is valid and small-model friendly.

    Constraints:
    - Must divide embed_dim (PyTorch requirement).
    - Prefer fewer heads when embed_dim is small (keep head_dim >= min_head_dim).
    """
    if embed_dim <= 0:
        return 1
    requested_heads = max(int(requested_heads), 1)

    # Keep per-head dimension reasonably sized for small models.
    max_heads_by_dim = max(embed_dim // max(int(min_head_dim), 1), 1)
    cap = min(requested_heads, max_heads_by_dim, embed_dim)

    for h in range(cap, 0, -1):
        if embed_dim % h == 0:
            return h
    return 1

# GROUP 1: Dimension-Agnostic Methods (support d1 != d2 natively)
# These methods contain internal projections that handle different input dims.

class ConcatFusion(nn.Module):
    """
    Simple Concatenation.
    Paper: Standard Deep Learning practice.
    Math: f = [u; v]
    """
    def __init__(self, input_dim1, input_dim2, output_dim, dropout_rate=0.1):
        super().__init__()
        # Output projection to bring concatenated vector to desired output size
        self.projection = nn.Sequential(
            nn.Dropout(dropout_rate),
            nn.Linear(input_dim1 + input_dim2, output_dim),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
        )
    
    def forward(self, u, v):
        fused = torch.cat([u, v], dim=-1)
        return self.projection(fused)


class MLPFusion(nn.Module):
    """
    MLP Fusion.
    Paper: Standard Deep Learning practice.
    Math: f = MLP([u; v])
    """
    def __init__(self, input_dim1, input_dim2, output_dim, hidden_dim=None, dropout_rate=0.1):
        super().__init__()
        fusion_input_dim = input_dim1 + input_dim2
        if hidden_dim is None:
            hidden_dim = fusion_input_dim // 2
            
        self.mlp = nn.Sequential(
            nn.Linear(fusion_input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(hidden_dim // 2, output_dim),
        )
    
    def forward(self, u, v):
        concat = torch.cat([u, v], dim=-1)
        return self.mlp(concat)


class GatedFusion(nn.Module):
    """
    Gated Multimodal Unit (GMU).
    Paper: Arevalo et al., 2017.
    Math: 
        h_u = tanh(W_u * u)
        h_v = tanh(W_v * v)
        z = sigmoid(W_z * [u; v])
        f = z * h_u + (1-z) * h_v
    """
    def __init__(self, input_dim1, input_dim2, output_dim, dropout_rate=0.1):
        super().__init__()
        
        # Internal projections (W_u, W_v) handling different input dims
        self.linear_u = nn.Linear(input_dim1, output_dim, bias=False)
        self.linear_v = nn.Linear(input_dim2, output_dim, bias=False)
        
        # Gating mechanism (W_z) handling concatenated inputs
        self.linear_z = nn.Linear(input_dim1 + input_dim2, output_dim, bias=False)
        
        self.tanh = nn.Tanh()
        self.sigmoid = nn.Sigmoid()
        self.dropout = nn.Dropout(dropout_rate)
    
    def forward(self, u, v):
        h_u = self.tanh(self.linear_u(u))
        h_v = self.tanh(self.linear_v(v))
        
        concat = torch.cat([u, v], dim=-1)
        z = self.sigmoid(self.linear_z(concat))
        
        return self.dropout(z * h_u + (1 - z) * h_v)


class CrossAttentionFusion(nn.Module):
    """
    Cross Attention Fusion.
    Paper: Vaswani et al., 2017 (Transformer mechanism).
    Math: Attention(Q, K, V)
    Internal projection matrices W_Q, W_K, W_V handle dimension matching.
    """
    def __init__(self, input_dim_q, input_dim_kv, output_dim, num_heads=2, dropout_rate=0.1, min_head_dim: int = 16):
        super().__init__()

        # Small-model friendly: ensure num_heads divides embed_dim and head_dim isn't tiny.
        num_heads = _choose_num_heads(embed_dim=int(input_dim_q), requested_heads=num_heads, min_head_dim=min_head_dim)
        
        self.mha = nn.MultiheadAttention(
            embed_dim=input_dim_q,      # Query dimension (Encoder)
            num_heads=num_heads,
            dropout=dropout_rate,
            kdim=input_dim_kv,          # Key dimension (Decoder) - PyTorch handles W_K shape
            vdim=input_dim_kv,          # Value dimension (Decoder) - PyTorch handles W_V shape
            batch_first=True
        )
        
        # Output projection to desired dimension
        self.output_proj = nn.Sequential(
            nn.Dropout(dropout_rate),
            nn.Linear(input_dim_q, output_dim),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
        )
    
    def forward(self, u, v):
        # u: Query source (Encoder), v: Key/Value source (Decoder)
        query = u.unsqueeze(1)
        key = v.unsqueeze(1)
        value = v.unsqueeze(1)
        
        attn_out, _ = self.mha(query, key, value)
        return self.output_proj(attn_out.squeeze(1))


class MixtureOfExpertsFusion(nn.Module):
    """
    Mixture of Experts (MoE).
    Paper: Shazeer et al., 2017.
    Experts and Gating Network are FFNs that can take any concatenated input size.
    """
    def __init__(self, input_dim1, input_dim2, output_dim, num_experts=4, top_k=2, noise_std=1.0, dropout_rate=0.1):
        super().__init__()
        self.num_experts = num_experts
        self.top_k = min(top_k, num_experts)
        self.noise_std = noise_std
        
        fusion_input_dim = input_dim1 + input_dim2
        
        # Experts: FFNs taking concatenated input
        self.experts = nn.ModuleList([
            nn.Sequential(
                nn.Linear(fusion_input_dim, output_dim),
                nn.ReLU(),
                nn.Dropout(dropout_rate),
            ) for _ in range(num_experts)
        ])
        
        # Gating Network: Linear layer taking concatenated input
        self.gate = nn.Linear(fusion_input_dim, num_experts)
        self.w_noise = nn.Parameter(torch.zeros(fusion_input_dim, num_experts))
    
    def forward(self, u, v):
        # Concatenate first
        x = torch.cat([u, v], dim=-1)
        
        # MoE Logic
        clean_logits = self.gate(x)
        
        if self.training:
            noise_stddev = F.softplus(x @ self.w_noise) + 1e-2
            noise = torch.randn_like(clean_logits) * noise_stddev * self.noise_std
            noisy_logits = clean_logits + noise
        else:
            noisy_logits = clean_logits
            
        top_logits, top_indices = torch.topk(noisy_logits, self.top_k, dim=-1)
        top_k_gates = F.softmax(top_logits, dim=-1)
        
        gates = torch.zeros_like(noisy_logits)
        gates.scatter_(1, top_indices, top_k_gates)
        
        expert_outputs = torch.stack([expert(x) for expert in self.experts], dim=1)
        fused = torch.einsum('be,beo->bo', gates, expert_outputs)
        
        # Load balancing loss
        load = (gates > 0).float().sum(0)
        importance = gates.sum(0)
        aux_loss = (importance.std() / (importance.mean() + 1e-10)) ** 2
        
        return fused, aux_loss


# GROUP 2: Dimension-Sensitive Methods (require d1 == d2)
# These methods perform element-wise operations. Pre-projection is required.

class InferSentFusion(nn.Module):
    """
    InferSent / BiLSTM-MaxPooling paper style.
    Math: [u; v; |u-v|; u*v] -> Requires u, v same size.
    """
    def __init__(self, input_dim, output_dim, dropout_rate=0.1):
        super().__init__()
        fusion_dim = input_dim * 4
        self.mlp = nn.Sequential(
            nn.Dropout(dropout_rate),
            nn.Linear(fusion_dim, output_dim),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
        )
    
    def forward(self, u, v):
        concat = torch.cat([u, v], dim=-1)
        diff = torch.abs(u - v)
        mult = u * v
        return self.mlp(torch.cat([concat, diff, mult], dim=-1))


class MaxPoolingFusion(nn.Module):
    def __init__(self, input_dim, output_dim, dropout_rate=0.1):
        super().__init__()
        self.proj = nn.Sequential(nn.Dropout(dropout_rate), nn.Linear(input_dim, output_dim), nn.ReLU())
    def forward(self, u, v):
        return self.proj(torch.max(u, v))

class MeanPoolingFusion(nn.Module):
    def __init__(self, input_dim, output_dim, dropout_rate=0.1):
        super().__init__()
        self.proj = nn.Sequential(nn.Dropout(dropout_rate), nn.Linear(input_dim, output_dim), nn.ReLU())
    def forward(self, u, v):
        return self.proj((u + v) / 2.0)

class WeightedSumFusion(nn.Module):
    def __init__(self, input_dim, output_dim, dropout_rate=0.1):
        super().__init__()
        self.alpha = nn.Parameter(torch.tensor(0.5))
        self.proj = nn.Sequential(nn.Dropout(dropout_rate), nn.Linear(input_dim, output_dim), nn.ReLU())
    def forward(self, u, v):
        w = torch.sigmoid(self.alpha)
        return self.proj(w * u + (1 - w) * v)

class SelfAttentionFusion(nn.Module):
    """
    Treats u and v as tokens in a sequence. All tokens must have same embedding dim.
    """
    def __init__(self, input_dim, output_dim, num_heads=4, dropout_rate=0.1, min_head_dim: int = 16):
        super().__init__()

        self.norm_in = nn.LayerNorm(input_dim)
        
        # Use num_heads directly from config (no auto-calculation)
        # Ensure it's valid for TransformerEncoderLayer (must divide input_dim)
        num_heads = int(num_heads)
        if input_dim % num_heads != 0:
            raise ValueError(
                f"num_heads ({num_heads}) must divide input_dim ({input_dim}). "
                f"Please adjust num_heads_self_attention in config."
            )

        # TransformerEncoderLayer default dim_feedforward=2048 is often too heavy for small models.
        dim_feedforward = min(max(int(input_dim) * 4, int(input_dim)), 512)
        
        self.transformer_layer = nn.TransformerEncoderLayer(
            d_model=input_dim, 
            nhead=num_heads, 
            dim_feedforward=dim_feedforward,
            dropout=dropout_rate, 
            batch_first=True,
            norm_first=True
        )
        
        self.output_proj = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, output_dim),
            nn.ReLU(),
            nn.Dropout(dropout_rate)
        )
    
    def forward(self, u, v):
        # Normalize inputs
        u = self.norm_in(u)
        v = self.norm_in(v)
        
        seq = torch.stack([u, v], dim=1)  # (B, 2, dim)
        out = self.transformer_layer(seq)
        
        pooled = out.mean(dim=1)  # (B, dim)
        
        return self.output_proj(pooled)


import math


class GroupedQueryAttentionFusion(nn.Module):
    """
    Grouped Query Attention (GQA) Fusion.
    Paper: Ainslie et al., 2023.
    Adapts Multi-Head Attention to share Key/Value heads across groups of Query heads.
    NATIVELY SUPPORTS DIFFERENT DIMS for Query (u) and Key/Val (v).
    """
    def __init__(self, input_dim_q, input_dim_kv, output_dim, num_heads=2, num_kv_groups=1, dropout_rate=0.1):
        super().__init__()
        assert num_heads % num_kv_groups == 0, "num_heads must be divisible by num_kv_groups"
        
        self.num_heads = num_heads
        self.num_kv_groups = num_kv_groups
        self.head_dim = output_dim // num_heads
        
        # Projections handled internally
        self.q_proj = nn.Linear(input_dim_q, output_dim)
        self.k_proj = nn.Linear(input_dim_kv, self.head_dim * num_kv_groups)
        self.v_proj = nn.Linear(input_dim_kv, self.head_dim * num_kv_groups)
        
        self.out_proj = nn.Sequential(
            nn.Dropout(dropout_rate),
            nn.Linear(output_dim, output_dim),
            nn.ReLU(),
            nn.Dropout(dropout_rate)
        )
        
    def forward(self, u, v):
        batch_size = u.size(0)
        
        # Project Q, K, V
        # Q: (B, num_heads, head_dim)
        q = self.q_proj(u).view(batch_size, 1, self.num_heads, self.head_dim)
        
        # K, V: (B, num_kv_groups, head_dim)
        k = self.k_proj(v).view(batch_size, 1, self.num_kv_groups, self.head_dim)
        val = self.v_proj(v).view(batch_size, 1, self.num_kv_groups, self.head_dim)
        
        # Repeat K/V for GQA (Broadcasting logic)
        # Each KV group is shared by (num_heads // num_kv_groups) query heads
        ratio = self.num_heads // self.num_kv_groups
        
        # (B, 1, G, D) -> (B, 1, G, ratio, D) -> (B, 1, G*ratio, D) -> (B, 1, H, D)
        k = k.unsqueeze(3).expand(-1, -1, -1, ratio, -1).reshape(batch_size, 1, self.num_heads, self.head_dim)
        val = val.unsqueeze(3).expand(-1, -1, -1, ratio, -1).reshape(batch_size, 1, self.num_heads, self.head_dim)
        
        # Standard Scaled Dot Product Attention
        # Q, K, V are now all aligned: (B, 1, H, D)
        # Permute for attention: (B, H, 1, D)
        q = q.permute(0, 2, 1, 3)
        k = k.permute(0, 2, 1, 3)
        val = val.permute(0, 2, 1, 3)
        
        # Attention scores: (B, H, 1, D) @ (B, H, D, 1) -> (B, H, 1, 1)
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        attn_weights = F.softmax(scores, dim=-1)
        
        # Context: (B, H, 1, 1) @ (B, H, 1, D) -> (B, H, 1, D)
        context = attn_weights @ val
        
        # Reshape back: (B, 1, H*D) -> (B, output_dim)
        context = context.permute(0, 2, 1, 3).reshape(batch_size, -1)
        
        return self.out_proj(context)


class FlashAttentionFusion(nn.Module):
    """
    Flash Attention Wrapper.
    Paper: Dao et al., 2022.
    Uses PyTorch's optimized scaled_dot_product_attention.
    Handles Different Input Dims natively via internal Q, K, V projections.
    """
    def __init__(self, input_dim_q, input_dim_kv, output_dim, num_heads=2, dropout_rate=0.1):
        super().__init__()
        
        self.num_heads = num_heads
        self.head_dim = output_dim // num_heads
        
        # Separate projections for Q (from Encoder) and K, V (from Decoder)
        self.q_proj = nn.Linear(input_dim_q, output_dim)
        self.k_proj = nn.Linear(input_dim_kv, output_dim)
        self.v_proj = nn.Linear(input_dim_kv, output_dim)
        
        self.out_proj = nn.Sequential(
            nn.Dropout(dropout_rate),
            nn.Linear(output_dim, output_dim),
            nn.ReLU(),
            nn.Dropout(dropout_rate)
        )

    def forward(self, u, v):
        batch_size = u.size(0)
        
        # Project and reshape for Multi-head attention
        # (B, D) -> (B, 1, H, HeadDim) -> (B, H, 1, HeadDim)
        q = self.q_proj(u).view(batch_size, 1, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(v).view(batch_size, 1, self.num_heads, self.head_dim).transpose(1, 2)
        val = self.v_proj(v).view(batch_size, 1, self.num_heads, self.head_dim).transpose(1, 2)
        
        # Use PyTorch's SDPA which defaults to FlashAttention on CUDA
        # (B, H, 1, HeadDim)
        with torch.backends.cuda.sdp_kernel(enable_flash=True, enable_math=True, enable_mem_efficient=True):
            context = F.scaled_dot_product_attention(q, k, val)
            
        # Reshape back: (B, 1, H*HeadDim) -> (B, OutputDim)
        context = context.transpose(1, 2).reshape(batch_size, -1)
        
        return self.out_proj(context)
