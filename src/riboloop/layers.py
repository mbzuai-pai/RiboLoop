"""RiboLoop building blocks.

Several primitives are adapted from RNA-FM (ml4bio/RNA-FM, MIT-licensed) for
exact parity — `gelu`, `LearnedPositionalEmbedding`, `RobertaLMHead` — and the
depth-conditioned gating follows Déjà View (nv-tlabs/dvlt) `IntervalDepthScaling`
/ `DepthScaledAttentionBlock`. See `NOTICE` and `THIRD_PARTY_LICENSES.md`.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def gelu(x: torch.Tensor) -> torch.Tensor:
    """Exact-erf GELU (RNA-FM/ESM-1b convention)."""
    return x * 0.5 * (1.0 + torch.erf(x / math.sqrt(2.0)))


class LearnedPositionalEmbedding(nn.Embedding):
    """Learned absolute positions with a padding offset (adapted from RNA-FM).

    `num_embeddings` real positions; the table is sized `num_embeddings +
    padding_idx + 1` and the first real token gets position id `padding_idx + 1`.
    """

    def __init__(self, num_embeddings: int, embedding_dim: int, padding_idx: int):
        num_embeddings_ = num_embeddings + padding_idx + 1
        super().__init__(num_embeddings_, embedding_dim, padding_idx)
        self.max_positions = num_embeddings

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        mask = input_ids.ne(self.padding_idx).int()
        positions = (torch.cumsum(mask, dim=1).type_as(mask) * mask).long() + self.padding_idx
        return F.embedding(positions, self.weight, self.padding_idx)


class IntervalDepthScaling(nn.Module):
    """Déjà-View interval depth scaling → 3 per-channel gates (s_attn, s_ffn, s_state).

    Sinusoidally embeds both interval endpoints (t_k, t_{k+1}), concatenates, and
    maps through a small SiLU MLP. The last layer is zero-initialised and a `+1`
    centre makes every gate ≈ 1 at init, so the block starts as a plain
    Transformer regardless of the interval.
    """

    def __init__(
        self, dim: int, time_embed_dim: int = 64, mlp_hidden: int = 64, num_gates: int = 3, max_period: float = 10000.0
    ):
        super().__init__()
        assert time_embed_dim % 2 == 0, "time_embed_dim must be even"
        self.dim = dim
        self.num_gates = num_gates
        self.time_embed_dim = time_embed_dim
        self.max_period = max_period
        self.register_buffer("freqs", self._make_freqs(), persistent=False)
        self.proj = nn.Sequential(
            nn.Linear(2 * time_embed_dim, mlp_hidden),
            nn.SiLU(),
            nn.Linear(mlp_hidden, num_gates * dim),
        )
        nn.init.zeros_(self.proj[-1].weight)
        nn.init.zeros_(self.proj[-1].bias)

    def _make_freqs(self) -> torch.Tensor:
        half = self.time_embed_dim // 2
        return torch.exp(-math.log(self.max_period) * torch.arange(half, dtype=torch.float32) / half)

    @torch.no_grad()
    def reset_freqs(self) -> None:
        """Refill `freqs`: transformers 5 leaves non-persistent buffers empty when loading a checkpoint."""
        self.freqs.copy_(self._make_freqs())

    def _sinusoidal(self, t: torch.Tensor) -> torch.Tensor:
        args = t.unsqueeze(-1) * self.freqs.to(t.dtype)  # (B, half)
        return torch.cat([args.cos(), args.sin()], dim=-1)  # (B, time_embed_dim)

    def forward(self, t_now: torch.Tensor, t_next: torch.Tensor) -> torch.Tensor:
        emb = torch.cat([self._sinusoidal(t_now), self._sinusoidal(t_next)], dim=-1)
        emb = emb.to(self.proj[0].weight.dtype)  # match gate-MLP weight dtype (pure-bf16 safe)
        return self.proj(emb) + 1.0  # (B, num_gates * dim)


class SelfAttention(nn.Module):
    """Bidirectional multi-head self-attention via SDPA (memory-efficient).

    q/k/v/o projections carry bias and there is no add_bias_kv — matching RNA-FM
    (ESM-1b). SDPA applies the 1/sqrt(head_dim) scaling internally.
    """

    def __init__(self, dim: int, num_heads: int, attn_dropout: float = 0.0, qkv_bias: bool = True):
        super().__init__()
        assert dim % num_heads == 0
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.attn_dropout = attn_dropout
        self.q_proj = nn.Linear(dim, dim, bias=qkv_bias)
        self.k_proj = nn.Linear(dim, dim, bias=qkv_bias)
        self.v_proj = nn.Linear(dim, dim, bias=qkv_bias)
        self.out_proj = nn.Linear(dim, dim, bias=qkv_bias)

    def forward(self, x: torch.Tensor, key_padding_mask: torch.Tensor | None = None) -> torch.Tensor:
        B, N, C = x.shape
        H, Hd = self.num_heads, self.head_dim
        q = self.q_proj(x).view(B, N, H, Hd).transpose(1, 2)
        k = self.k_proj(x).view(B, N, H, Hd).transpose(1, 2)
        v = self.v_proj(x).view(B, N, H, Hd).transpose(1, 2)
        attn_mask = None
        if key_padding_mask is not None:  # (B, N) bool, True = pad → masked out
            attn_mask = torch.zeros(B, 1, 1, N, dtype=q.dtype, device=q.device)
            attn_mask = attn_mask.masked_fill(key_padding_mask[:, None, None, :], float("-inf"))
        out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=attn_mask,
            dropout_p=self.attn_dropout if self.training else 0.0,
        )
        out = out.transpose(1, 2).reshape(B, N, C)
        return self.out_proj(out)


class RiboLoopBlock(nn.Module):
    """One shared Pre-LN block with LayerScale + depth-conditioned gates.

    Per step (gates broadcast over tokens):
        z'  = z  + s_attn  ⊙ LayerScale(MHA(LN(z)))
        z̃  = z' + s_ffn   ⊙ LayerScale(FFN(LN(z')))
        out = s_state ⊙ z̃
    """

    def __init__(
        self,
        dim: int,
        num_heads: int,
        ffn_dim: int,
        attn_dropout: float = 0.0,
        hidden_dropout: float = 0.0,
        layerscale_init: float = 1e-2,
        layer_norm_eps: float = 1e-5,
        qkv_bias: bool = True,
    ):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, eps=layer_norm_eps)
        self.attn = SelfAttention(dim, num_heads, attn_dropout, qkv_bias)
        self.norm2 = nn.LayerNorm(dim, eps=layer_norm_eps)
        self.fc1 = nn.Linear(dim, ffn_dim)
        self.fc2 = nn.Linear(ffn_dim, dim)
        self.ls1 = nn.Parameter(layerscale_init * torch.ones(dim))
        self.ls2 = nn.Parameter(layerscale_init * torch.ones(dim))
        self.dropout = nn.Dropout(hidden_dropout)

    def forward(
        self, x: torch.Tensor, gates: torch.Tensor, key_padding_mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        s_attn, s_ffn, s_state = gates.chunk(3, dim=-1)
        s_attn = s_attn.unsqueeze(1)  # (B, 1, dim)
        s_ffn = s_ffn.unsqueeze(1)
        s_state = s_state.unsqueeze(1)
        a = self.ls1 * self.attn(self.norm1(x), key_padding_mask)
        x = x + self.dropout(s_attn * a)
        m = self.ls2 * self.fc2(gelu(self.fc1(self.norm2(x))))
        x = x + self.dropout(s_ffn * m)
        return s_state * x


class RobertaLMHead(nn.Module):
    """MLM head: dense → GELU → LayerNorm → tied decoder + bias (from RNA-FM)."""

    def __init__(self, embed_dim: int, output_dim: int, weight: torch.Tensor, layer_norm_eps: float = 1e-5):
        super().__init__()
        self.dense = nn.Linear(embed_dim, embed_dim)
        self.layer_norm = nn.LayerNorm(embed_dim, eps=layer_norm_eps)
        self.weight = weight
        self.bias = nn.Parameter(torch.zeros(output_dim))

    def forward(self, features: torch.Tensor, masked_tokens: torch.Tensor | None = None) -> torch.Tensor:
        if masked_tokens is not None:
            features = features[masked_tokens, :]
        x = self.dense(features)
        x = gelu(x)
        x = self.layer_norm(x)
        return F.linear(x, self.weight) + self.bias
