"""Beta: fixed T=5 RNA encoders with a shared Core (Beta 33M: P1/R2/C1; Beta 160M: P1/R6/C1)."""

from __future__ import annotations

from typing import cast

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from transformers import PretrainedConfig, PreTrainedModel
from transformers.modeling_outputs import BaseModelOutput, MaskedLMOutput


class FixedSandwichConfig(PretrainedConfig):
    """Configuration of a Beta model: a Prelude, a shared Core run T=5 times, and a Coda."""

    model_type = "riboloop_fixed_sandwich"
    pad_token_id: int

    def __init__(
        self,
        vocab_size: int = 25,
        hidden_size: int = 768,
        num_attention_heads: int = 12,
        ffn_dim: int = 2560,
        num_prelude_layers: int = 1,
        num_recurrent_layers: int = 2,
        num_coda_layers: int = 1,
        inference_k: int = 5,
        max_position_embeddings: int = 1024,
        norm_eps: float = 1e-5,
        rope_theta: float = 10000.0,
        pad_token_id: int = 1,
        tie_word_embeddings: bool = True,
        **kwargs,
    ):
        super().__init__(  # type: ignore[call-arg]  # transformers 5 types these as extra kwargs
            pad_token_id=pad_token_id, tie_word_embeddings=tie_word_embeddings, **kwargs
        )
        layout = (num_prelude_layers, num_recurrent_layers, num_coda_layers)
        if layout not in ((1, 2, 1), (1, 6, 1)) or inference_k != 5:
            raise ValueError("Fixed Sandwich requires P1/R2/C1 or P1/R6/C1, with T=5")
        if hidden_size % num_attention_heads or (hidden_size // num_attention_heads) % 2:
            raise ValueError("RoPE requires an even head dimension and hidden_size divisible by heads")
        if not tie_word_embeddings:
            raise ValueError("Fixed Sandwich requires tied token embeddings and decoder weights")
        if vocab_size != 25 or pad_token_id != 1:
            raise ValueError("Fixed Sandwich requires the RNA-FM 25-token vocabulary with pad_token_id=1")
        if norm_eps != 1e-5 or rope_theta != 10000.0:
            raise ValueError("Fixed Sandwich requires norm_eps=1e-5 and rope_theta=10000")
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.num_attention_heads = num_attention_heads
        self.ffn_dim = ffn_dim
        self.num_prelude_layers = num_prelude_layers
        self.num_recurrent_layers = num_recurrent_layers
        self.num_coda_layers = num_coda_layers
        self.inference_k = inference_k
        self.max_position_embeddings = max_position_embeddings
        self.norm_eps = norm_eps
        self.rope_theta = rope_theta
        self.pad_token_id = pad_token_id
        self.auto_map = {
            "AutoConfig": "modeling_fixed_sandwich.FixedSandwichConfig",
            "AutoModel": "modeling_fixed_sandwich.FixedSandwichModel",
            "AutoModelForMaskedLM": "modeling_fixed_sandwich.FixedSandwichForMaskedLM",
            "AutoTokenizer": ["tokenization_riboloop.RiboLoopTokenizer", None],
        }

    @property
    def effective_depth(self) -> int:
        return self.num_prelude_layers + self.inference_k * self.num_recurrent_layers + self.num_coda_layers


def rope_tables(position_ids: torch.Tensor, head_dim: int, theta: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Split-half RoPE cos/sin, shaped to broadcast over heads: (B, S, 1, head_dim / 2), fp32."""
    inv_freq = theta ** (-torch.arange(0, head_dim, 2, device=position_ids.device).float() / head_dim)
    angles = position_ids.float().unsqueeze(-1) * inv_freq
    return angles.cos().unsqueeze(2), angles.sin().unsqueeze(2)


class FixedSandwichAttention(nn.Module):
    """Biased QKV attention with full split-half RoPE and visible right context."""

    def __init__(self, config: FixedSandwichConfig):
        super().__init__()
        self.num_heads = config.num_attention_heads
        self.head_dim = config.hidden_size // self.num_heads
        self.rope_theta = config.rope_theta
        self.Wqkv = nn.Linear(config.hidden_size, 3 * config.hidden_size)
        self.proj = nn.Linear(config.hidden_size, config.hidden_size)

    def forward(
        self,
        x: torch.Tensor,
        position_ids: torch.Tensor,
        attention_mask: torch.Tensor | None,
        rope: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        B, S, D = x.shape
        q, k, v = (t.view(B, S, self.num_heads, self.head_dim) for t in self.Wqkv(x).chunk(3, -1))
        cos, sin = rope_tables(position_ids, self.head_dim, self.rope_theta) if rope is None else rope

        def rotate(t: torch.Tensor) -> torch.Tensor:
            first, second = t.float().chunk(2, -1)
            return torch.cat((first * cos - second * sin, second * cos + first * sin), -1).to(t.dtype)

        q, k, v = rotate(q).transpose(1, 2), rotate(k).transpose(1, 2), v.transpose(1, 2)
        # A batch without padding needs no mask, which lets SDPA use its flash kernel.
        mask = None if attention_mask is None else attention_mask[:, None, None, :].bool()
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=False)
        return self.proj(y.transpose(1, 2).reshape(B, S, D))


class FixedSandwichMLP(nn.Module):
    """SwiGLU with biased input and output projections."""

    def __init__(self, config: FixedSandwichConfig):
        super().__init__()
        self.fc = nn.Linear(config.hidden_size, 2 * config.ffn_dim)
        self.proj = nn.Linear(config.ffn_dim, config.hidden_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate, value = self.fc(x).chunk(2, -1)
        return self.proj(F.silu(gate) * value)


class FixedSandwichBlock(nn.Module):
    """Pre-LayerNorm attention and MLP, each added to its original residual."""

    def __init__(self, config: FixedSandwichConfig):
        super().__init__()
        self.norm_1 = nn.LayerNorm(config.hidden_size, eps=config.norm_eps)
        self.attn = FixedSandwichAttention(config)
        self.norm_2 = nn.LayerNorm(config.hidden_size, eps=config.norm_eps)
        self.mlp = FixedSandwichMLP(config)

    def forward(
        self,
        x: torch.Tensor,
        position_ids: torch.Tensor,
        attention_mask: torch.Tensor | None,
        rope: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        x = x + self.attn(self.norm_1(x), position_ids, attention_mask, rope)
        return x + self.mlp(self.norm_2(x))


class FixedSandwichPreTrainedModel(PreTrainedModel):
    config: FixedSandwichConfig
    config_class = FixedSandwichConfig  # type: ignore[assignment]
    base_model_prefix = "riboloop"
    supports_gradient_checkpointing = True
    _no_split_modules = ["FixedSandwichBlock"]

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, nn.Linear | nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if isinstance(module, nn.Linear) and module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.LayerNorm):
            nn.init.ones_(module.weight)
            nn.init.zeros_(module.bias)


class FixedSandwichModel(FixedSandwichPreTrainedModel):
    """Beta encoder: the Prelude output passes through the shared Core T=5 times, then the Coda."""

    uses_noise_initial_state = False

    def __init__(self, config: FixedSandwichConfig):
        super().__init__(config)
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.prelude = nn.ModuleList(FixedSandwichBlock(config) for _ in range(config.num_prelude_layers))
        self.core = nn.ModuleList(FixedSandwichBlock(config) for _ in range(config.num_recurrent_layers))
        self.coda = nn.ModuleList(FixedSandwichBlock(config) for _ in range(config.num_coda_layers))
        self.final_norm = nn.LayerNorm(config.hidden_size, eps=config.norm_eps)
        self.gradient_checkpointing = False
        self.post_init()

    def get_input_embeddings(self):
        return self.embed_tokens

    def set_input_embeddings(self, value):
        self.embed_tokens = value

    def _run_blocks(
        self,
        blocks: nn.ModuleList,
        state: torch.Tensor,
        positions: torch.Tensor,
        mask: torch.Tensor | None,
        rope: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        for block in blocks:
            if self.gradient_checkpointing and self.training:
                state = checkpoint(block, state, positions, mask, rope, use_reentrant=False)
            else:
                state = block(state, positions, mask, rope)
        return state

    def compile_blocks(self, **options) -> None:
        """torch.compile every block in place; parameter names and state_dict keys are unchanged."""
        for block in (*self.prelude, *self.core, *self.coda):
            block.compile(**options)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        k: int | None = None,
        position_ids: torch.Tensor | None = None,
        unpadded: bool = False,
    ) -> BaseModelOutput:
        """`unpadded=True` asserts, without a device sync, that no row has padding: attention then runs unmasked."""
        if k is not None and k != 5:
            raise ValueError("Beta models run at a fixed depth T=5; call them without k (or with k=5)")
        if input_ids.shape[1] > self.config.max_position_embeddings:
            raise ValueError("Input exceeds max_position_embeddings")
        mask = input_ids.ne(self.config.pad_token_id) if attention_mask is None else attention_mask.bool()
        positions = (mask.long().cumsum(-1) - 1).clamp_min(0) if position_ids is None else position_ids
        # RoPE tables are computed once per forward and shared by every block application.
        head_dim = self.config.hidden_size // self.config.num_attention_heads
        rope = rope_tables(positions, head_dim, self.config.rope_theta)
        block_mask = None if unpadded else mask
        state = self._run_blocks(self.prelude, self.embed_tokens(input_ids), positions, block_mask, rope)
        for _ in range(5):
            state = self._run_blocks(self.core, state, positions, block_mask, rope)
        state = self._run_blocks(self.coda, state, positions, block_mask, rope)
        return BaseModelOutput(last_hidden_state=cast(torch.FloatTensor, self.final_norm(state)))


class FixedSandwichForMaskedLM(FixedSandwichPreTrainedModel):
    """Final-step Dense → GELU → LayerNorm → tied decoder with vocabulary bias."""

    _tied_weights_keys = {"lm_head.weight": "riboloop.embed_tokens.weight"}  # type: ignore[assignment]
    uses_noise_initial_state = False

    def __init__(self, config: FixedSandwichConfig):
        super().__init__(config)
        self.riboloop = FixedSandwichModel(config)
        self.lm_transform = nn.Sequential(
            nn.Linear(config.hidden_size, config.hidden_size),
            nn.GELU(),
            nn.LayerNorm(config.hidden_size, eps=config.norm_eps),
        )
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size)
        self.post_init()

    def get_input_embeddings(self):
        return self.riboloop.embed_tokens

    def set_input_embeddings(self, value):
        self.riboloop.embed_tokens = value

    def get_output_embeddings(self):
        return self.lm_head

    def set_loop_checkpointing(self, enabled: bool = True) -> None:
        self.riboloop.gradient_checkpointing = enabled

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        labels: torch.Tensor | None = None,
        k: int | None = None,
        position_ids: torch.Tensor | None = None,
        return_dict: bool = True,
        intermediate_step: int | None = None,
        unpadded: bool = False,
    ) -> MaskedLMOutput | tuple:
        if intermediate_step is not None:
            raise ValueError("Fixed Sandwich uses final-step MLM only")
        output = self.riboloop(input_ids, attention_mask, k, position_ids, unpadded)
        logits = self.lm_head(self.lm_transform(output.last_hidden_state))
        loss = None
        if labels is not None:
            loss = F.cross_entropy(logits.float().reshape(-1, self.config.vocab_size), labels.reshape(-1))
        if not return_dict:
            return (loss, logits) if loss is not None else (logits,)
        return MaskedLMOutput(loss=cast(torch.FloatTensor | None, loss), logits=logits)
