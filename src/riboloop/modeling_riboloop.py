"""RiboLoop HF-compatible model: one shared block looped K times.

`RiboLoopForMaskedLM` supports `save_pretrained` / `from_pretrained` /
`AutoModelForMaskedLM` (with `trust_remote_code=True`) for HF inference.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as torch_checkpoint
from transformers import PreTrainedModel
from transformers.modeling_outputs import MaskedLMOutput, ModelOutput

from .configuration_riboloop import RiboLoopConfig
from .layers import IntervalDepthScaling, LearnedPositionalEmbedding, RiboLoopBlock, RobertaLMHead


@dataclass
class RiboLoopOutput(ModelOutput):
    last_hidden_state: torch.FloatTensor | None = None
    intermediate_hidden_state: torch.FloatTensor | None = None


class RiboLoopPreTrainedModel(PreTrainedModel):
    config_class = RiboLoopConfig
    base_model_prefix = "riboloop"
    supports_gradient_checkpointing = True
    _no_split_modules = ["RiboLoopBlock"]

    def _init_weights(self, module: nn.Module) -> None:
        std = self.config.initializer_range
        if isinstance(module, nn.Linear):
            module.weight.data.normal_(mean=0.0, std=std)
            if module.bias is not None:
                module.bias.data.zero_()
        elif isinstance(module, nn.Embedding):
            module.weight.data.normal_(mean=0.0, std=std)
            if module.padding_idx is not None:
                module.weight.data[module.padding_idx].zero_()
        elif isinstance(module, nn.LayerNorm):
            module.bias.data.zero_()
            module.weight.data.fill_(1.0)
        elif isinstance(module, IntervalDepthScaling):
            module.reset_freqs()


class RiboLoopModel(RiboLoopPreTrainedModel):
    """Embeddings → shared looped block (depth-gated) → final LayerNorm."""

    def __init__(self, config: RiboLoopConfig):
        super().__init__(config)
        self.embed_scale = config.embed_scale
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size, padding_idx=config.pad_token_id)
        self.embed_positions = LearnedPositionalEmbedding(
            config.max_position_embeddings, config.hidden_size, config.pad_token_id
        )
        self.emb_layer_norm_before = (
            nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps) if config.emb_layer_norm_before else None
        )
        self.embedding_dropout = nn.Dropout(config.embedding_dropout)
        self.block = RiboLoopBlock(
            config.hidden_size,
            config.num_attention_heads,
            config.ffn_dim,
            attn_dropout=config.attention_dropout,
            hidden_dropout=config.hidden_dropout,
            layerscale_init=config.layerscale_init,
            layer_norm_eps=config.layer_norm_eps,
            qkv_bias=config.qkv_bias,
        )
        self.depth_scale = IntervalDepthScaling(config.hidden_size, config.time_embed_dim, config.gate_mlp_hidden)
        self.emb_layer_norm_after = (
            nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps) if config.emb_layer_norm_after else None
        )
        self.gradient_checkpointing = False
        self.post_init()

    def get_input_embeddings(self):
        return self.embed_tokens

    def set_input_embeddings(self, value):
        self.embed_tokens = value

    def _final_ln(self, x):
        return self.emb_layer_norm_after(x) if self.emb_layer_norm_after is not None else x

    def forward(self, input_ids, attention_mask=None, k=None, intermediate_step=None) -> RiboLoopOutput:
        config = self.config
        k = int(k) if k is not None else config.inference_k
        if k < 1:
            raise ValueError(f"k must be a positive integer, got {k}")
        padding_mask = input_ids.eq(config.pad_token_id) if attention_mask is None else attention_mask.eq(0)
        B = input_ids.size(0)

        x = self.embed_scale * self.embed_tokens(input_ids)
        x = x + self.embed_positions(input_ids)
        if self.emb_layer_norm_before is not None:
            x = self.emb_layer_norm_before(x)
        x = self.embedding_dropout(x)
        if config.pad_position_zeroing:
            x = x * (1.0 - padding_mask.unsqueeze(-1).to(x.dtype))

        device = x.device
        inter = None
        for i in range(k):
            t_now = torch.full((B,), i / k, device=device, dtype=torch.float32)
            t_next = torch.full((B,), (i + 1) / k, device=device, dtype=torch.float32)
            gates = self.depth_scale(t_now, t_next)
            if self.gradient_checkpointing and self.training:
                x = torch_checkpoint(self.block, x, gates, padding_mask, use_reentrant=False)
            else:
                x = self.block(x, gates, padding_mask)
            if intermediate_step is not None and (i + 1) == int(intermediate_step):
                inter = self._final_ln(x)
        return RiboLoopOutput(last_hidden_state=self._final_ln(x), intermediate_hidden_state=inter)


class RiboLoopForMaskedLM(RiboLoopPreTrainedModel):
    """RiboLoop + tied MLM head with final + intermediate-step MLM loss."""

    _tied_weights_keys = {"lm_head.weight": "riboloop.embed_tokens.weight"}

    def __init__(self, config: RiboLoopConfig):
        super().__init__(config)
        self.riboloop = RiboLoopModel(config)
        self.lm_head = RobertaLMHead(
            config.hidden_size, config.vocab_size, self.riboloop.embed_tokens.weight, config.layer_norm_eps
        )
        self.post_init()
        self._reset_special_inits()

    def get_input_embeddings(self):
        return self.riboloop.embed_tokens

    def set_input_embeddings(self, value):
        self.riboloop.embed_tokens = value

    def get_output_embeddings(self):
        return self.lm_head

    def tie_weights(self, *args, **kwargs):
        # transformers 5 passes missing_keys/recompute_mapping; tie through the base class, then explicitly.
        super().tie_weights(*args, **kwargs)
        self.lm_head.weight = self.riboloop.embed_tokens.weight

    def set_loop_checkpointing(self, enabled: bool = True):
        self.riboloop.gradient_checkpointing = enabled

    def _reset_special_inits(self):
        # Zero-init the gate MLP's last layer (+1 centre) → gates ≈ 1 at start.
        nn.init.zeros_(self.riboloop.depth_scale.proj[-1].weight)
        nn.init.zeros_(self.riboloop.depth_scale.proj[-1].bias)
        with torch.no_grad():
            self.riboloop.block.ls1.fill_(self.config.layerscale_init)
            self.riboloop.block.ls2.fill_(self.config.layerscale_init)
        self.lm_head.bias.data.zero_()
        self.tie_weights()

    @staticmethod
    def _mlm_loss(logits, labels):
        return F.cross_entropy(
            logits.view(-1, logits.size(-1)).float(), labels.view(-1), ignore_index=-100, reduction="mean"
        )

    def forward(
        self, input_ids, attention_mask=None, labels=None, k=None, intermediate_step=None, return_dict=True, **kwargs
    ) -> MaskedLMOutput | tuple[torch.Tensor, ...]:
        out = self.riboloop(input_ids, attention_mask=attention_mask, k=k, intermediate_step=intermediate_step)
        logits = self.lm_head(out.last_hidden_state)
        loss = None
        if labels is not None:
            loss = self._mlm_loss(logits, labels)
            if (
                intermediate_step is not None
                and out.intermediate_hidden_state is not None
                and self.config.intermediate_loss
            ):
                logits_j = self.lm_head(out.intermediate_hidden_state)
                loss = loss + self.config.intermediate_loss_weight * self._mlm_loss(logits_j, labels)
        if not return_dict:
            return (loss, logits) if loss is not None else (logits,)
        return MaskedLMOutput(loss=loss, logits=logits)
