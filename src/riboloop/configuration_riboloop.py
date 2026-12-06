"""RiboLoop model configuration (HF `PretrainedConfig`)."""

from __future__ import annotations

from transformers import PretrainedConfig


class RiboLoopConfig(PretrainedConfig):
    """Config for a K-elastic looped RNA encoder.

    Defaults match RiboLoop Alpha 10M (one shared block looped K times, RNA-FM-aligned).
    """

    model_type = "riboloop"

    def __init__(
        self,
        vocab_size: int = 25,
        hidden_size: int = 640,
        num_attention_heads: int = 20,
        ffn_dim: int = 5120,
        max_position_embeddings: int = 1024,
        layer_norm_eps: float = 1e-5,
        hidden_dropout: float = 0.0,
        attention_dropout: float = 0.0,
        embedding_dropout: float = 0.0,
        layerscale_init: float = 1e-2,
        time_embed_dim: int = 64,
        gate_mlp_hidden: int = 64,
        emb_layer_norm_before: bool = True,
        emb_layer_norm_after: bool = True,
        embed_scale: float = 1.0,
        qkv_bias: bool = True,
        pad_position_zeroing: bool = True,
        initializer_range: float = 0.02,
        # loop / K
        k_min: int = 4,
        k_max: int = 20,
        inference_k: int = 12,
        beta_alpha: float = 2.0,
        beta_beta: float = 2.0,
        # objective
        intermediate_loss: bool = True,
        intermediate_loss_weight: float = 0.5,
        # special tokens (RNA-FM index parity)
        pad_token_id: int = 1,
        cls_token_id: int = 0,
        eos_token_id: int = 2,
        mask_token_id: int = 24,
        unk_token_id: int = 3,
        tie_word_embeddings: bool = True,
        **kwargs,
    ):
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.num_attention_heads = num_attention_heads
        self.ffn_dim = ffn_dim
        self.max_position_embeddings = max_position_embeddings
        self.layer_norm_eps = layer_norm_eps
        self.hidden_dropout = hidden_dropout
        self.attention_dropout = attention_dropout
        self.embedding_dropout = embedding_dropout
        self.layerscale_init = layerscale_init
        self.time_embed_dim = time_embed_dim
        self.gate_mlp_hidden = gate_mlp_hidden
        self.emb_layer_norm_before = emb_layer_norm_before
        self.emb_layer_norm_after = emb_layer_norm_after
        self.embed_scale = embed_scale
        self.qkv_bias = qkv_bias
        self.pad_position_zeroing = pad_position_zeroing
        self.initializer_range = initializer_range
        self.k_min = k_min
        self.k_max = k_max
        self.inference_k = inference_k
        self.beta_alpha = beta_alpha
        self.beta_beta = beta_beta
        self.intermediate_loss = intermediate_loss
        self.intermediate_loss_weight = intermediate_loss_weight
        self.cls_token_id = cls_token_id
        self.mask_token_id = mask_token_id
        self.unk_token_id = unk_token_id
        # Enable `AutoModelForMaskedLM.from_pretrained(..., trust_remote_code=True)`
        # once the modeling/tokenization files are saved alongside the checkpoint.
        self.auto_map = {
            "AutoConfig": "configuration_riboloop.RiboLoopConfig",
            "AutoModel": "modeling_riboloop.RiboLoopModel",
            "AutoModelForMaskedLM": "modeling_riboloop.RiboLoopForMaskedLM",
            "AutoTokenizer": ["tokenization_riboloop.RiboLoopTokenizer", None],
        }
        super().__init__(  # type: ignore[call-arg]  # transformers 5 types these as extra kwargs
            pad_token_id=pad_token_id,
            eos_token_id=eos_token_id,
            tie_word_embeddings=tie_word_embeddings,
            **kwargs,
        )

    @property
    def head_dim(self) -> int:
        return self.hidden_size // self.num_attention_heads
