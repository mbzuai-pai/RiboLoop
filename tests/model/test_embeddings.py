"""Tests for nucleotide and sequence embedding extraction."""

from __future__ import annotations

import pytest
import torch

from riboloop import (
    FixedSandwichConfig,
    FixedSandwichForMaskedLM,
    RiboLoopConfig,
    RiboLoopForMaskedLM,
    RiboLoopTokenizer,
    extract_embeddings,
)


def test_extract_embeddings_masks_specials_and_restores_mode() -> None:
    torch.manual_seed(0)
    model = RiboLoopForMaskedLM(
        RiboLoopConfig(
            hidden_size=24,
            num_attention_heads=4,
            ffn_dim=48,
            max_position_embeddings=32,
            time_embed_dim=8,
            gate_mlp_hidden=8,
        )
    ).train()
    tokenizer = RiboLoopTokenizer()

    output = extract_embeddings(model, tokenizer, ["ACGU", "NN"], k=2)

    assert model.training
    assert output.token_embeddings.shape == (2, 6, 24)
    assert output.sequence_embeddings.shape == (2, 24)
    assert output.nucleotide_mask.sum(dim=1).tolist() == [4, 2]
    manual = output.token_embeddings[0, output.nucleotide_mask[0]].mean(dim=0)
    # The two means add in a different order, so use float32 tolerances (allclose's atol=1e-8 fails near zero).
    torch.testing.assert_close(output.sequence_embeddings[0], manual)


def test_extract_embeddings_requires_input() -> None:
    model = RiboLoopForMaskedLM(
        RiboLoopConfig(hidden_size=16, num_attention_heads=4, ffn_dim=32, time_embed_dim=8, gate_mlp_hidden=8)
    )

    with pytest.raises(ValueError, match="at least one"):
        extract_embeddings(model, RiboLoopTokenizer(), [])


def test_released_fixed_depth_interface_does_not_receive_elastic_k(monkeypatch):
    model = FixedSandwichForMaskedLM(
        FixedSandwichConfig(hidden_size=16, num_attention_heads=4, ffn_dim=32, max_position_embeddings=32)
    ).train()
    model.config.num_recurrent_steps = 5
    original = model.riboloop.forward

    def fixed_forward(input_ids, attention_mask=None):
        return original(input_ids, attention_mask=attention_mask, k=5)

    # The published 33M encoder has this fixed-depth signature, without a k keyword.
    monkeypatch.setattr(model.riboloop, "forward", fixed_forward)
    tokenizer = RiboLoopTokenizer()
    default = extract_embeddings(model, tokenizer, "ACGU")
    explicit = extract_embeddings(model, tokenizer, "ACGU", k=5)
    torch.testing.assert_close(default.sequence_embeddings, explicit.sequence_embeddings)
    assert default.nucleotide_mask.sum() == 4 and model.training
    with pytest.raises(ValueError, match="fixed T=5"):
        extract_embeddings(model, tokenizer, "ACGU", k=12)
    assert model.training
