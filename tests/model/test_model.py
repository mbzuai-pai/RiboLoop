"""Model-level tests for recurrence, K control, and the MLM head."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from transformers import AutoModel, AutoModelForMaskedLM

from riboloop import RiboLoopConfig, RiboLoopForMaskedLM, RiboLoopTokenizer
from riboloop.export import save_model_only
from riboloop.layers import RiboLoopBlock


def tiny_model(*, inference_k: int = 3) -> RiboLoopForMaskedLM:
    config = RiboLoopConfig(
        hidden_size=32,
        num_attention_heads=4,
        ffn_dim=64,
        max_position_embeddings=64,
        time_embed_dim=16,
        gate_mlp_hidden=16,
        inference_k=inference_k,
    )
    return RiboLoopForMaskedLM(config)


def test_one_shared_block_is_reused_k_times() -> None:
    model = tiny_model(inference_k=3).eval()
    tokenizer = RiboLoopTokenizer()
    inputs = tokenizer("ACGUACGU", return_tensors="pt")
    calls: list[int] = []
    hook = model.riboloop.block.register_forward_hook(lambda *_: calls.append(1))

    with torch.inference_mode():
        default_output = model.riboloop(**inputs)
        assert len(calls) == 3
        calls.clear()
        explicit_output = model.riboloop(**inputs, k=5)

    hook.remove()
    blocks = [module for module in model.modules() if isinstance(module, RiboLoopBlock)]
    assert len(blocks) == 1
    assert len(calls) == 5
    assert default_output.last_hidden_state.shape == explicit_output.last_hidden_state.shape == (1, 10, 32)
    assert not torch.allclose(default_output.last_hidden_state, explicit_output.last_hidden_state)


def test_k_must_be_positive() -> None:
    model = tiny_model()
    inputs = RiboLoopTokenizer()("ACGU", return_tensors="pt")

    with pytest.raises(ValueError, match="positive integer"):
        model(**inputs, k=0)


def test_mlm_head_is_tied_and_returns_loss() -> None:
    model = tiny_model().train()
    inputs = RiboLoopTokenizer()("ACGUACGU", return_tensors="pt")
    labels = torch.full_like(inputs["input_ids"], -100)
    labels[0, 2] = inputs["input_ids"][0, 2]

    output = model(**inputs, labels=labels, k=2, intermediate_step=1)
    tuple_output = model(**inputs, labels=labels, k=2, return_dict=False)

    assert model.get_input_embeddings().weight.data_ptr() == model.get_output_embeddings().weight.data_ptr()
    assert output.logits.shape == (1, 10, model.config.vocab_size)
    assert output.loss is not None and torch.isfinite(output.loss)
    assert len(tuple_output) == 2


def test_self_contained_auto_export_keeps_tied_head(tmp_path: Path) -> None:
    torch.manual_seed(0)
    model = tiny_model().eval()
    tokenizer = RiboLoopTokenizer()
    save_model_only(str(tmp_path), model, tokenizer)
    loaded = AutoModelForMaskedLM.from_pretrained(tmp_path, trust_remote_code=True, local_files_only=True).eval()
    encoder = AutoModel.from_pretrained(tmp_path, trust_remote_code=True, local_files_only=True).eval()
    inputs = tokenizer(["ACGUACGU", "GGA"], padding=True, return_tensors="pt")

    with torch.no_grad():
        torch.testing.assert_close(loaded(**inputs, k=2).logits, model(**inputs, k=2).logits, rtol=0, atol=0)
        torch.testing.assert_close(
            encoder(**inputs).last_hidden_state, model.riboloop(**inputs).last_hidden_state, rtol=0, atol=0
        )
    assert loaded.get_input_embeddings().weight.data_ptr() == loaded.get_output_embeddings().weight.data_ptr()


def test_init_weights_refills_depth_gate_frequencies() -> None:
    # transformers 5 leaves non-persistent buffers empty after loading and refills them through _init_weights.
    model = tiny_model()
    gate = model.riboloop.depth_scale
    expected = gate.freqs.clone()
    gate.freqs.fill_(float("nan"))

    model._init_weights(gate)

    assert torch.equal(gate.freqs, expected)
