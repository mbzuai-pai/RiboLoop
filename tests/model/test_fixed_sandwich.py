"""Behavioral contracts for the fixed-depth, shared-Core RNA encoder."""

from __future__ import annotations

import copy
import math
from pathlib import Path

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoConfig, AutoModel, AutoModelForMaskedLM, AutoTokenizer

from riboloop import FixedSandwichConfig, FixedSandwichForMaskedLM, RiboLoopTokenizer
from riboloop.export import save_model_only
from riboloop.modeling_fixed_sandwich import FixedSandwichAttention, FixedSandwichBlock

LAYOUTS = [(1, 2, 1), (1, 6, 1)]


def tiny_config(**kwargs) -> FixedSandwichConfig:
    return FixedSandwichConfig(hidden_size=32, num_attention_heads=4, ffn_dim=64, max_position_embeddings=32, **kwargs)


def seeded_model(seed: int = 42, **kwargs) -> FixedSandwichForMaskedLM:
    torch.manual_seed(seed)
    return FixedSandwichForMaskedLM(tiny_config(**kwargs))


def sample() -> tuple[torch.Tensor, torch.Tensor]:
    ids = torch.tensor([[0, 4, 24, 5, 2, 1], [0, 24, 6, 2, 1, 1]])
    labels = torch.full_like(ids, -100)
    labels[0, 2], labels[1, 1] = 6, 4
    return ids, labels


def test_default_shape_parameter_count_and_dense_reference() -> None:
    config = FixedSandwichConfig()
    assert (config.hidden_size, config.num_attention_heads, config.ffn_dim) == (768, 12, 2560)
    assert config.hidden_size // config.num_attention_heads == 64
    assert (config.vocab_size, config.max_position_embeddings, config.effective_depth) == (25, 1024, 12)
    with torch.device("meta"):
        model = FixedSandwichForMaskedLM(config)
        dense_blocks = nn.ModuleList(FixedSandwichBlock(config) for _ in range(12))
    count = sum(p.numel() for p in model.parameters())
    block_count = sum(p.numel() for p in model.riboloop.core[0].parameters())
    assert count == 33_691_161
    dense_count = count - 4 * block_count + sum(p.numel() for p in dense_blocks.parameters())
    assert dense_count == 99_847_705
    assert sum(isinstance(module, FixedSandwichBlock) for module in model.modules()) == 4
    assert model.lm_head.weight is model.riboloop.embed_tokens.weight


@pytest.mark.parametrize("prelude,core,coda", LAYOUTS)
def test_no_extra_recurrent_modules_or_stochastic_configuration(prelude: int, core: int, coda: int) -> None:
    model = seeded_model(num_prelude_layers=prelude, num_recurrent_layers=core, num_coda_layers=coda)
    assert set(dict(model.named_children())) == {"riboloop", "lm_transform", "lm_head"}
    assert set(dict(model.riboloop.named_children())) == {"embed_tokens", "prelude", "core", "coda", "final_norm"}
    for block in (*model.riboloop.prelude, *model.riboloop.core, *model.riboloop.coda):
        assert set(dict(block.named_children())) == {"norm_1", "attn", "norm_2", "mlp"}
        assert sum(isinstance(module, nn.LayerNorm) for module in block.modules()) == 2
    assert not model.uses_noise_initial_state
    assert not model.riboloop.uses_noise_initial_state
    for name in ("mean_recurrence", "backprop_depth", "architecture_variant"):
        assert name not in model.config.to_dict()
    for name in ("adapter", "initialize_state", "sample_loop_depth"):
        assert not hasattr(model.riboloop, name)
    assert not any(isinstance(module, nn.Dropout | nn.Identity) for module in model.modules())


def test_initialization_and_unscaled_prelude_input() -> None:
    model = seeded_model()
    weights = []
    for module in model.modules():
        if isinstance(module, nn.Linear | nn.Embedding):
            weights.append(module.weight.detach().flatten())
            if isinstance(module, nn.Linear):
                assert module.bias is not None
                torch.testing.assert_close(module.bias, torch.zeros_like(module.bias), rtol=0, atol=0)
        if isinstance(module, nn.LayerNorm):
            assert module.eps == 1e-5
            torch.testing.assert_close(module.weight, torch.ones_like(module.weight), rtol=0, atol=0)
            torch.testing.assert_close(module.bias, torch.zeros_like(module.bias), rtol=0, atol=0)
    joined = torch.cat(weights)
    assert joined.mean().abs() < 0.0005
    assert joined.std().item() == pytest.approx(0.02, rel=0.02)
    seen = []
    handle = model.riboloop.prelude[0].register_forward_pre_hook(lambda _, args: seen.append(args[0]))
    ids, _ = sample()
    model(ids)
    handle.remove()
    torch.testing.assert_close(seen[0], model.riboloop.embed_tokens(ids), rtol=0, atol=0)


def test_original_residuals() -> None:
    block = seeded_model().riboloop.core[0]
    for layer in (block.attn.proj, block.mlp.proj):
        nn.init.zeros_(layer.weight)
        nn.init.zeros_(layer.bias)
    x = 2 + torch.randn(2, 4, 32)
    torch.testing.assert_close(block(x, torch.arange(4).expand(2, -1), torch.ones(2, 4)), x, rtol=0, atol=0)


def test_split_half_rope_matches_complex_rotation_and_manual_attention() -> None:
    torch.manual_seed(42)
    attention = FixedSandwichAttention(tiny_config()).eval()
    x = torch.randn(2, 4, 32)
    positions = torch.tensor([[0, 1, 7, 20], [0, 3, 8, 12]])
    mask = torch.tensor([[1, 1, 1, 0], [1, 1, 0, 0]], dtype=torch.bool)
    q, k, v = (part.reshape(2, 4, 4, 8) for part in attention.Wqkv(x).chunk(3, -1))
    frequencies = torch.tensor([10000 ** (-2 * j / 8) for j in range(4)])
    phases = positions[:, :, None, None] * frequencies[None, None, None, :]
    rotation = torch.polar(torch.ones_like(phases), phases)

    def rotate(t: torch.Tensor) -> torch.Tensor:
        pairs = torch.complex(t[..., :4], t[..., 4:]) * rotation
        return torch.cat((pairs.real, pairs.imag), -1).transpose(1, 2)

    scores = (rotate(q) @ rotate(k).transpose(-1, -2)) / math.sqrt(8)
    scores = scores.masked_fill(~mask[:, None, None, :], -torch.inf)
    expected = (scores.softmax(-1) @ v.transpose(1, 2)).transpose(1, 2).reshape(2, 4, 32)
    torch.testing.assert_close(attention(x, positions, mask), attention.proj(expected), rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("prelude,core,coda", LAYOUTS)
def test_fixed_execution_order_prelude_initial_state_and_final_norm_once(prelude: int, core: int, coda: int) -> None:
    model = seeded_model(num_prelude_layers=prelude, num_recurrent_layers=core, num_coda_layers=coda).eval()
    events = []
    states = []
    modules = {
        **{f"prelude{i}": block for i, block in enumerate(model.riboloop.prelude)},
        **{f"core{i}": block for i, block in enumerate(model.riboloop.core)},
        **{f"coda{i}": block for i, block in enumerate(model.riboloop.coda)},
        "final_norm": model.riboloop.final_norm,
        "dense": model.lm_transform[0],
        "gelu": model.lm_transform[1],
        "head_norm": model.lm_transform[2],
        "decoder": model.lm_head,
    }
    handles = [
        module.register_forward_hook(lambda *_, name=name: events.append(name)) for name, module in modules.items()
    ]
    handles.append(model.riboloop.prelude[-1].register_forward_hook(lambda _, __, output: states.append(output)))
    handles.append(model.riboloop.core[0].register_forward_pre_hook(lambda _, args: states.append(args[0])))
    ids, _ = sample()
    rng = torch.get_rng_state().clone()
    first = model(ids).logits
    expected_blocks = [f"prelude{i}" for i in range(prelude)] + [f"core{i}" for i in range(core)] * 5
    expected_blocks += [f"coda{i}" for i in range(coda)]
    assert len(expected_blocks) == model.config.effective_depth
    assert events == expected_blocks + [
        "final_norm",
        "dense",
        "gelu",
        "head_norm",
        "decoder",
    ]
    assert states[0] is states[1]
    torch.testing.assert_close(torch.get_rng_state(), rng, rtol=0, atol=0)
    for handle in handles:
        handle.remove()
    torch.testing.assert_close(first, model(ids).logits, rtol=0, atol=0)
    torch.testing.assert_close(first, model.train()(ids).logits, rtol=0, atol=0)


@pytest.mark.parametrize("checkpointing", [False, True])
@pytest.mark.parametrize("prelude,core,coda", LAYOUTS)
def test_every_core_use_backpropagates_and_shared_gradients_sum(
    checkpointing: bool, prelude: int, core: int, coda: int
) -> None:
    model = seeded_model(num_prelude_layers=prelude, num_recurrent_layers=core, num_coda_layers=coda).train()
    reference = copy.deepcopy(model)
    independent_core = nn.ModuleList(copy.deepcopy(reference.riboloop.core) for _ in range(5))
    model.set_loop_checkpointing(checkpointing)
    ids, labels = sample()
    modes = []
    handles = [
        block.register_forward_pre_hook(lambda *_: modes.append(torch.is_grad_enabled()))
        for block in model.riboloop.core
    ]
    output = model(ids, labels=labels)
    assert modes == [True] * (5 * core)
    for handle in handles:
        handle.remove()
    mask = ids.ne(1)
    positions = (mask.long().cumsum(-1) - 1).clamp_min(0)
    state = reference.riboloop.embed_tokens(ids)
    for block in reference.riboloop.prelude:
        state = block(state, positions, mask)
    for step in independent_core:
        for block in step:
            state = block(state, positions, mask)
    for block in reference.riboloop.coda:
        state = block(state, positions, mask)
    state = reference.riboloop.final_norm(state)
    logits = reference.lm_head(reference.lm_transform(state))
    loss = F.cross_entropy(logits.reshape(-1, 25), labels.reshape(-1))
    torch.testing.assert_close(output.logits, logits, rtol=0, atol=0)
    output.loss.backward()
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    for index, block in enumerate(model.riboloop.core):
        for name, parameter in block.named_parameters():
            grads = [dict(step[index].named_parameters())[name].grad for step in independent_core]
            assert all(grad is not None for grad in grads)
            torch.testing.assert_close(parameter.grad, sum(grads), rtol=1e-4, atol=1e-6)
    for name, parameter in model.named_parameters():
        if not name.startswith("riboloop.core."):
            torch.testing.assert_close(parameter.grad, dict(reference.named_parameters())[name].grad, rtol=0, atol=0)


def test_hf_checkpointing_preserves_logits_and_gradients() -> None:
    plain, checkpointed = seeded_model(), seeded_model()
    checkpointed.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    assert checkpointed.riboloop.gradient_checkpointing
    ids, labels = sample()
    outputs = [model(ids, labels=labels) for model in (plain, checkpointed)]
    torch.testing.assert_close(outputs[0].logits, outputs[1].logits, rtol=0, atol=0)
    for output in outputs:
        output.loss.backward()
    for p, q in zip(plain.parameters(), checkpointed.parameters(), strict=True):
        torch.testing.assert_close(p.grad, q.grad, rtol=0, atol=0)


def test_bidirectional_attention_and_padding() -> None:
    model = seeded_model().eval()
    ids, _ = sample()
    mask = ids.ne(1)
    first = model(ids, attention_mask=mask).logits
    changed = ids.clone()
    changed[0, 3] = 9
    assert not torch.allclose(first[0, 2], model(changed, attention_mask=mask).logits[0, 2])
    changed = ids.clone()
    changed[~mask] = 9
    torch.testing.assert_close(first[mask], model(changed, attention_mask=mask).logits[mask], rtol=0, atol=0)
    unpadded = ids[:1, :5]
    left_padded = torch.cat((torch.ones(1, 2, dtype=torch.long), unpadded), -1)
    torch.testing.assert_close(model(unpadded).logits, model(left_padded).logits[:, 2:], rtol=1e-5, atol=1e-6)


def test_final_step_mlm_loss_and_tuple_output() -> None:
    model = seeded_model()
    ids, labels = sample()
    output = model(ids, labels=labels, k=5)
    expected = F.cross_entropy(output.logits[labels.ne(-100)], labels[labels.ne(-100)])
    torch.testing.assert_close(output.loss, expected, rtol=0, atol=0)
    loss, logits = model(ids, labels=labels, return_dict=False)
    torch.testing.assert_close(loss, output.loss, rtol=0, atol=0)
    torch.testing.assert_close(logits, output.logits, rtol=0, atol=0)
    assert len(model(ids, return_dict=False)) == 1


@pytest.mark.parametrize("prelude,core,coda", LAYOUTS)
def test_direct_hf_save_reload(tmp_path: Path, prelude: int, core: int, coda: int) -> None:
    model = seeded_model(num_prelude_layers=prelude, num_recurrent_layers=core, num_coda_layers=coda).eval()
    model.save_pretrained(tmp_path)
    loaded = FixedSandwichForMaskedLM.from_pretrained(tmp_path, local_files_only=True).eval()
    ids, _ = sample()
    torch.testing.assert_close(model(ids).logits, loaded(ids).logits, rtol=0, atol=0)
    assert loaded.lm_head.weight is loaded.riboloop.embed_tokens.weight
    assert loaded.config.model_type == "riboloop_fixed_sandwich"
    assert loaded.config.effective_depth == prelude + 5 * core + coda


def test_self_contained_auto_export_and_rna_fm_tokenizer(tmp_path: Path) -> None:
    model = seeded_model().eval()
    tokenizer = RiboLoopTokenizer()
    save_model_only(str(tmp_path), model, tokenizer)
    config = AutoConfig.from_pretrained(tmp_path, trust_remote_code=True, local_files_only=True)
    loaded = AutoModelForMaskedLM.from_pretrained(tmp_path, trust_remote_code=True, local_files_only=True).eval()
    encoder = AutoModel.from_pretrained(tmp_path, trust_remote_code=True, local_files_only=True).eval()
    loaded_tokenizer = AutoTokenizer.from_pretrained(tmp_path, trust_remote_code=True, local_files_only=True)
    ids, _ = sample()
    assert config.model_type == "riboloop_fixed_sandwich"
    assert config.effective_depth == 12
    torch.testing.assert_close(model(ids).logits, loaded(ids).logits, rtol=0, atol=0)
    torch.testing.assert_close(model.riboloop(ids).last_hidden_state, encoder(ids).last_hidden_state, rtol=0, atol=0)
    assert loaded.lm_head.weight is loaded.riboloop.embed_tokens.weight
    assert loaded_tokenizer.vocab_size == 25
    assert loaded_tokenizer("ACGT")["input_ids"] == loaded_tokenizer("ACGU")["input_ids"]
    assert len(loaded_tokenizer("ACGU")["input_ids"]) == 6


@pytest.mark.parametrize("k", [0, 1, 4, 6, 12])
@pytest.mark.parametrize("prelude,core,coda", LAYOUTS)
def test_other_depths_are_rejected(k: int, prelude: int, core: int, coda: int) -> None:
    model = seeded_model(num_prelude_layers=prelude, num_recurrent_layers=core, num_coda_layers=coda)
    ids, _ = sample()
    with pytest.raises(ValueError, match="T=5"):
        model(ids, k=k)


def test_auxiliary_loss_and_excess_context_are_rejected() -> None:
    model = seeded_model()
    ids, _ = sample()
    with pytest.raises(ValueError, match="final-step MLM"):
        model(ids, intermediate_step=1)
    with pytest.raises(ValueError, match="max_position_embeddings"):
        model(torch.full((1, 33), 4))


@pytest.mark.parametrize(
    "kwargs",
    [
        {"inference_k": 6},
        {"num_recurrent_layers": 3},
        {"num_prelude_layers": 2},
        {"num_prelude_layers": 2, "num_recurrent_layers": 4, "num_coda_layers": 2},
        {"num_recurrent_layers": 6, "inference_k": 7},
        {"tie_word_embeddings": False},
        {"vocab_size": 30},
    ],
)
def test_incompatible_configs_are_rejected(kwargs: dict) -> None:
    with pytest.raises(ValueError, match="Fixed Sandwich"):
        tiny_config(**kwargs)
