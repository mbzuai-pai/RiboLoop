"""Tests for loading trained heads from a local copy of the heads repository (no network)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

from riboloop import heads

WIDTH = 24

ARCHITECTURES = {
    "mlp": {"type": "mlp", "input": WIDTH, "hidden": 16, "output": 3},
    "pair_resnet": {"type": "pair_resnet", "input": WIDTH, "channels": 8, "blocks": 2, "kernel_size": 3, "output": 1},
    "bigru": {
        "type": "bigru",
        "input": WIDTH,
        "gru_hidden": 8,
        "gru_layers": 1,
        "out_type": "linear",
        "hidden": 16,
        "dropout": 0.2,
        "output": 4,
    },
    "ligand_cross_attention": {
        "type": "ligand_cross_attention",
        "input": WIDTH,
        "d_model": 16,
        "n_heads": 4,
        "ffn": 32,
        "n_tok": 4,
        "fp_bits": 64,
        "lig_hidden": 32,
        "lig_layers": 1,
        "dropout": 0.2,
        "output": 1,
    },
    "attention_pool": {
        "type": "attention_pool",
        "input": WIDTH,
        "hidden": 16,
        "attn_layers": 1,
        "dropout": 0.1,
        "queries": 4,
        "heads": 4,
        "output": 5,
    },
    "two_branch_cosine": {"type": "two_branch_cosine", "input": WIDTH, "fp_bits": 32, "output": 16},
}
ACTIVATIONS = {
    "mlp": ("multiclass", "softmax"),
    "pair_resnet": ("base_pair_map", "sigmoid"),
    "bigru": ("per-nucleotide multilabel", "sigmoid"),
    "ligand_cross_attention": ("per-nucleotide binary", "sigmoid"),
    "attention_pool": ("regression", "unscale"),
    "two_branch_cosine": ("score", "identity"),
}


def write_head(root: Path, folder: str, kind: str, seed: int, torch_seed: int = 0) -> dict[str, torch.Tensor]:
    """A head folder with random weights in the repository layout; returns the stored tensors."""
    torch.manual_seed(torch_seed)
    net = heads.build_network(ARCHITECTURES[kind])
    state = {name: value.detach().clone().contiguous() for name, value in net.state_dict().items()}
    if kind == "bigru":
        state["norm.mu"] = torch.randn(WIDTH)
        state["norm.sd"] = torch.rand(WIDTH) + 0.5
    if kind == "attention_pool":
        state["ymean"] = torch.randn(5)
        state["ysd"] = torch.rand(5) + 0.5
    output_kind, activation = ACTIVATIONS[kind]
    config = {
        "task": folder.rsplit("/seed-", 1)[0].split("/", 2)[-1],
        "title": "Test head",
        "architecture": ARCHITECTURES[kind],
        "input": {"model": "RiboLoop-FM-160M-Beta-Base", "state": "nucleotide states"},
        "output": {"kind": output_kind, "labels": ["a", "b", "c"], "activation": activation},
        "training": {"data": "synthetic", "seed": seed},
        "source": "synthetic",
    }
    path = root / folder
    path.mkdir(parents=True)
    (path / "config.json").write_text(json.dumps(config))
    save_file(state, str(path / "model.safetensors"))
    return state


def inputs_for(kind: str) -> tuple[torch.Tensor, ...]:
    torch.manual_seed(1)
    if kind == "mlp":
        return (torch.randn(3, WIDTH),)
    if kind == "pair_resnet":
        return (torch.randn(2, 9, WIDTH),)
    if kind == "bigru":
        return (torch.randn(11, WIDTH),)
    if kind == "ligand_cross_attention":
        return (torch.randn(11, WIDTH), (torch.rand(64) > 0.5).float())
    if kind == "attention_pool":
        return (torch.randn(2, 7, WIDTH), torch.tensor([7, 5]))
    return (torch.randn(2, WIDTH), (torch.rand(2, 32) > 0.5).float())


@pytest.mark.parametrize("kind", sorted(ARCHITECTURES))
def test_every_architecture_loads_strictly_and_runs(tmp_path: Path, kind: str) -> None:
    stored = write_head(tmp_path, f"160M-Beta/interaction/{kind}", kind, seed=0)

    head = heads.load_head("160M-Beta", "interaction", kind, local_dir=tmp_path)

    assert not head.net.training
    loaded = head.net.state_dict()
    assert set(loaded) == set(stored)
    for name, value in stored.items():
        assert torch.equal(loaded[name], value), name
    raw = head(*inputs_for(kind))
    assert torch.isfinite(raw).all()
    expected = {
        "mlp": (3, 3),
        "pair_resnet": (2, 9, 9),
        "bigru": (11, 4),
        "ligand_cross_attention": (11,),
        "attention_pool": (2, 5),
        "two_branch_cosine": (2,),
    }[kind]
    assert tuple(raw.shape) == expected
    assert head.model_id == "mbzuai-pai-lab/RiboLoop-FM-160M-Beta-Base"


def test_predict_applies_the_configured_activation(tmp_path: Path) -> None:
    write_head(tmp_path, "160M-Beta/function/classes", "mlp", seed=42)
    write_head(tmp_path, "160M-Beta/interaction/interface", "bigru", seed=0)
    write_head(tmp_path, "160M-Beta/interaction/rnacompete", "attention_pool", seed=0)

    classes = heads.load_head("160M-Beta", "function", "classes", local_dir=tmp_path)
    x = inputs_for("mlp")[0]
    torch.testing.assert_close(classes.predict(x), torch.softmax(classes(x), dim=-1))
    torch.testing.assert_close(classes.predict(x).sum(-1), torch.ones(3))
    assert classes.labels == ["a", "b", "c"]
    assert classes.kind == "multiclass"

    interface = heads.load_head("160M-Beta", "interaction", "interface", local_dir=tmp_path)
    states = inputs_for("bigru")[0]
    torch.testing.assert_close(interface.predict(states), torch.sigmoid(interface(states)))

    protein = heads.load_head("160M-Beta", "interaction", "rnacompete", local_dir=tmp_path)
    probes, lengths = inputs_for("attention_pool")
    z = protein(probes, lengths)
    torch.testing.assert_close(protein.predict(probes, lengths), z * protein.net.ysd + protein.net.ymean)


def test_interface_standardises_and_ignores_padding(tmp_path: Path) -> None:
    stored = write_head(tmp_path, "160M-Beta/interaction/interface", "bigru", seed=0)
    head = heads.load_head("160M-Beta", "interaction", "interface", local_dir=tmp_path)
    states = inputs_for("bigru")[0]

    reference = heads.build_network(ARCHITECTURES["bigru"])
    reference.load_state_dict(stored)
    reference.eval()
    standardised = (states - stored["norm.mu"]) / stored["norm.sd"]
    with torch.inference_mode():
        plain, _ = reference.head.gru(standardised[None])
        expected = reference.head.out(plain)[0]
    torch.testing.assert_close(head(states), expected)

    padded = torch.zeros(2, 15, WIDTH)
    padded[0, :11] = states
    padded[1] = torch.randn(15, WIDTH)
    batch = head(padded, torch.tensor([11, 15]))
    torch.testing.assert_close(batch[0, :11], head(states), atol=1e-6, rtol=1e-5)


def test_pair_map_is_symmetric_with_a_zero_diagonal(tmp_path: Path) -> None:
    write_head(tmp_path, "160M-Beta/structure/bprna", "pair_resnet", seed=42)
    head = heads.load_head("160M-Beta", "structure", "bprna", local_dir=tmp_path)

    logits = head(inputs_for("pair_resnet")[0])

    torch.testing.assert_close(logits, logits.transpose(-1, -2))
    assert torch.count_nonzero(torch.diagonal(logits, dim1=-2, dim2=-1)) == 0
    one_rna = inputs_for("pair_resnet")[0][0]
    torch.testing.assert_close(head(one_rna), head(one_rna[None])[0])
    assert tuple(head.predict(one_rna).shape) == (9, 9)


def test_seeds_resolve_to_the_default_folder_or_a_seed_folder(tmp_path: Path) -> None:
    default = write_head(tmp_path, "33M-Beta/function/classes", "mlp", seed=42, torch_seed=0)
    other = write_head(tmp_path, "33M-Beta/function/classes/seed-43", "mlp", seed=43, torch_seed=5)

    assert heads.head_path("33M-Beta", "function", "classes") == "33M-Beta/function/classes"
    assert heads.head_path("33M-Beta", "function", "classes", 43) == "33M-Beta/function/classes/seed-43"
    assert heads.head_path("33M-Beta", "function", "classes", 42, default_seed=42) == "33M-Beta/function/classes"

    by_default = heads.load_head("33M-Beta", "function", "classes", local_dir=tmp_path)
    same = heads.load_head("33M-Beta", "function", "classes", 42, local_dir=tmp_path)
    second = heads.load_head("33M-Beta", "function", "classes", 43, local_dir=tmp_path)

    assert by_default.path == same.path == "33M-Beta/function/classes"
    assert by_default.seed == 42
    assert second.path == "33M-Beta/function/classes/seed-43"
    assert second.seed == 43
    assert torch.equal(by_default.net.state_dict()["dense.weight"], default["dense.weight"])
    assert torch.equal(second.net.state_dict()["dense.weight"], other["dense.weight"])
    with pytest.raises(ValueError, match="no seed 44"):
        heads.load_head("33M-Beta", "function", "classes", 44, local_dir=tmp_path)


def test_the_environment_variable_names_a_local_copy(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    write_head(tmp_path, "10M-Alpha/function/classes", "mlp", seed=42)
    monkeypatch.setenv("RIBOLOOP_HEADS_DIR", str(tmp_path))

    head = heads.load_head("10M-Alpha", "function", "classes")

    assert head.path == "10M-Alpha/function/classes"


def test_wrong_inputs_and_names_are_refused(tmp_path: Path) -> None:
    write_head(tmp_path, "160M-Beta/function/classes", "mlp", seed=42)
    head = heads.load_head("160M-Beta", "function", "classes", local_dir=tmp_path)

    with pytest.raises(ValueError, match="24-wide"):
        head(torch.randn(2, WIDTH + 1))
    with pytest.raises(ValueError, match="Unknown model"):
        heads.load_head("1B-Gamma", "function", "classes", local_dir=tmp_path)
    with pytest.raises(FileNotFoundError):
        heads.load_head("160M-Beta", "function", "absent", local_dir=tmp_path)
    with pytest.raises(ValueError, match="Unknown head architecture"):
        heads.build_network({"type": "transformer", "input": 4})


def test_weights_that_do_not_match_the_network_are_refused(tmp_path: Path) -> None:
    state = write_head(tmp_path, "160M-Beta/function/classes", "mlp", seed=42)
    state["extra.weight"] = torch.zeros(1)
    save_file(state, str(tmp_path / "160M-Beta/function/classes/model.safetensors"))

    with pytest.raises(RuntimeError, match="extra.weight"):
        heads.load_head("160M-Beta", "function", "classes", local_dir=tmp_path)


def test_list_heads_reads_the_manifest(tmp_path: Path) -> None:
    manifest = {
        "heads": [
            {"path": "160M-Beta/function/classes", "model": "160M-Beta", "group": "function", "task": "classes"},
            {
                "path": "160M-Beta/function/classes/seed-43",
                "model": "160M-Beta",
                "group": "function",
                "task": "classes",
            },
            {
                "path": "160M-Beta/interaction/rbp/PUM2_K562",
                "model": "160M-Beta",
                "group": "interaction",
                "task": "rbp_pum2_k562",
            },
            {"path": "10M-Alpha/structure/bprna", "model": "10M-Alpha", "group": "structure", "task": "bprna"},
        ]
    }
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))

    everything = heads.list_heads(local_dir=tmp_path)
    beta = heads.list_heads("160M-Beta", local_dir=tmp_path)
    interaction = heads.list_heads(group="interaction", local_dir=tmp_path)

    assert len(everything) == 4
    assert [entry["task"] for entry in beta] == ["classes", "classes", "rbp/PUM2_K562"]
    assert interaction[0]["task"] == "rbp/PUM2_K562"
    assert interaction[0]["id"] == "rbp_pum2_k562"
