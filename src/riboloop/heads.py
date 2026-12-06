"""Trained heads that read RiboLoop embeddings: fetch one by model, group, task and seed, ready to run.

The heads live in one Hugging Face repository (``mbzuai-pai-lab/RiboLoop-Heads``). Every head is a folder with
``model.safetensors`` and a ``config.json`` that names its architecture, its input, its output labels, its
training data and the scores recorded when it was trained::

    <model>/<group>/<task>/                the default seed
    <model>/<group>/<task>/seed-<n>/       every other seed

Example::

    from riboloop import extract_embeddings
    from riboloop.heads import load_head

    head = load_head("160M-Beta", "function", "ncrna_class")
    embeddings = extract_embeddings(model, tokenizer, ["GGGAAACUCC..."])
    probabilities = head.predict(embeddings.sequence_embeddings)  # [1, 13]
    head.labels[int(probabilities[0].argmax())]

A head works only with the model it was trained on (``head.model_id``), read as the last hidden state of each
nucleotide, without the two end tokens.
"""

from __future__ import annotations

import json
import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch import nn

HEADS_REPO = "mbzuai-pai-lab/RiboLoop-Heads"
MODELS = {
    "10M-Alpha": "mbzuai-pai-lab/RiboLoop-FM-10M-Alpha-Base",
    "100M-Alpha": "mbzuai-pai-lab/RiboLoop-FM-100M-Alpha-Base",
    "33M-Beta": "mbzuai-pai-lab/RiboLoop-FM-33M-Beta-Base",
    "160M-Beta": "mbzuai-pai-lab/RiboLoop-FM-160M-Beta-Base",
}
"""Folder name of each model in the heads repository and the model's Hugging Face ID."""


# --------------------------------------------------------------------------------------------------------------
# Networks. Parameter names match the stored tensors, so every head loads with ``strict=True``.
# --------------------------------------------------------------------------------------------------------------


class MLPHead(nn.Module):
    """``Linear -> ReLU -> Linear`` on a vector: the mean of a sequence's nucleotide states, or one nucleotide state.

    Input ``[..., input]``, output ``[..., output]`` (logits or regression values).
    """

    def __init__(self, inputs: int, hidden: int, outputs: int):
        super().__init__()
        self.dense = nn.Linear(inputs, hidden)
        self.linear = nn.Linear(hidden, outputs)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(torch.relu(self.dense(x)))


class _Bottleneck(nn.Module):
    """1x1, kxk and 1x1 convolutions, each followed by instance normalisation and ReLU, added to the input."""

    def __init__(self, channels: int, kernel_size: int):
        super().__init__()
        layers: list[nn.Module] = []
        for size in (1, kernel_size, 1):
            layers += [
                nn.Conv2d(channels, channels, size, padding="same", bias=False),
                nn.InstanceNorm2d(channels),
                nn.ReLU(),
            ]
        self.conv_net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Convolution output first: the sum then keeps its memory layout, as in the code the heads were trained
        # with, and the next convolutions give bit-identical results.
        return self.conv_net(x) + x


class _Blocks(nn.Module):
    def __init__(self, channels: int, blocks: int, kernel_size: int):
        super().__init__()
        self.blocks = nn.ModuleList(_Bottleneck(channels, kernel_size) for _ in range(blocks))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for block in self.blocks:
            x = block(x)
        return x


class PairMapHead(nn.Module):
    """Base-pair logits from nucleotide states: ``[batch, length, input]`` -> ``[batch, length, length]``.

    One RNA may also be given as ``[length, input]``; the result is then ``[length, length]``.

    Each state is projected to ``channels / 2`` features; the features of positions i and j are concatenated
    into a pair map, passed through residual convolution blocks and reduced to one logit per pair. The output
    keeps the strict upper triangle and mirrors it, so it is symmetric with a zero diagonal.
    """

    def __init__(self, inputs: int, channels: int = 64, blocks: int = 2, kernel_size: int = 3):
        super().__init__()
        self.linear_in = nn.Linear(inputs, channels // 2)
        self.resnet = _Blocks(channels, blocks, kernel_size)
        self.conv_out = nn.Conv2d(channels, 1, kernel_size, padding="same")

    def forward(self, states: torch.Tensor) -> torch.Tensor:
        single = states.dim() == 2
        features = self.linear_in(states[None] if single else states)
        length = features.shape[1]
        rows = features.unsqueeze(2).expand(-1, -1, length, -1)
        cols = features.unsqueeze(1).expand(-1, length, -1, -1)
        pairs = torch.cat((rows, cols), dim=-1).permute(0, 3, 1, 2)
        logits = self.conv_out(self.resnet(pairs)).squeeze(1)
        upper = torch.triu(logits, diagonal=1)
        result = upper + upper.transpose(-1, -2)
        return result[0] if single else result


class _BiGRU(nn.Module):
    def __init__(
        self, inputs: int, gru_hidden: int, dropout: float, out_type: str, hidden: int, layers: int, outputs: int
    ):
        super().__init__()
        self.gru = nn.GRU(
            inputs,
            gru_hidden,
            num_layers=layers,
            dropout=dropout if layers > 1 else 0.0,
            batch_first=True,
            bidirectional=True,
        )
        self.drop = nn.Dropout(dropout)
        if out_type == "linear":
            self.out = nn.Sequential(nn.Dropout(dropout), nn.Linear(2 * gru_hidden, outputs))
        else:
            self.out = nn.Sequential(
                nn.Linear(2 * gru_hidden, hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, outputs)
            )

    def forward(self, x: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        packed = nn.utils.rnn.pack_padded_sequence(x, lengths.cpu(), batch_first=True, enforce_sorted=False)
        output, _ = self.gru(packed)
        output, _ = nn.utils.rnn.pad_packed_sequence(output, batch_first=True, total_length=x.shape[1])
        return self.out(self.drop(output))


class _Standardise(nn.Module):
    mu: torch.Tensor
    sd: torch.Tensor

    def __init__(self, inputs: int):
        super().__init__()
        self.register_buffer("mu", torch.zeros(inputs))
        self.register_buffer("sd", torch.ones(inputs))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self.mu) / self.sd


class InterfaceHead(nn.Module):
    """Contact logits of every nucleotide: ``[length, input]`` or ``[batch, length, input]`` -> ``[..., length, 4]``.

    The states are standardised with the mean and s.d. of the training nucleotides (stored with the weights) and
    read by a bidirectional GRU, so a whole RNA goes in at once. Pass ``lengths`` for a zero-padded batch.
    """

    def __init__(
        self,
        inputs: int,
        gru_hidden: int,
        gru_layers: int = 1,
        out_type: str = "linear",
        hidden: int = 1024,
        dropout: float = 0.0,
        outputs: int = 4,
    ):
        super().__init__()
        self.norm = _Standardise(inputs)
        self.head = _BiGRU(inputs, gru_hidden, dropout, out_type, hidden, gru_layers, outputs)

    def forward(self, states: torch.Tensor, lengths: torch.Tensor | None = None) -> torch.Tensor:
        single = states.dim() == 2
        x = self.norm(states[None] if single else states)
        if lengths is None:
            lengths = torch.full((x.shape[0],), x.shape[1], dtype=torch.long)
        logits = self.head(x, lengths)
        return logits[0] if single else logits


class LigandSiteHead(nn.Module):
    """Binding-site logits of every nucleotide for one small molecule.

    ``states`` ``[batch, length, input]`` and ``fingerprint`` ``[batch, bits]`` (Morgan bits, radius 2) ->
    ``[batch, length]``. Each nucleotide attends to four tokens made from the fingerprint; nucleotides do not
    see each other.
    """

    def __init__(
        self,
        inputs: int,
        d_model: int = 128,
        n_heads: int = 4,
        ffn: int = 256,
        n_tok: int = 4,
        fp_bits: int = 2048,
        lig_hidden: int = 512,
        lig_layers: int = 1,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.n_tok, self.d_model = n_tok, d_model
        self.ln_in = nn.LayerNorm(inputs)
        self.proj = nn.Linear(inputs, d_model)
        self.drop = nn.Dropout(dropout)
        layers: list[nn.Module] = []
        width = fp_bits
        for _ in range(lig_layers):
            layers += [nn.Linear(width, lig_hidden), nn.GELU(), nn.Dropout(dropout)]
            width = lig_hidden
        layers.append(nn.Linear(width, n_tok * d_model))
        self.lig_mlp = nn.Sequential(*layers)
        self.lig_ln = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, n_heads, dropout=0.0, batch_first=True)
        self.ln1 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(nn.Linear(d_model, ffn), nn.GELU(), nn.Dropout(dropout), nn.Linear(ffn, d_model))
        self.ln2 = nn.LayerNorm(d_model)
        self.out = nn.Linear(d_model, 1)

    def forward(self, states: torch.Tensor, fingerprint: torch.Tensor) -> torch.Tensor:
        single = states.dim() == 2
        x = states[None] if single else states
        fp = fingerprint[None] if fingerprint.dim() == 1 else fingerprint
        h = self.drop(self.proj(self.ln_in(x)))
        tokens = self.lig_ln(self.lig_mlp(fp).view(-1, self.n_tok, self.d_model))
        attended, _ = self.attn(h, tokens, tokens, need_weights=False)
        h = self.ln1(h + self.drop(attended))
        h = self.ln2(h + self.drop(self.ffn(h)))
        logits = self.out(h).squeeze(-1)
        return logits[0] if single else logits


class ProteinBindingHead(nn.Module):
    """Binding scores of 420 RNAcompete experiments for short probes.

    ``states`` ``[batch, length, input]`` (zero padded) and ``lengths`` ``[batch]`` -> ``[batch, 420]`` z-scores.
    ``unscale`` turns z-scores into the units of the transformed score with the training mean and s.d. of each
    experiment, which are stored with the weights.
    """

    ymean: torch.Tensor
    ysd: torch.Tensor

    def __init__(
        self, inputs: int, outputs: int, hidden: int, attn_layers: int, dropout: float, queries: int = 4, heads: int = 4
    ):
        super().__init__()
        self.norm = nn.LayerNorm(inputs)
        self.mlp = nn.Sequential(nn.Linear(inputs, hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, hidden))
        self.layers = nn.ModuleList(
            [
                nn.TransformerEncoderLayer(
                    hidden, heads, 2 * hidden, dropout, activation="gelu", batch_first=True, norm_first=True
                )
                for _ in range(attn_layers)
            ]
        )
        self.q = nn.Parameter(torch.randn(1, queries, hidden) * 0.02)
        self.pool = nn.MultiheadAttention(hidden, heads, dropout=dropout, batch_first=True)
        self.out = nn.Sequential(
            nn.LayerNorm(queries * hidden), nn.Dropout(dropout), nn.Linear(queries * hidden, outputs)
        )
        self.register_buffer("ymean", torch.zeros(outputs))
        self.register_buffer("ysd", torch.ones(outputs))

    def forward(self, states: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        length = states.shape[1]
        padding = torch.arange(length, device=states.device)[None, :] >= lengths.to(states.device)[:, None]
        z = self.mlp(self.norm(states.float()))
        for layer in self.layers:
            z = layer(z, src_key_padding_mask=padding)
        pooled, _ = self.pool(self.q.expand(len(z), -1, -1), z, z, key_padding_mask=padding)
        return self.out(pooled.flatten(1))

    def unscale(self, z: torch.Tensor) -> torch.Tensor:
        return z * self.ysd + self.ymean


def _branch(inputs: int, outputs: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(inputs, 512),
        nn.BatchNorm1d(512),
        nn.LeakyReLU(),
        nn.Dropout(0.0),
        nn.Linear(512, outputs),
        nn.BatchNorm1d(outputs),
        nn.LeakyReLU(),
    )


class BindingScoreHead(nn.Module):
    """How well a small molecule matches an RNA: the cosine similarity of two embeddings.

    ``rna`` ``[batch, input]`` (the mean of the nucleotide states) and ``fingerprint`` ``[batch, bits]`` (Open
    Babel FP2 bits) -> ``[batch]``. Rank a binder among decoys by this score; higher is a better match.
    ``rna_fm_model`` is a 1 x 1 placeholder kept from training and has no function.
    """

    def __init__(self, inputs: int, fp_bits: int = 1024, outputs: int = 256):
        super().__init__()
        self.rna_fm_model = nn.Linear(1, 1)
        self.smol_featurizer = _branch(fp_bits, outputs)
        self.rna_featurizer = _branch(inputs, outputs)

    def forward(self, rna: torch.Tensor, fingerprint: torch.Tensor) -> torch.Tensor:
        single = rna.dim() == 1
        r = self.rna_featurizer(rna[None] if single else rna)
        s = self.smol_featurizer(fingerprint[None] if fingerprint.dim() == 1 else fingerprint)
        score = nn.functional.cosine_similarity(r, s)
        return score[0] if single else score


def build_network(architecture: Mapping[str, Any]) -> nn.Module:
    """The network a head's ``config.json`` describes under ``architecture``, with untrained weights."""
    kind = architecture["type"]
    inputs = int(architecture["input"])
    if kind == "mlp":
        return MLPHead(inputs, int(architecture["hidden"]), int(architecture["output"]))
    if kind == "pair_resnet":
        return PairMapHead(
            inputs, int(architecture["channels"]), int(architecture["blocks"]), int(architecture["kernel_size"])
        )
    if kind == "bigru":
        return InterfaceHead(
            inputs,
            int(architecture["gru_hidden"]),
            int(architecture.get("gru_layers", 1)),
            architecture.get("out_type", "linear"),
            int(architecture.get("hidden", 1024)),
            float(architecture.get("dropout", 0.0)),
            int(architecture.get("output", 4)),
        )
    if kind == "ligand_cross_attention":
        return LigandSiteHead(
            inputs,
            int(architecture["d_model"]),
            int(architecture["n_heads"]),
            int(architecture["ffn"]),
            int(architecture["n_tok"]),
            int(architecture["fp_bits"]),
            int(architecture["lig_hidden"]),
            int(architecture["lig_layers"]),
            float(architecture.get("dropout", 0.0)),
        )
    if kind == "attention_pool":
        return ProteinBindingHead(
            inputs,
            int(architecture["output"]),
            int(architecture["hidden"]),
            int(architecture["attn_layers"]),
            float(architecture.get("dropout", 0.0)),
            int(architecture.get("queries", 4)),
            int(architecture.get("heads", 4)),
        )
    if kind == "two_branch_cosine":
        return BindingScoreHead(inputs, int(architecture["fp_bits"]), int(architecture["output"]))
    raise ValueError(f"Unknown head architecture {kind!r}")


# --------------------------------------------------------------------------------------------------------------
# A loaded head
# --------------------------------------------------------------------------------------------------------------


@dataclass
class Head:
    """One trained head: its folder in the heads repository, its ``config.json`` and its network in eval mode."""

    path: str
    config: dict[str, Any]
    net: nn.Module

    @property
    def model_id(self) -> str:
        """Hugging Face ID of the RiboLoop model whose embeddings this head reads."""
        name = self.config["input"]["model"]
        return name if "/" in name else f"{HEADS_REPO.split('/')[0]}/{name}"

    @property
    def labels(self) -> list[str]:
        return list(self.config["output"].get("labels") or [])

    @property
    def kind(self) -> str:
        """What the head predicts, e.g. ``multiclass``, ``multilabel``, ``regression`` or ``base_pair_map``."""
        return str(self.config["output"]["kind"])

    @property
    def seed(self) -> int:
        return int(self.config["training"]["seed"])

    @property
    def device(self) -> torch.device:
        return next(self.net.parameters()).device

    def to(self, device: str | torch.device) -> Head:
        self.net.to(device)
        return self

    def _check(self, states: torch.Tensor) -> None:
        width = int(self.config["architecture"]["input"])
        if states.shape[-1] != width:
            raise ValueError(
                f"{self.path} reads {width}-wide embeddings of {self.model_id}; got width {states.shape[-1]}"
            )

    @torch.inference_mode()
    def __call__(self, states: torch.Tensor, *extra: torch.Tensor) -> torch.Tensor:
        """Raw outputs (logits, regression values or scores) for embeddings of the head's model.

        ``states`` is what ``config["input"]["state"]`` names: the mean of the nucleotide states ``[n, width]``
        for sequence-level heads, the nucleotide states for the others. Heads that also read a small molecule or
        probe lengths take them as a second argument (see each network's docstring).
        """
        self._check(states)
        device = self.device
        more = [
            item.to(device) if item.dtype in (torch.long, torch.int32) else item.to(device, torch.float32)
            for item in (torch.as_tensor(value) for value in extra)
        ]
        return self.net(states.to(device, torch.float32), *more)

    def predict(self, states: torch.Tensor, *extra: torch.Tensor) -> torch.Tensor:
        """Outputs in the form ``config["output"]["activation"]`` names.

        ``softmax``: class probabilities. ``sigmoid``: one probability per label. ``identity``: the raw value.
        ``unscale``: scores in the units of the training data.
        """
        raw = self(states, *extra)
        activation = self.config["output"].get("activation", "identity")
        if activation == "softmax":
            return torch.softmax(raw, dim=-1)
        if activation == "sigmoid":
            return torch.sigmoid(raw)
        if activation == "unscale":
            return self.net.unscale(raw)  # type: ignore[operator]
        if activation == "identity":
            return raw
        raise ValueError(f"Unknown activation {activation!r} in {self.path}/config.json")


# --------------------------------------------------------------------------------------------------------------
# Files
# --------------------------------------------------------------------------------------------------------------


def _file(relative: str, revision: str | None, local_dir: str | os.PathLike[str] | None) -> Path:
    """One file of the heads repository: from a local copy with the same layout, or downloaded and cached."""
    local = local_dir or os.environ.get("RIBOLOOP_HEADS_DIR")
    if local:
        path = Path(local) / relative
        if not path.is_file():
            raise FileNotFoundError(path)
        return path
    from huggingface_hub import hf_hub_download

    repo = os.environ.get("RIBOLOOP_HEADS_REPO", HEADS_REPO)
    return Path(hf_hub_download(repo, relative, revision=revision))


def _json(relative: str, revision: str | None, local_dir: str | os.PathLike[str] | None) -> dict[str, Any]:
    return json.loads(_file(relative, revision, local_dir).read_text())


def head_path(model: str, group: str, task: str, seed: int | None = None, *, default_seed: int | None = None) -> str:
    """Folder of one head: ``<model>/<group>/<task>`` for the default seed, ``.../seed-<n>`` for the others."""
    if model not in MODELS:
        raise ValueError(f"Unknown model {model!r}; choose one of {', '.join(MODELS)}")
    base = f"{model}/{group}/{task.strip('/')}"
    if seed is None or seed == default_seed:
        return base
    return f"{base}/seed-{int(seed)}"


def load_head(
    model: str,
    group: str,
    task: str,
    seed: int | None = None,
    *,
    revision: str | None = None,
    local_dir: str | os.PathLike[str] | None = None,
    device: str | torch.device | None = None,
) -> Head:
    """Fetch one trained head and return it ready to run on the model's embeddings.

    Args:
        model: ``"10M-Alpha"``, ``"100M-Alpha"``, ``"33M-Beta"`` or ``"160M-Beta"``.
        group: ``"structure"``, ``"function"`` or ``"interaction"``.
        task: the head's folder inside the group, e.g. ``"coding_potential"`` or ``"rbp/PUM2_K562"``.
        seed: the training seed; without it, the default seed.
        revision: a commit or tag of the heads repository, to pin a version.
        local_dir: a local copy of the repository (same layout) to read instead of downloading. The environment
            variable ``RIBOLOOP_HEADS_DIR`` does the same.
        device: where to put the head; the CPU by default.

    The weights must match the network exactly (``strict=True``).
    """
    from safetensors.torch import load_file

    base = head_path(model, group, task)
    path = base
    config = _json(f"{base}/config.json", revision, local_dir)
    if seed is not None and int(seed) != int(config["training"]["seed"]):
        path = head_path(model, group, task, seed)
        try:
            config = _json(f"{path}/config.json", revision, local_dir)
        except Exception as error:  # a missing file, locally or on the Hub
            raise ValueError(f"{base} has no seed {seed}; its seeds are listed in manifest.json") from error
    net = build_network(config["architecture"])
    state = load_file(str(_file(f"{path}/model.safetensors", revision, local_dir)))
    net.load_state_dict(state, strict=True)
    net.eval()
    if device is not None:
        net.to(device)
    return Head(path, config, net)


def list_heads(
    model: str | None = None,
    group: str | None = None,
    *,
    revision: str | None = None,
    local_dir: str | os.PathLike[str] | None = None,
) -> list[dict[str, Any]]:
    """Every ready head in ``manifest.json``, optionally of one model or group.

    Each entry has ``path``, ``model``, ``group``, ``task``, ``seed``, ``title``, ``architecture``, ``output``
    and its ``files`` with sizes and checksums. ``task`` is what ``load_head`` takes.
    """
    heads = _json("manifest.json", revision, local_dir)["heads"]
    rows = []
    for entry in heads:
        if (model is None or entry["model"] == model) and (group is None or entry["group"] == group):
            prefix = f"{entry['model']}/{entry['group']}/"
            folder = entry["path"][len(prefix) :]
            task = folder.rsplit("/seed-", 1)[0] if "/seed-" in folder else folder
            rows.append({**entry, "task": task, "id": entry.get("id", entry.get("task"))})
    return rows
