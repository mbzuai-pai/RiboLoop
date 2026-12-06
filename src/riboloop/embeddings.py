"""Utilities for extracting token- and sequence-level RiboLoop embeddings."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import torch

from .constants import BASE_IDS


@dataclass
class RiboLoopEmbeddingOutput:
    """Embeddings and the mask that identifies real nucleotide tokens."""

    token_embeddings: torch.Tensor
    sequence_embeddings: torch.Tensor
    nucleotide_mask: torch.Tensor


def recurrence_kwargs(model, k: int | None) -> dict:
    """Respect both elastic checkpoints and the released fixed-depth Beta interface."""
    fixed = getattr(model.config, "num_recurrent_steps", None)
    if fixed is None:
        return {"k": k}
    if k is not None and k != fixed:
        raise ValueError(f"This checkpoint uses fixed T={fixed}; requested k={k}")
    return {}


def build_nucleotide_mask(input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None) -> torch.Tensor:
    """Return a boolean mask for IUPAC nucleotide tokens, excluding specials and padding."""
    base_ids = torch.tensor(BASE_IDS, dtype=input_ids.dtype, device=input_ids.device)
    mask = torch.isin(input_ids, base_ids)
    if attention_mask is not None:
        mask &= attention_mask.bool()
    return mask


def mean_pool_embeddings(token_embeddings: torch.Tensor, nucleotide_mask: torch.Tensor) -> torch.Tensor:
    """Mean-pool token embeddings over real nucleotide positions."""
    if token_embeddings.shape[:2] != nucleotide_mask.shape:
        raise ValueError(
            "token_embeddings and nucleotide_mask must agree on batch and sequence dimensions, "
            f"got {tuple(token_embeddings.shape)} and {tuple(nucleotide_mask.shape)}"
        )
    weights = nucleotide_mask.unsqueeze(-1).to(token_embeddings.dtype)
    denominator = weights.sum(dim=1).clamp_min(1)
    return (token_embeddings * weights).sum(dim=1) / denominator


@torch.inference_mode()
def extract_embeddings(
    model,
    tokenizer,
    sequences: str | Sequence[str],
    *,
    k: int | None = None,
    device: str | torch.device | None = None,
    max_length: int | None = None,
) -> RiboLoopEmbeddingOutput:
    """Encode RNA sequences with a RiboLoop base model or masked-LM model.

    Inputs are truncated to ``max_length`` tokens (including ``<cls>`` and ``<eos>``), at most and by
    default the checkpoint's ``max_position_embeddings``. Returned tensors remain on ``device``.
    """
    sequence_list = [sequences] if isinstance(sequences, str) else list(sequences)
    if not sequence_list:
        raise ValueError("sequences must contain at least one RNA sequence")

    if device is None:
        try:
            device = next(model.parameters()).device
        except StopIteration:
            device = torch.device("cpu")
    device = torch.device(device)
    model.to(device)

    limit = min(max_length or int(model.config.max_position_embeddings), int(model.config.max_position_embeddings))
    encoded = tokenizer(
        sequence_list,
        padding=True,
        truncation=True,
        max_length=limit,
        return_tensors="pt",
    )
    encoded = {name: value.to(device) for name, value in encoded.items()}

    was_training = model.training
    model.eval()
    try:
        encoder = getattr(model, "riboloop", model)
        output = encoder(
            input_ids=encoded["input_ids"],
            attention_mask=encoded.get("attention_mask"),
            **recurrence_kwargs(model, k),
        )
    finally:
        model.train(was_training)

    token_embeddings = output.last_hidden_state
    nucleotide_mask = build_nucleotide_mask(encoded["input_ids"], encoded.get("attention_mask"))
    sequence_embeddings = mean_pool_embeddings(token_embeddings, nucleotide_mask)
    return RiboLoopEmbeddingOutput(token_embeddings, sequence_embeddings, nucleotide_mask)
