#!/usr/bin/env python3
"""Extract RiboLoop nucleotide and mean-pooled sequence embeddings."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from transformers import AutoModelForMaskedLM, AutoTokenizer

from riboloop import extract_embeddings


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__.splitlines()[0]
        + " The output .pt file holds `sequences`, `k`, `token_embeddings` (one [length, hidden] tensor per"
        " sequence, nucleotides only) and `sequence_embeddings` ([sequences, hidden]).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--checkpoint", required=True, help="local export directory or Hugging Face model ID")
    parser.add_argument("--revision", help="Hugging Face tag or commit (default: the latest version)")
    parser.add_argument("--sequence", action="append", default=[], help="RNA sequence; repeat for multiple inputs")
    parser.add_argument("--input", type=Path, help="FASTA file, or a text file with one RNA sequence per line")
    parser.add_argument("--output", type=Path, required=True, help="output .pt file")
    parser.add_argument("--k", type=int, default=None, help="depth override; default is the checkpoint's depth")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-length", type=int, default=None, help="tokens incl. <cls>/<eos>; default: the model's")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def load_sequences(args: argparse.Namespace) -> list[str]:
    sequences = list(args.sequence)
    if args.input is not None:
        lines = [line.strip() for line in args.input.read_text().splitlines() if line.strip()]
        if lines and lines[0].startswith(">"):  # FASTA: join each record's lines
            for line in lines:
                if line.startswith(">"):
                    sequences.append("")
                else:
                    sequences[-1] += line
        else:
            sequences.extend(lines)
    if not sequences:
        raise ValueError("provide at least one --sequence or an --input file")
    return sequences


def main() -> None:
    args = parse_args()
    sequences = load_sequences(args)
    tokenizer = AutoTokenizer.from_pretrained(args.checkpoint, revision=args.revision, trust_remote_code=True)
    model = AutoModelForMaskedLM.from_pretrained(args.checkpoint, revision=args.revision, trust_remote_code=True).to(
        args.device
    )
    if args.k is None:
        args.k = getattr(model.config, "num_recurrent_steps", getattr(model.config, "inference_k", None))
    limit = min(args.max_length or model.config.max_position_embeddings, model.config.max_position_embeddings) - 2
    truncated = sum(len(sequence) > limit for sequence in sequences)
    if truncated:
        print(f"note: {truncated} sequence(s) longer than {limit} nucleotides are truncated to their first {limit}")

    token_embeddings: list[torch.Tensor] = []
    sequence_embeddings: list[torch.Tensor] = []
    for start in range(0, len(sequences), args.batch_size):
        batch = sequences[start : start + args.batch_size]
        output = extract_embeddings(
            model,
            tokenizer,
            batch,
            k=args.k,
            device=args.device,
            max_length=args.max_length,
        )
        token_embeddings.extend(
            output.token_embeddings[row, output.nucleotide_mask[row]].cpu() for row in range(len(batch))
        )
        sequence_embeddings.append(output.sequence_embeddings.cpu())

    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "sequences": sequences,
            "k": args.k,
            "token_embeddings": token_embeddings,
            "sequence_embeddings": torch.cat(sequence_embeddings, dim=0),
        },
        args.output,
    )
    print(f"saved {len(sequences)} sequences to {args.output}")


if __name__ == "__main__":
    main()
