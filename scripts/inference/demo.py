#!/usr/bin/env python3
"""Minimal Hugging Face inference example for a RiboLoop checkpoint."""

from __future__ import annotations

import argparse

import torch
from transformers import AutoModelForMaskedLM, AutoTokenizer

from riboloop import extract_embeddings
from riboloop.embeddings import recurrence_kwargs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--checkpoint", required=True, help="local export directory or Hugging Face model ID")
    parser.add_argument("--revision", help="Hugging Face tag or commit (default: the latest version)")
    parser.add_argument("--sequence", default="AUACGUAGGUGACAAGCGUUAGCUUACG")
    parser.add_argument("--k", type=int, default=None, help="depth override; default is the checkpoint's depth")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.checkpoint, revision=args.revision, trust_remote_code=True)
    model = AutoModelForMaskedLM.from_pretrained(args.checkpoint, revision=args.revision, trust_remote_code=True).to(
        args.device
    )
    encoded = tokenizer(args.sequence, return_tensors="pt").to(args.device)

    with torch.inference_mode():
        logits = model(**encoded, **recurrence_kwargs(model, args.k)).logits
    embeddings = extract_embeddings(model, tokenizer, args.sequence, k=args.k, device=args.device)

    depth = (
        args.k
        if args.k is not None
        else getattr(model.config, "num_recurrent_steps", getattr(model.config, "inference_k", None))
    )
    print(f"K/T={depth}")
    print(f"MLM logits: {tuple(logits.shape)}")
    print(f"token embeddings: {tuple(embeddings.token_embeddings.shape)}")
    print(f"sequence embedding: {tuple(embeddings.sequence_embeddings.shape)}")


if __name__ == "__main__":
    main()
