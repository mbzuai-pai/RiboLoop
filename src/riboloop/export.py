"""Save a model as a self-contained Hugging Face folder (weights, config, tokenizer and model code)."""

from __future__ import annotations

import contextlib
import os
import shutil

# Source files copied next to the weights so the folder loads with
# `from_pretrained(..., trust_remote_code=True)`. Files absent from this package are skipped.
REMOTE_CODE_FILES = [
    "configuration_riboloop.py",
    "modeling_riboloop.py",
    "modeling_fixed_sandwich.py",
    "tokenization_riboloop.py",
    "layers.py",
    "constants.py",
]


def save_model_only(out_dir: str, model, tokenizer=None) -> str:
    """Export a self-contained HF model dir (safetensors + config + remote code)."""
    os.makedirs(out_dir, exist_ok=True)
    model.save_pretrained(out_dir, safe_serialization=True)
    if tokenizer is not None:
        with contextlib.suppress(Exception):
            tokenizer.register_for_auto_class("AutoTokenizer")  # writes auto_map for trust_remote_code
        tokenizer.save_pretrained(out_dir)
    pkg_dir = os.path.dirname(os.path.abspath(__file__))  # src/riboloop
    for fname in REMOTE_CODE_FILES:
        src = os.path.join(pkg_dir, fname)
        if os.path.exists(src):
            shutil.copy2(src, os.path.join(out_dir, fname))
    return out_dir
