"""Single-nucleotide tokenizer for RiboLoop, aligned to RNA-FM (ESM-1b).

`T`→`U`, uppercased, IUPAC codes kept as distinct tokens, vocab 25, format
`<cls> … <eos>`. Subclasses `PreTrainedTokenizer` so `save_pretrained` /
`from_pretrained` / `AutoTokenizer` work for HF inference.

The alphabet/encoding scheme follows RNA-FM (ml4bio/RNA-FM, MIT-licensed).
"""

from __future__ import annotations

import json
import os

from transformers import PreTrainedTokenizer

from .constants import VOCAB

VOCAB_FILES_NAMES = {"vocab_file": "vocab.json"}


class RiboLoopTokenizer(PreTrainedTokenizer):
    """Character-level RNA tokenizer with the fixed 25-token RNA-FM vocab."""

    vocab_files_names = VOCAB_FILES_NAMES
    model_input_names = ["input_ids", "attention_mask"]

    def __init__(
        self,
        vocab_file: str | None = None,
        cls_token: str = "<cls>",
        pad_token: str = "<pad>",
        eos_token: str = "<eos>",
        unk_token: str = "<unk>",
        mask_token: str = "<mask>",
        **kwargs,
    ):
        # Fixed vocab (vocab_file is accepted for HF round-tripping but ignored;
        # the alphabet is canonical for index parity with RNA-FM).
        self._token_to_id = {tok: i for i, tok in enumerate(VOCAB)}
        self._id_to_token = {i: tok for tok, i in self._token_to_id.items()}
        super().__init__(
            cls_token=cls_token,
            pad_token=pad_token,
            eos_token=eos_token,
            unk_token=unk_token,
            mask_token=mask_token,
            **kwargs,
        )

    @property
    def vocab_size(self) -> int:
        return len(self._token_to_id)

    def get_vocab(self) -> dict[str, int]:
        return {**self._token_to_id, **self.added_tokens_encoder}

    def _tokenize(self, text: str, **kwargs) -> list[str]:
        text = text.strip().upper().replace("T", "U")
        return [c if c in self._token_to_id else self.unk_token for c in text]

    def _convert_token_to_id(self, token: str) -> int:
        return self._token_to_id.get(token, self._token_to_id[self.unk_token])

    def _convert_id_to_token(self, index: int) -> str:
        return self._id_to_token.get(index, self.unk_token)

    def convert_tokens_to_string(self, tokens: list[str]) -> str:
        return "".join(t for t in tokens if not (t.startswith("<") and t.endswith(">")))

    def build_inputs_with_special_tokens(
        self, token_ids_0: list[int], token_ids_1: list[int] | None = None
    ) -> list[int]:
        cls = [self.cls_token_id]
        eos = [self.eos_token_id]
        if token_ids_1 is None:
            return cls + token_ids_0 + eos
        return cls + token_ids_0 + eos + token_ids_1 + eos

    def get_special_tokens_mask(
        self,
        token_ids_0: list[int],
        token_ids_1: list[int] | None = None,
        already_has_special_tokens: bool = False,
    ) -> list[int]:
        if already_has_special_tokens:
            return super().get_special_tokens_mask(token_ids_0, token_ids_1, already_has_special_tokens=True)
        if token_ids_1 is None:
            return [1] + [0] * len(token_ids_0) + [1]
        return [1] + [0] * len(token_ids_0) + [1] + [0] * len(token_ids_1) + [1]

    def save_vocabulary(self, save_directory: str, filename_prefix: str | None = None) -> tuple[str]:
        os.makedirs(save_directory, exist_ok=True)
        prefix = (filename_prefix + "-") if filename_prefix else ""
        vocab_file = os.path.join(save_directory, prefix + "vocab.json")
        with open(vocab_file, "w", encoding="utf-8") as f:
            json.dump(self._token_to_id, f, ensure_ascii=False, indent=2)
        return (vocab_file,)
