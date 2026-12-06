"""RiboLoop vocabulary — exact RNA-FM (ESM-1b) alphabet for index parity.

Order matches the RNA-FM alphabet:
4 prepend specials, 16 IUPAC RNA tokens, 4 `<null>` pads (to a multiple of 8),
1 appended `<mask>` → vocab size 25.
"""

from __future__ import annotations

PREPEND_TOKENS: list[str] = ["<cls>", "<pad>", "<eos>", "<unk>"]
# 16 IUPAC RNA bases in RNA-FM order.
BASE_TOKENS: list[str] = ["A", "C", "G", "U", "R", "Y", "K", "M", "S", "W", "B", "D", "H", "V", "N", "-"]
NULL_TOKENS: list[str] = ["<null_1>", "<null_2>", "<null_3>", "<null_4>"]
APPEND_TOKENS: list[str] = ["<mask>"]

VOCAB: list[str] = PREPEND_TOKENS + BASE_TOKENS + NULL_TOKENS + APPEND_TOKENS
assert len(VOCAB) == 25, len(VOCAB)

TOKEN_TO_ID: dict[str, int] = {tok: i for i, tok in enumerate(VOCAB)}

CLS_IDX = TOKEN_TO_ID["<cls>"]  # 0
PAD_IDX = TOKEN_TO_ID["<pad>"]  # 1
EOS_IDX = TOKEN_TO_ID["<eos>"]  # 2
UNK_IDX = TOKEN_TO_ID["<unk>"]  # 3
MASK_IDX = TOKEN_TO_ID["<mask>"]  # 24

# Real nucleotide token ids used as MLM "random token" replacement targets
# (the 16 IUPAC bases; specials/nulls are never sampled).
BASE_IDS: list[int] = [TOKEN_TO_ID[b] for b in BASE_TOKENS]
# The 4 canonical bases used for restricting loss/perplexity comparisons to A/C/G/U.
ACGU_IDS: list[int] = [TOKEN_TO_ID[b] for b in ("A", "C", "G", "U")]
