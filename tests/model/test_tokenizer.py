"""Unit tests for the fixed RNA tokenizer."""

from __future__ import annotations

from riboloop import MASK_IDX, PAD_IDX, RiboLoopTokenizer


def test_tokenizer_normalizes_and_preserves_iupac_tokens() -> None:
    tokenizer = RiboLoopTokenizer()
    encoded = tokenizer("acguTRY-", return_tensors="pt")["input_ids"][0].tolist()

    assert tokenizer.vocab_size == 25
    assert tokenizer.pad_token_id == PAD_IDX
    assert tokenizer.mask_token_id == MASK_IDX
    assert encoded[0] == tokenizer.cls_token_id
    assert encoded[-1] == tokenizer.eos_token_id
    assert tokenizer.convert_ids_to_tokens(encoded[1:-1]) == ["A", "C", "G", "U", "U", "R", "Y", "-"]


def test_tokenizer_round_trip(tmp_path) -> None:
    tokenizer = RiboLoopTokenizer()
    tokenizer.save_pretrained(tmp_path)
    loaded = RiboLoopTokenizer.from_pretrained(tmp_path)

    expected = tokenizer(["ACGU", "NN--"], padding=True)
    assert loaded(["ACGU", "NN--"], padding=True)["input_ids"] == expected["input_ids"]
