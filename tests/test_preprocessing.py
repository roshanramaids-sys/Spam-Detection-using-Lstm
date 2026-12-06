"""Tests for text normalization, tokenization, and sequence padding."""

from pathlib import Path

import numpy as np

from models.tokenizer_utils import (
    EMAIL_TOKEN,
    MONEY_TOKEN,
    NUM_TOKEN,
    PAD_TOKEN,
    UNK_TOKEN,
    URL_TOKEN,
    SpamTokenizer,
    clean_text,
    tokenize_text,
)


def test_clean_text_normalizes_entities() -> None:
    raw = "URGENT! Claim $500 at https://evil.example.com or email win@example.org call 123456"
    cleaned = clean_text(raw)
    assert URL_TOKEN.lower() in cleaned
    assert EMAIL_TOKEN.lower() in cleaned
    assert MONEY_TOKEN.lower() in cleaned
    assert NUM_TOKEN.lower() in cleaned
    assert "!" in cleaned


def test_clean_text_handles_empty_and_non_string() -> None:
    assert clean_text("") == ""
    assert clean_text("   \n\t ") == ""
    assert clean_text(None) == ""  # type: ignore[arg-type]


def test_tokenizer_fit_encode_and_pad(tmp_path: Path) -> None:
    texts = ["hello world free prize", "hello team meeting tomorrow"]
    tok = SpamTokenizer(max_vocab_size=50, max_seq_length=6)
    tok.fit(texts)

    assert tok.vocab_size > 6
    encoded = tok.encode(["hello unknown_xyz", "a b c d e f g h"])
    assert encoded.shape == (2, 6)
    assert encoded.dtype == np.int64
    # Unknown token maps to UNK index
    assert tok.word_to_idx[UNK_TOKEN.lower()] in encoded[0]
    # Post-padding uses PAD index
    assert encoded[0, -1] == tok.word_to_idx[PAD_TOKEN.lower()]

    save_path = tmp_path / "tokenizer.json"
    tok.save(save_path)
    loaded = SpamTokenizer.load(save_path)
    assert loaded.word_to_idx == tok.word_to_idx
    assert np.array_equal(loaded.encode(["hello world"]), tok.encode(["hello world"]))


def test_tokenize_text_empty() -> None:
    assert tokenize_text("") == []
    assert tokenize_text("   ") == []
