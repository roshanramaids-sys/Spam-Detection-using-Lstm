"""Text normalization, vocabulary construction, and sequence encoding."""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from typing import Iterable

import numpy as np

from config.settings import MAX_SEQ_LENGTH, MAX_VOCAB_SIZE

PAD_TOKEN = "<PAD>"
UNK_TOKEN = "<UNK>"
URL_TOKEN = "<URL>"
EMAIL_TOKEN = "<EMAIL>"
NUM_TOKEN = "<NUM>"
MONEY_TOKEN = "<MONEY>"

SPECIAL_TOKENS = [
    PAD_TOKEN,
    UNK_TOKEN,
    URL_TOKEN,
    EMAIL_TOKEN,
    NUM_TOKEN,
    MONEY_TOKEN,
]

_URL_RE = re.compile(r"(https?://\S+|www\.\S+)", re.IGNORECASE)
_EMAIL_RE = re.compile(r"\b[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}\b")
_MONEY_RE = re.compile(r"([$£€₹]\s?\d+(?:[.,]\d+)?)")
_NUM_RE = re.compile(r"\b\d+(?:[.,:/-]\d+)*\b")
_PUNCT_RE = re.compile(r"([!?.,;:])")
_NON_ALNUM_RE = re.compile(r"[^a-z0-9<>!?.,;:\s]")
_WHITESPACE_RE = re.compile(r"\s+")


def clean_text(text: str) -> str:
    """Normalize raw message text while preserving structural spam cues."""
    if not isinstance(text, str):
        return ""

    normalized = text.strip().lower()
    if not normalized:
        return ""

    normalized = _URL_RE.sub(f" {URL_TOKEN.lower()} ", normalized)
    normalized = _EMAIL_RE.sub(f" {EMAIL_TOKEN.lower()} ", normalized)
    normalized = _MONEY_RE.sub(f" {MONEY_TOKEN.lower()} ", normalized)
    normalized = _NUM_RE.sub(f" {NUM_TOKEN.lower()} ", normalized)
    normalized = _PUNCT_RE.sub(r" \1 ", normalized)
    normalized = _NON_ALNUM_RE.sub(" ", normalized)
    normalized = _WHITESPACE_RE.sub(" ", normalized).strip()
    return normalized


def tokenize_text(text: str) -> list[str]:
    """Clean and split text into word/symbol tokens."""
    cleaned = clean_text(text)
    if not cleaned:
        return []
    return cleaned.split(" ")


class SpamTokenizer:
    """Vocabulary builder and sequence encoder/padder for LSTM inference."""

    def __init__(
        self,
        max_vocab_size: int = MAX_VOCAB_SIZE,
        max_seq_length: int = MAX_SEQ_LENGTH,
    ) -> None:
        self.max_vocab_size = int(max_vocab_size)
        self.max_seq_length = int(max_seq_length)
        self.word_to_idx: dict[str, int] = {
            tok.lower() if tok.startswith("<") else tok: idx
            for idx, tok in enumerate(SPECIAL_TOKENS)
        }
        self.idx_to_word: dict[int, str] = {v: k for k, v in self.word_to_idx.items()}
        self.token_counts: dict[str, int] = {}

    @property
    def pad_idx(self) -> int:
        return self.word_to_idx[PAD_TOKEN.lower()]

    @property
    def unk_idx(self) -> int:
        return self.word_to_idx[UNK_TOKEN.lower()]

    @property
    def vocab_size(self) -> int:
        return len(self.word_to_idx)

    def fit(self, texts: Iterable[str]) -> "SpamTokenizer":
        """Build vocabulary from training texts only (prevents data leakage)."""
        counter: Counter[str] = Counter()
        for text in texts:
            tokens = tokenize_text(text)
            counter.update(tokens)

        self.word_to_idx = {
            tok.lower(): idx for idx, tok in enumerate(SPECIAL_TOKENS)
        }
        available_slots = max(0, self.max_vocab_size - len(SPECIAL_TOKENS))
        for token, _freq in counter.most_common(available_slots):
            if token not in self.word_to_idx:
                self.word_to_idx[token] = len(self.word_to_idx)

        self.idx_to_word = {v: k for k, v in self.word_to_idx.items()}
        self.token_counts = dict(counter.most_common(200))
        return self

    def text_to_sequence(self, text: str) -> list[int]:
        """Convert a single text string into a list of token IDs."""
        tokens = tokenize_text(text)
        unk = self.unk_idx
        return [self.word_to_idx.get(tok, unk) for tok in tokens]

    def texts_to_sequences(self, texts: Iterable[str]) -> list[list[int]]:
        """Convert multiple texts into token ID sequences."""
        return [self.text_to_sequence(t) for t in texts]

    def pad_sequences(self, sequences: list[list[int]]) -> np.ndarray:
        """Pad or truncate sequences to fixed max_seq_length (post-padding)."""
        arr = np.full(
            (len(sequences), self.max_seq_length),
            fill_value=self.pad_idx,
            dtype=np.int64,
        )
        for i, seq in enumerate(sequences):
            if not seq:
                continue
            truncated = seq[: self.max_seq_length]
            arr[i, : len(truncated)] = truncated
        return arr

    def encode(self, texts: Iterable[str]) -> np.ndarray:
        """Tokenize and pad texts into a 2D int64 numpy array."""
        sequences = self.texts_to_sequences(texts)
        return self.pad_sequences(sequences)

    def top_tokens(self, n: int = 25) -> list[tuple[str, int]]:
        """Return top N most frequent tokens observed during training."""
        items = [
            (tok, count)
            for tok, count in self.token_counts.items()
            if tok not in {t.lower() for t in SPECIAL_TOKENS}
        ]
        items.sort(key=lambda x: x[1], reverse=True)
        return items[:n]

    def save(self, path: Path) -> None:
        """Persist tokenizer vocabulary and config to JSON."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "max_vocab_size": self.max_vocab_size,
            "max_seq_length": self.max_seq_length,
            "word_to_idx": self.word_to_idx,
            "token_counts": self.token_counts,
        }
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "SpamTokenizer":
        """Load tokenizer from JSON file."""
        path = Path(path)
        payload = json.loads(path.read_text(encoding="utf-8"))
        tok = cls(
            max_vocab_size=int(payload["max_vocab_size"]),
            max_seq_length=int(payload["max_seq_length"]),
        )
        tok.word_to_idx = {str(k): int(v) for k, v in payload["word_to_idx"].items()}
        tok.idx_to_word = {v: k for k, v in tok.word_to_idx.items()}
        tok.token_counts = {str(k): int(v) for k, v in payload.get("token_counts", {}).items()}
        return tok
