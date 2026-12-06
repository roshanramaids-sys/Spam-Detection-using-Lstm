"""PyTorch Bidirectional LSTM architecture for binary spam classification."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from config.settings import (
    BIDIRECTIONAL,
    DROPOUT,
    EMBEDDING_DIM,
    HIDDEN_DIM,
    NUM_LAYERS,
)


class SpamLSTMClassifier(nn.Module):
    """Embedding + Bidirectional LSTM + Masked Pooling + Dense classifier."""

    def __init__(
        self,
        vocab_size: int,
        embedding_dim: int = EMBEDDING_DIM,
        hidden_dim: int = HIDDEN_DIM,
        num_layers: int = NUM_LAYERS,
        dropout: float = DROPOUT,
        bidirectional: bool = BIDIRECTIONAL,
        pad_idx: int = 0,
    ) -> None:
        super().__init__()
        self.vocab_size = int(vocab_size)
        self.embedding_dim = int(embedding_dim)
        self.hidden_dim = int(hidden_dim)
        self.num_layers = int(num_layers)
        self.dropout_rate = float(dropout)
        self.bidirectional = bool(bidirectional)
        self.pad_idx = int(pad_idx)

        self.embedding = nn.Embedding(
            num_embeddings=self.vocab_size,
            embedding_dim=self.embedding_dim,
            padding_idx=self.pad_idx,
        )
        self.embed_dropout = nn.Dropout(self.dropout_rate)

        lstm_dropout = self.dropout_rate if self.num_layers > 1 else 0.0
        self.lstm = nn.LSTM(
            input_size=self.embedding_dim,
            hidden_size=self.hidden_dim,
            num_layers=self.num_layers,
            batch_first=True,
            bidirectional=self.bidirectional,
            dropout=lstm_dropout,
        )

        lstm_out_dim = self.hidden_dim * (2 if self.bidirectional else 1)
        # Concatenate masked mean pooling and masked max pooling
        pooled_dim = lstm_out_dim * 2
        self.classifier = nn.Sequential(
            nn.Dropout(self.dropout_rate),
            nn.Linear(pooled_dim, 64),
            nn.ReLU(),
            nn.Dropout(self.dropout_rate * 0.5),
            nn.Linear(64, 1),
        )

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Return raw logits of shape (batch_size,) for BCEWithLogitsLoss / sigmoid."""
        mask = (input_ids != self.pad_idx).unsqueeze(-1)  # (B, L, 1)
        embedded = self.embed_dropout(self.embedding(input_ids))  # (B, L, E)
        lstm_out, _ = self.lstm(embedded)  # (B, L, H * dirs)

        # Masked mean pooling
        masked_out = lstm_out * mask.float()
        lengths = mask.sum(dim=1).clamp(min=1).float()
        mean_pool = masked_out.sum(dim=1) / lengths

        # Masked max pooling
        neg_inf = torch.finfo(lstm_out.dtype).min
        max_input = lstm_out.masked_fill(~mask, neg_inf)
        max_pool, _ = max_input.max(dim=1)
        # Guard against all-pad sequences
        has_tokens = (mask.sum(dim=1) > 0).float()
        max_pool = max_pool * has_tokens

        combined = torch.cat([mean_pool, max_pool], dim=1)
        logits = self.classifier(combined).squeeze(-1)
        return logits

    def predict_proba(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Return spam probabilities in [0, 1]."""
        logits = self.forward(input_ids)
        return torch.sigmoid(logits)

    def get_config(self) -> dict[str, Any]:
        return {
            "vocab_size": self.vocab_size,
            "embedding_dim": self.embedding_dim,
            "hidden_dim": self.hidden_dim,
            "num_layers": self.num_layers,
            "dropout": self.dropout_rate,
            "bidirectional": self.bidirectional,
            "pad_idx": self.pad_idx,
        }

    def save_checkpoint(self, path: Path) -> None:
        """Save model weights and architecture config."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "config": self.get_config(),
            "state_dict": self.state_dict(),
        }
        torch.save(payload, path)

    @classmethod
    def load_checkpoint(cls, path: Path, device: str = "cpu") -> "SpamLSTMClassifier":
        """Load model weights and architecture config safely."""
        payload = torch.load(path, map_location=device, weights_only=True)
        config = payload["config"]
        model = cls(**config)
        model.load_state_dict(payload["state_dict"])
        model.eval()
        return model
