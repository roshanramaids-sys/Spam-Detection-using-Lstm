"""End-to-end training script for SENTINEL AI Bidirectional LSTM model."""

from __future__ import annotations

import json
import random
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from config.settings import (
    BATCH_SIZE,
    BIDIRECTIONAL,
    DATASET_FILE_PATH,
    DATASET_SOURCE_NAME,
    DROPOUT,
    EMBEDDING_DIM,
    EPOCHS,
    HIDDEN_DIM,
    LEARNING_RATE,
    MAX_SEQ_LENGTH,
    MAX_VOCAB_SIZE,
    MODEL_METADATA_PATH,
    MODEL_WEIGHTS_PATH,
    NUM_LAYERS,
    RANDOM_SEED,
    TOKENIZER_PATH,
    WEIGHT_DECAY,
)
from models.lstm_model import SpamLSTMClassifier
from models.tokenizer_utils import SpamTokenizer
from training.dataset_loader import prepare_stratified_splits
from training.evaluate import compute_classification_metrics


def _set_seed(seed: int = RANDOM_SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _predict_probabilities(
    model: SpamLSTMClassifier,
    X_encoded: np.ndarray,
    batch_size: int = 128,
    device: str = "cpu",
) -> np.ndarray:
    model.eval()
    tensor_x = torch.tensor(X_encoded, dtype=torch.long)
    loader = DataLoader(TensorDataset(tensor_x), batch_size=batch_size, shuffle=False)
    probs: list[np.ndarray] = []
    with torch.no_grad():
        for (batch_x,) in loader:
            batch_x = batch_x.to(device)
            batch_probs = model.predict_proba(batch_x).cpu().numpy()
            probs.append(batch_probs)
    return np.concatenate(probs, axis=0)


def train_and_save_model(
    dataset_path: Path = DATASET_FILE_PATH,
    epochs: int = EPOCHS,
    batch_size: int = BATCH_SIZE,
    learning_rate: float = LEARNING_RATE,
    progress_callback: Callable[[int, int, dict[str, float]], None] | None = None,
) -> dict[str, Any]:
    """Train the Bidirectional LSTM on the dataset, evaluate on test set, and save artifacts."""
    _set_seed(RANDOM_SEED)
    device = "cpu"

    splits = prepare_stratified_splits(dataset_path=dataset_path, download_if_missing=True)

    # Fit tokenizer ONLY on training set to prevent data leakage
    tokenizer = SpamTokenizer(max_vocab_size=MAX_VOCAB_SIZE, max_seq_length=MAX_SEQ_LENGTH)
    tokenizer.fit(splits.X_train)

    X_train_seq = tokenizer.encode(splits.X_train)
    X_val_seq = tokenizer.encode(splits.X_val)
    X_test_seq = tokenizer.encode(splits.X_test)

    y_train_arr = np.asarray(splits.y_train, dtype=np.float32)
    y_val_arr = np.asarray(splits.y_val, dtype=np.float32)
    y_test_arr = np.asarray(splits.y_test, dtype=np.int64)

    train_dataset = TensorDataset(
        torch.tensor(X_train_seq, dtype=torch.long),
        torch.tensor(y_train_arr, dtype=torch.float32),
    )
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)

    # Handle class imbalance via pos_weight = (#ham / #spam) capped responsibly
    num_pos = float(np.sum(y_train_arr == 1))
    num_neg = float(np.sum(y_train_arr == 0))
    pos_weight_val = min(max(num_neg / max(num_pos, 1.0), 1.0), 5.0)
    pos_weight = torch.tensor([pos_weight_val], dtype=torch.float32, device=device)

    model = SpamLSTMClassifier(
        vocab_size=tokenizer.vocab_size,
        embedding_dim=EMBEDDING_DIM,
        hidden_dim=HIDDEN_DIM,
        num_layers=NUM_LAYERS,
        dropout=DROPOUT,
        bidirectional=BIDIRECTIONAL,
        pad_idx=tokenizer.pad_idx,
    ).to(device)

    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=2
    )

    history: list[dict[str, float]] = []
    best_val_loss = float("inf")
    best_state_dict: dict[str, torch.Tensor] | None = None

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        correct_train = 0
        total_train = 0

        for batch_x, batch_y in train_loader:
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)

            optimizer.zero_grad()
            logits = model(batch_x)
            loss = criterion(logits, batch_y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            running_loss += float(loss.item()) * batch_x.size(0)
            preds = (torch.sigmoid(logits) >= 0.5).float()
            correct_train += int((preds == batch_y).sum().item())
            total_train += int(batch_x.size(0))

        train_loss = running_loss / max(total_train, 1)
        train_acc = correct_train / max(total_train, 1)

        # Validation evaluation
        val_probs = _predict_probabilities(model, X_val_seq, device=device)
        with torch.no_grad():
            val_logits = torch.logit(
                torch.tensor(np.clip(val_probs, 1e-6, 1.0 - 1e-6), dtype=torch.float32)
            )
            val_loss = float(
                criterion(val_logits, torch.tensor(y_val_arr, dtype=torch.float32)).item()
            )
        val_preds = (val_probs >= 0.5).astype(np.int64)
        val_acc = float(np.mean(val_preds == y_val_arr.astype(np.int64)))

        scheduler.step(val_loss)

        epoch_metrics = {
            "epoch": epoch,
            "train_loss": round(train_loss, 4),
            "val_loss": round(val_loss, 4),
            "train_acc": round(train_acc, 4),
            "val_acc": round(val_acc, 4),
        }
        history.append(epoch_metrics)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state_dict = {k: v.clone() for k, v in model.state_dict().items()}

        if progress_callback is not None:
            progress_callback(epoch, epochs, epoch_metrics)

    if best_state_dict is not None:
        model.load_state_dict(best_state_dict)

    # Independent test set evaluation
    test_probs = _predict_probabilities(model, X_test_seq, device=device)
    test_metrics = compute_classification_metrics(y_test_arr, test_probs, threshold=0.5)

    # Persist artifacts
    model.save_checkpoint(MODEL_WEIGHTS_PATH)
    tokenizer.save(TOKENIZER_PATH)

    total_params = sum(p.numel() for p in model.parameters())
    metadata: dict[str, Any] = {
        "model_version": "sentinel-bilstm-v1.0",
        "framework": f"PyTorch {torch.__version__}",
        "training_date": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "dataset_source": DATASET_SOURCE_NAME,
        "dataset_limitations": (
            "Trained on the public UCI SMS Spam Collection (short English SMS messages). "
            "Long-form emails, non-English text, or novel phishing domains outside the SMS "
            "distribution may exhibit lower confidence and require human review."
        ),
        "dataset_stats": {
            "total_raw_rows": splits.total_raw_rows,
            "invalid_rows_removed": splits.invalid_rows_removed,
            "duplicate_rows_removed": splits.duplicate_rows_removed,
            "total_clean_rows": splits.total_clean_rows,
            "spam_count": splits.spam_count,
            "ham_count": splits.ham_count,
            "train_samples": len(splits.X_train),
            "val_samples": len(splits.X_val),
            "test_samples": len(splits.X_test),
        },
        "vocabulary_size": tokenizer.vocab_size,
        "max_seq_length": MAX_SEQ_LENGTH,
        "top_tokens": tokenizer.top_tokens(25),
        "architecture": {
            "type": "Bidirectional LSTM + Masked Mean/Max Pooling + Dense",
            "embedding_dim": EMBEDDING_DIM,
            "hidden_dim": HIDDEN_DIM,
            "num_layers": NUM_LAYERS,
            "bidirectional": BIDIRECTIONAL,
            "dropout": DROPOUT,
            "total_parameters": total_params,
            "pos_weight_applied": round(pos_weight_val, 3),
        },
        "test_metrics": {
            "accuracy": round(test_metrics["accuracy"], 4),
            "precision": round(test_metrics["precision"], 4),
            "recall": round(test_metrics["recall"], 4),
            "f1_score": round(test_metrics["f1_score"], 4),
            "roc_auc": round(test_metrics["roc_auc"], 4),
            "confusion_matrix": test_metrics["confusion_matrix"],
            "roc_curve": test_metrics["roc_curve"],
        },
        "training_history": history,
    }

    MODEL_METADATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    MODEL_METADATA_PATH.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return metadata


if __name__ == "__main__":
    def _log_progress(ep: int, total: int, m: dict[str, float]) -> None:
        print(
            f"Epoch {ep:02d}/{total:02d} | "
            f"train_loss={m['train_loss']:.4f} val_loss={m['val_loss']:.4f} | "
            f"train_acc={m['train_acc']:.4f} val_acc={m['val_acc']:.4f}"
        )

    meta = train_and_save_model(progress_callback=_log_progress)
    tm = meta["test_metrics"]
    print("\n--- Independent Test Set Evaluation ---")
    print(f"Accuracy : {tm['accuracy']:.4f}")
    print(f"Precision: {tm['precision']:.4f}")
    print(f"Recall   : {tm['recall']:.4f}")
    print(f"F1-Score : {tm['f1_score']:.4f}")
    print(f"ROC-AUC  : {tm['roc_auc']:.4f}")
    print(f"Confusion Matrix [[TN, FP], [FN, TP]]: {tm['confusion_matrix']}")
