"""CLI helper to download dataset, train the LSTM model, and verify artifacts."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from database.db_manager import DatabaseManager  # noqa: E402
from training.train import train_and_save_model  # noqa: E402


def main() -> None:
    print("Initializing SENTINEL AI database...")
    DatabaseManager()

    print("Downloading dataset (if needed) and training Bidirectional LSTM...")
    def on_epoch(ep: int, total: int, m: dict[str, float]) -> None:
        print(
            f"  [Epoch {ep:02d}/{total:02d}] "
            f"loss={m['train_loss']:.4f} val_loss={m['val_loss']:.4f} "
            f"acc={m['train_acc']:.4f} val_acc={m['val_acc']:.4f}"
        )

    metadata = train_and_save_model(progress_callback=on_epoch)
    tm = metadata["test_metrics"]
    print("\nTraining complete. Independent Test Metrics:")
    print(f"  Accuracy : {tm['accuracy']:.4f}")
    print(f"  Precision: {tm['precision']:.4f}")
    print(f"  Recall   : {tm['recall']:.4f}")
    print(f"  F1-Score : {tm['f1_score']:.4f}")
    print(f"  ROC-AUC  : {tm['roc_auc']:.4f}")
    print(f"  Confusion Matrix: {tm['confusion_matrix']}")


if __name__ == "__main__":
    main()
