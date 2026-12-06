"""Dataset downloading, validation, cleaning, and stratified splitting."""

from __future__ import annotations

import io
import zipfile
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import requests
from sklearn.model_selection import train_test_split

from config.settings import (
    DATA_DIR,
    DATASET_FILE_PATH,
    RANDOM_SEED,
    TEST_SIZE,
    UCI_SMS_SPAM_URL,
    VAL_SIZE,
)


@dataclass
class DatasetSplit:
    """Container for leak-free stratified dataset splits and audit stats."""

    X_train: list[str]
    y_train: list[int]
    X_val: list[str]
    y_val: list[int]
    X_test: list[str]
    y_test: list[int]
    total_raw_rows: int
    invalid_rows_removed: int
    duplicate_rows_removed: int
    total_clean_rows: int
    spam_count: int
    ham_count: int


def download_uci_sms_dataset(target_path: Path = DATASET_FILE_PATH) -> Path:
    """Download and extract the UCI SMS Spam Collection dataset if missing."""
    target_path = Path(target_path)
    target_path.parent.mkdir(parents=True, exist_ok=True)
    if target_path.exists() and target_path.stat().st_size > 0:
        return target_path

    response = requests.get(UCI_SMS_SPAM_URL, timeout=30)
    response.raise_for_status()

    with zipfile.ZipFile(io.BytesIO(response.content)) as zf:
        member_name = None
        for name in zf.namelist():
            if name.endswith("SMSSpamCollection") or name.endswith(".txt"):
                member_name = name
                break
        if member_name is None:
            raise ValueError("Could not find SMSSpamCollection inside downloaded archive.")
        target_path.write_bytes(zf.read(member_name))

    return target_path


def load_and_validate_dataset(dataset_path: Path = DATASET_FILE_PATH) -> tuple[pd.DataFrame, dict[str, int]]:
    """Load dataset, validate labels/text, normalize, and deduplicate."""
    dataset_path = Path(dataset_path)
    if not dataset_path.exists():
        raise FileNotFoundError(f"Dataset file not found: {dataset_path}")

    df = pd.read_csv(
        dataset_path,
        sep="\t",
        header=None,
        names=["label", "text"],
        encoding="utf-8",
        on_bad_lines="skip",
        quoting=3,
    )

    total_raw = len(df)
    df["label"] = df["label"].astype(str).str.strip().str.lower()
    df["text"] = df["text"].fillna("").astype(str).str.strip()

    valid_mask = df["label"].isin(["ham", "spam"]) & (df["text"].str.len() > 0)
    invalid_removed = int((~valid_mask).sum())
    df = df[valid_mask].copy()

    before_dedup = len(df)
    df = df.drop_duplicates(subset=["label", "text"], keep="first").reset_index(drop=True)
    duplicates_removed = int(before_dedup - len(df))

    df["target"] = df["label"].map({"ham": 0, "spam": 1}).astype(int)

    stats = {
        "total_raw_rows": int(total_raw),
        "invalid_rows_removed": invalid_removed,
        "duplicate_rows_removed": duplicates_removed,
        "total_clean_rows": int(len(df)),
        "spam_count": int((df["target"] == 1).sum()),
        "ham_count": int((df["target"] == 0).sum()),
    }
    return df, stats


def prepare_stratified_splits(
    dataset_path: Path = DATASET_FILE_PATH,
    test_size: float = TEST_SIZE,
    val_size: float = VAL_SIZE,
    random_seed: int = RANDOM_SEED,
    download_if_missing: bool = True,
) -> DatasetSplit:
    """Create stratified train, validation, and independent test splits."""
    if download_if_missing and not Path(dataset_path).exists():
        download_uci_sms_dataset(dataset_path)

    df, stats = load_and_validate_dataset(dataset_path)
    if len(df) < 50:
        raise ValueError("Dataset too small after cleaning to train a reliable model.")

    texts = df["text"].tolist()
    labels = df["target"].tolist()

    X_train_val, X_test, y_train_val, y_test = train_test_split(
        texts,
        labels,
        test_size=test_size,
        stratify=labels,
        random_state=random_seed,
    )

    X_train, X_val, y_train, y_val = train_test_split(
        X_train_val,
        y_train_val,
        test_size=val_size,
        stratify=y_train_val,
        random_state=random_seed,
    )

    return DatasetSplit(
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        X_test=X_test,
        y_test=y_test,
        **stats,
    )
