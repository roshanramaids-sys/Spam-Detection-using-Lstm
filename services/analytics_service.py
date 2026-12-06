"""Analytics aggregation service computed strictly from real SQLite records."""

from __future__ import annotations

from collections import Counter
from typing import Any

import pandas as pd

from database.db_manager import DatabaseManager


def build_analytics_summary(db: DatabaseManager) -> dict[str, Any]:
    """Compute live analytics metrics and chart dataframes from stored predictions."""
    records = db.get_all_predictions_for_analytics()

    if not records:
        return {
            "total_analyzed": 0,
            "spam_count": 0,
            "ham_count": 0,
            "uncertain_count": 0,
            "spam_rate": 0.0,
            "avg_confidence": 0.0,
            "avg_processing_ms": 0.0,
            "df": pd.DataFrame(),
            "daily_activity": pd.DataFrame(),
            "weekly_activity": pd.DataFrame(),
            "top_indicators": pd.DataFrame(),
        }

    df = pd.DataFrame(records)
    df["created_dt"] = pd.to_datetime(df["created_at"], errors="coerce", utc=True)
    df["date"] = df["created_dt"].dt.strftime("%Y-%m-%d")
    df["week"] = df["created_dt"].dt.strftime("%Y-W%W")

    total = len(df)
    spam_count = int((df["prediction"] == "SPAM").sum())
    ham_count = int((df["prediction"] == "HAM").sum())
    uncertain_count = int((df["prediction"] == "UNCERTAIN").sum())
    spam_rate = (spam_count / total) * 100.0 if total > 0 else 0.0

    daily_activity = (
        df.groupby(["date", "prediction"])
        .size()
        .unstack(fill_value=0)
        .reset_index()
    )
    for col in ("SPAM", "HAM", "UNCERTAIN"):
        if col not in daily_activity.columns:
            daily_activity[col] = 0

    weekly_activity = (
        df.groupby(["week", "prediction"])
        .size()
        .unstack(fill_value=0)
        .reset_index()
    )
    for col in ("SPAM", "HAM", "UNCERTAIN"):
        if col not in weekly_activity.columns:
            weekly_activity[col] = 0

    indicator_counter: Counter[str] = Counter()
    for items in df["risk_indicators"]:
        if isinstance(items, list):
            indicator_counter.update(items)

    top_indicators = pd.DataFrame(
        indicator_counter.most_common(10),
        columns=["Indicator", "Count"],
    )

    return {
        "total_analyzed": total,
        "spam_count": spam_count,
        "ham_count": ham_count,
        "uncertain_count": uncertain_count,
        "spam_rate": round(spam_rate, 2),
        "avg_confidence": round(float(df["confidence"].mean()) * 100.0, 2),
        "avg_processing_ms": round(float(df["processing_ms"].mean()), 2),
        "df": df,
        "daily_activity": daily_activity,
        "weekly_activity": weekly_activity,
        "top_indicators": top_indicators,
    }
