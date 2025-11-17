"""Dataset loading utilities (local-only)."""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

import pandas as pd

PROCESSED_PATH = Path("data/processed_housing.csv")


def _normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    renamed = {col: col.strip().lower().replace(" ", "_") for col in df.columns}
    return df.rename(columns=renamed)


def load_dataset(source: str, target: str) -> Tuple[pd.DataFrame, pd.Series]:
    """Load features/target strictly from the local processed dataset."""
    if source != "local":
        raise ValueError("Only 'local' data source is supported.")

    if not PROCESSED_PATH.exists():
        raise FileNotFoundError(
            f"Expected local dataset at {PROCESSED_PATH}. Please place the CSV before running."
        )

    df = pd.read_csv(PROCESSED_PATH)
    df = _normalize_columns(df)
    if target not in df.columns:
        raise ValueError(
            f"Target '{target}' not found. Available columns: {df.columns.tolist()}"
        )

    y = df[target]
    X = df.drop(columns=[target])
    return X, y
