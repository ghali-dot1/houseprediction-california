"""Feature engineering and preprocessing."""

from __future__ import annotations

from typing import Tuple

import pandas as pd
import sklearn
from packaging import version
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def _one_hot() -> OneHotEncoder:
    if version.parse(sklearn.__version__) >= version.parse("1.2"):
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    return OneHotEncoder(handle_unknown="ignore", sparse=False)


def _add_features(df: pd.DataFrame) -> pd.DataFrame:
    enriched = df.copy()
    eps = 1e-9
    if all(col in enriched.columns for col in ("total_rooms", "households")):
        enriched["rooms_per_household"] = enriched["total_rooms"] / (enriched["households"] + eps)
    if all(col in enriched.columns for col in ("total_bedrooms", "total_rooms")):
        enriched["bedrooms_per_room"] = enriched["total_bedrooms"] / (enriched["total_rooms"] + eps)
    if all(col in enriched.columns for col in ("population", "households")):
        enriched["population_per_household"] = enriched["population"] / (enriched["households"] + eps)
    return enriched


def augment_features(df: pd.DataFrame) -> pd.DataFrame:
    """Return a dataframe with engineered helper ratios."""
    return _add_features(df)


def build_preprocessor(df: pd.DataFrame) -> Tuple[ColumnTransformer, list[str], list[str]]:
    categorical = [col for col in df.columns if df[col].dtype == "object"]
    numeric = [col for col in df.columns if col not in categorical]

    preprocessor = ColumnTransformer(
        [
            ("num", StandardScaler(), numeric),
            ("cat", _one_hot(), categorical),
        ]
    )
    return preprocessor, numeric, categorical
