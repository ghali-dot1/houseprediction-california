"""Permutation feature importance utilities."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional

import joblib
import pandas as pd
from sklearn.inspection import permutation_importance

from .data import load_dataset
from .features import augment_features
from .utils import ensure_dir

_MAX_IMPORTANCE_ROWS = 5000


def _latest_model_path() -> Path:
    artifacts_dir = Path("artifacts")
    ensure_dir(artifacts_dir)
    candidates = sorted(artifacts_dir.glob("model-*.joblib"), key=lambda p: p.stat().st_mtime)
    if not candidates:
        raise FileNotFoundError("No model artifacts found to compute feature importance.")
    return candidates[-1]


def compute_importance(
    model_path: Optional[str] = None,
    target: str = "median_house_value",
    fast: bool = False,
) -> List[Dict[str, float]]:
    path = Path(model_path) if model_path else _latest_model_path()
    if not path.exists():
        raise FileNotFoundError(f"Model artifact not found at {path}")

    pipeline = joblib.load(path)
    X, y = load_dataset(source="local", target=target)
    X = augment_features(X)

    if len(X) > _MAX_IMPORTANCE_ROWS:
        sample = X.sample(n=_MAX_IMPORTANCE_ROWS, random_state=42)
        y_sample = y.loc[sample.index]
    else:
        sample = X
        y_sample = y

    n_repeats = 1 if fast else 5
    perm = permutation_importance(
        pipeline,
        sample,
        y_sample,
        n_repeats=n_repeats,
        random_state=42,
        n_jobs=1,
    )

    feature_names = list(sample.columns)
    importance_df = pd.DataFrame(
        {
            "feature": feature_names,
            "importance": perm.importances_mean,
            "importance_std": perm.importances_std,
        }
    ).sort_values("importance", ascending=False)

    ensure_dir("artifacts")
    importance_path = Path("artifacts") / "feature_importance.csv"
    importance_df.to_csv(importance_path, index=False)

    top_features = (
        importance_df[["feature", "importance"]]
        .head(10)
        .to_dict(orient="records")
    )
    return top_features
