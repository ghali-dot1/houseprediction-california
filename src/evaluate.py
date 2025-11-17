"""Evaluation helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional

import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from .utils import ensure_dir, save_json, ts


def evaluate_and_save(
    y_true,
    y_pred,
    *,
    cv_rmse_mean: Optional[float] = None,
    cv_rmse_std: Optional[float] = None,
) -> Dict[str, object]:
    rmse = float(mean_squared_error(y_true, y_pred) ** 0.5)
    mae = float(mean_absolute_error(y_true, y_pred))
    r2 = float(r2_score(y_true, y_pred))

    metrics = {"rmse": rmse, "mae": mae, "r2": r2}
    if cv_rmse_mean is not None:
        metrics["cv_rmse_mean"] = float(cv_rmse_mean)
    if cv_rmse_std is not None:
        metrics["cv_rmse_std"] = float(cv_rmse_std)

    ensure_dir("artifacts")
    timestamp = ts()
    metrics_path = Path("artifacts") / f"metrics-{timestamp}.json"
    save_json(metrics_path, metrics)

    preds_path = Path("artifacts") / f"preds-{timestamp}.csv"
    pd.DataFrame({"y_true": y_true, "y_pred": y_pred}).to_csv(preds_path, index=False)

    print(
        f"[METRICS] RMSE={rmse:.2f} | MAE={mae:.2f} | R2={r2:.3f}"
        + (
            f" | CV_RMSE={cv_rmse_mean:.2f}±{cv_rmse_std:.2f}" if cv_rmse_mean is not None else ""
        )
    )

    return {
        "metrics": metrics,
        "artifacts": {
            "metrics_path": str(metrics_path),
            "preds_path": str(preds_path),
        },
    }
