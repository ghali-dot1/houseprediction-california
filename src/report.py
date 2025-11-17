"""Reporting utilities."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Dict, List

from .utils import ensure_dir


def _format_feature_line(idx: int, feature: str, importance: float) -> str:
    return f"{idx}. {feature} = {importance:.6f}"


def generate_report(
    report_path: str | Path,
    metrics: Dict[str, float],
    top_features: List[Dict[str, float]],
    n_rows: int,
    n_cols: int,
    model_name: str,
) -> Path:
    path = Path(report_path)
    ensure_dir(path.parent)

    timestamp = datetime.utcnow().isoformat(timespec="seconds") + "Z"
    cv_mean = metrics.get("cv_rmse_mean", "n/a")
    cv_std = metrics.get("cv_rmse_std", "n/a")
    rmse = metrics.get("rmse", "n/a")
    mae = metrics.get("mae", "n/a")
    r2 = metrics.get("r2", "n/a")

    lines = [
        f"Timestamp: {timestamp}",
        f"Dataset size: {n_rows} rows x {n_cols} columns",
        f"Model: {model_name}",
        f"CV RMSE (mean ± std): {cv_mean} ± {cv_std}",
        f"Holdout RMSE: {rmse}",
        f"Holdout MAE: {mae}",
        f"Holdout R2: {r2}",
        "Top 10 Features:",
    ]

    if not top_features:
        lines.append("  Feature importance skipped in FAST mode.")
    else:
        for idx, feat in enumerate(top_features, start=1):
            lines.append(
                "  "
                + _format_feature_line(
                    idx,
                    str(feat.get("feature", "n/a")),
                    float(feat.get("importance", 0.0)),
                )
            )

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path
