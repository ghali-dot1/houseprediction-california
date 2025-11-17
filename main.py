from __future__ import annotations

import argparse
import os
from pathlib import Path

import pandas as pd

from src.evaluate import evaluate_and_save
from src.importance import compute_importance
from src.report import generate_report
from src.train import train_and_save


def _env_flag(name: str, default: bool = False) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def run_pipeline(*, fast: bool, skip_importance: bool, use_xgb: bool, seed: int | None) -> None:
    data_path = Path("data/processed_housing.csv")
    if not data_path.exists():
        raise FileNotFoundError(
            f"Expected local dataset at {data_path}. Please ensure it exists before running."
        )

    training_output = train_and_save(
        data_source="local",
        target="median_house_value",
        random_state=seed,
        use_xgb=use_xgb,
        fast=fast,
    )

    eval_result = evaluate_and_save(
        training_output["y_val"],
        training_output["preds"],
        cv_rmse_mean=training_output["cv_rmse_mean"],
        cv_rmse_std=training_output["cv_rmse_std"],
    )
    metrics = eval_result["metrics"]
    metric_artifacts = eval_result["artifacts"]

    if skip_importance:
        top_features = []
    else:
        top_features = compute_importance(
            model_path=training_output["model_path"],
            target="median_house_value",
            fast=fast,
        )

    df = pd.read_csv(data_path)
    rows, cols = df.shape
    report_path = generate_report(
        "artifacts/report.txt",
        metrics,
        top_features,
        rows,
        cols,
        training_output["model_name"],
    )

    importance_path = Path("artifacts") / "feature_importance.csv"

    print("\nArtifacts Generated:")
    print(f"  Model: {training_output['model_path']}")
    print(f"  Metrics JSON: {metric_artifacts['metrics_path']}")
    print(f"  Predictions CSV: {metric_artifacts['preds_path']}")
    print(f"  Feature Importance CSV: {importance_path}")
    print(f"  Report: {report_path}")

    print("\nReport Preview (first 10 lines):")
    with report_path.open("r", encoding="utf-8") as handle:
        for idx in range(10):
            line = handle.readline()
            if not line:
                break
            print(line.rstrip())


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the California housing model pipeline.")
    fast_default = _env_flag("FAST", False)
    parser.add_argument(
        "--fast",
        action="store_true",
        help="Skip heavy settings (sample data, fewer CV folds, avoid XGBoost).",
    )
    parser.add_argument(
        "--full",
        dest="fast",
        action="store_false",
        help="Run the full training configuration.",
    )
    parser.set_defaults(fast=fast_default)

    parser.add_argument(
        "--no-xgb",
        action="store_true",
        default=_env_flag("NO_XGB", False),
        help="Force-disable XGBoost even outside fast mode.",
    )
    parser.add_argument(
        "--skip-importance",
        action="store_true",
        default=_env_flag("SKIP_IMPORTANCE", False),
        help="Skip permutation feature importance to keep runs lightweight.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Reproducibility seed. Leave unset for a unique random seed each run.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    fast = bool(args.fast)
    use_xgb = not bool(args.no_xgb) and not fast
    run_pipeline(
        fast=fast,
        skip_importance=bool(args.skip_importance or fast),
        use_xgb=use_xgb,
        seed=args.seed,
    )
