"""Training pipeline."""

from __future__ import annotations

from pathlib import Path

import joblib
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import make_scorer, mean_squared_error
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline

from .data import load_dataset
from .features import augment_features, build_preprocessor
from .utils import ensure_dir, ts

try:
    from xgboost import XGBRegressor

    _HAS_XGBOOST = True
except Exception:  # pragma: no cover - optional dependency
    _HAS_XGBOOST = False
    XGBRegressor = None  # type: ignore


def _model(use_xgb: bool, fast: bool, random_state: int | None) -> Pipeline:
    rf_kwargs = {"random_state": random_state, "n_jobs": 1}
    if fast:
        return RandomForestRegressor(
            n_estimators=150,
            max_depth=12,
            min_samples_leaf=2,
            max_features="sqrt",
            **rf_kwargs,
        )
    if use_xgb and _HAS_XGBOOST:
        xgb_kwargs = {"random_state": random_state} if random_state is not None else {}
        return XGBRegressor(
            objective="reg:squarederror",
            n_estimators=500,
            learning_rate=0.05,
            max_depth=6,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_lambda=1.0,
            n_jobs=1,
            **xgb_kwargs,
        )
    return RandomForestRegressor(
        n_estimators=500,
        min_samples_leaf=2,
        **rf_kwargs,
    )


def _rmse(y_true, y_pred) -> float:
    return float(mean_squared_error(y_true, y_pred) ** 0.5)


def train_and_save(
    data_source: str,
    target: str,
    random_state: int | None = None,
    use_xgb: bool = True,
    fast: bool = False,
):
    X, y = load_dataset(source=data_source, target=target)
    if fast and len(X) > 8_000:
        sampled = X.sample(n=8_000, random_state=random_state)
        y = y.loc[sampled.index]
        X = sampled

    X = augment_features(X)
    preprocessor, _, _ = build_preprocessor(X)
    model = _model(use_xgb=use_xgb, fast=fast, random_state=random_state)
    pipeline = Pipeline([("prep", preprocessor), ("model", model)])

    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, random_state=random_state
    )

    n_folds = 3 if fast else 5
    kf = KFold(n_splits=n_folds, shuffle=True, random_state=random_state)
    scoring = make_scorer(_rmse, greater_is_better=False)
    cv_scores = -1.0 * cross_val_score(
        pipeline,
        X_train,
        y_train,
        cv=kf,
        scoring=scoring,
        n_jobs=1,
    )
    cv_mean = float(cv_scores.mean())
    cv_std = float(cv_scores.std())
    print(f"[CV] RMSE mean={cv_mean:.2f} | std={cv_std:.2f}")

    pipeline.fit(X_train, y_train)
    preds = pipeline.predict(X_val)

    ensure_dir("artifacts")
    model_path = Path("artifacts") / f"model-{ts()}.joblib"
    joblib.dump(pipeline, model_path)
    print(f"[SAVE] {model_path}")

    return {
        "model_path": str(model_path),
        "X_val": X_val,
        "y_val": y_val,
        "preds": preds,
        "cv_rmse_mean": cv_mean,
        "cv_rmse_std": cv_std,
        "model_name": pipeline.named_steps["model"].__class__.__name__,
    }
