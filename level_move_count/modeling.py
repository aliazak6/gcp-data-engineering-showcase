"""Model training utilities for level move count prediction."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Optional
import numpy as np
import pandas as pd
import optuna
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from .config import DEFAULT_HIST_PARAMS

LOGGER = logging.getLogger(__name__)

__all__ = [
    "ModelResult",
    "build_preprocessor",
    "compute_regression_metrics",
    "build_model_pipeline",
    "build_prediction_frame",
    "train_candidate_models",
    "select_best_model",
    "extract_feature_importances",
    "tune_hist_gradient_boosting_optuna",
]


@dataclass
class ModelResult:
    name: str
    pipeline: Pipeline
    metrics: dict[str, dict[str, float]]
    predictions: dict[str, pd.DataFrame]
    parameters: Optional[dict[str, Any]] = None


def build_preprocessor(features: list[str]) -> ColumnTransformer:
    """Construct a preprocessing pipeline for numeric and categorical columns."""
    transformers = []
    pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    transformers.append(("numeric", pipeline, features))

    if not transformers:
        raise ValueError("No features provided for preprocessing")

    return ColumnTransformer(transformers=transformers, remainder="drop", sparse_threshold=0.3)


def compute_regression_metrics(y_true: pd.Series, y_pred: np.ndarray) -> dict[str, float]:
    """Compute common regression quality metrics."""
    true_values = y_true.to_numpy(dtype=float)
    mask = np.isfinite(y_pred) & np.isfinite(true_values)
    if not np.any(mask):
        raise ValueError("All predictions are NaN or infinite; cannot compute regression metrics.")

    filtered_true = true_values[mask]
    filtered_pred = y_pred[mask]

    mae = mean_absolute_error(filtered_true, filtered_pred)
    rmse = root_mean_squared_error(filtered_true, filtered_pred)
    r2 = r2_score(filtered_true, filtered_pred)
    denom = np.where(filtered_true == 0, np.nan, np.abs(filtered_true))
    mape = float(np.nanmean(np.abs((filtered_true - filtered_pred) / denom)) * 100)
    return {"mae": float(mae), "rmse": float(rmse), "r2": float(r2), "mape": mape}


def build_model_pipeline(
    estimator,
    features: list[str],
) -> Pipeline:
    """Attach preprocessing to the provided estimator."""
    preprocessor = build_preprocessor(features)
    feature_aligner = FunctionTransformer(
        _align_feature_dataframe,
        kw_args={"feature_names": features},
        validate=False,
    )
    return Pipeline(
        steps=[
            ("align_features", feature_aligner),
            ("preprocessor", preprocessor),
            ("model", estimator),
        ]
    )


def _align_feature_dataframe(X: Any, feature_names: list[str]) -> pd.DataFrame:
    """Ensure prediction input holds the training feature set."""
    if isinstance(X, pd.DataFrame):
        df = X.copy()
    else:
        df = pd.DataFrame(X, columns=feature_names)

    missing = [name for name in feature_names if name not in df.columns]
    for name in missing:
        LOGGER.debug("Adding missing feature '%s' with NaN fill value", name)
        df[name] = np.nan

    return df.reindex(columns=feature_names)


def build_prediction_frame(
    features: pd.DataFrame,
    target: pd.Series,
    predictions: np.ndarray,
) -> pd.DataFrame:
    """Bundle predictions alongside identifiers for reporting."""
    frame = pd.DataFrame(
        {
            "actual_move_count": target.to_numpy(dtype=float),
            "predicted_move_count": predictions,
        },
        index=features.index,
    )
    if "level_id" in features.columns:
        frame.insert(0, "level_id", features["level_id"].to_numpy())
    return frame


def _make_hist_gradient_boosting_estimator(overrides: Optional[dict[str, Any]] = None) -> HistGradientBoostingRegressor:
    params = dict(DEFAULT_HIST_PARAMS)
    if overrides:
        params = {**params, **overrides}
    return HistGradientBoostingRegressor(**params)


def tune_hist_gradient_boosting_optuna(
    train_features: pd.DataFrame,
    train_target: pd.Series,
    validation_features: pd.DataFrame,
    validation_target: pd.Series,
    features: list[str],
    n_trials: int = 50,
    metric: str = "rmse",
) -> tuple[ModelResult, dict[str, Any]]:
    """Run a lightweight Optuna search for histogram gradient boosting."""
    metric = metric.lower()
    if metric not in {"rmse", "mae", "mape", "r2"}:
        raise ValueError(f"Unsupported Optuna metric '{metric}'.")
    direction = "maximize" if metric == "r2" else "minimize"
    trials = max(1, int(n_trials))

    def objective(trial: optuna.Trial) -> float:
        estimator = _make_hist_gradient_boosting_estimator(
            {
               "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.10),
                "max_depth": trial.suggest_int("max_depth", 1, 9),
                "min_samples_leaf": trial.suggest_int("min_samples_leaf", 10, 60),
                "l2_regularization": trial.suggest_float("l2_regularization", 0.0, 0.6),
                "max_iter": trial.suggest_int("max_iter", 50, 450),
            }
        )
        pipeline = build_model_pipeline(estimator, features)
        pipeline.fit(train_features, train_target)
        predictions = pipeline.predict(validation_features)
        return compute_regression_metrics(validation_target, predictions)[metric]

    study = optuna.create_study(direction=direction)
    study.optimize(objective, n_trials=trials)

    best_params = {**DEFAULT_HIST_PARAMS, **study.best_trial.params}
    best_estimator = _make_hist_gradient_boosting_estimator(study.best_trial.params)
    result = train_and_evaluate_model(
        name="hist_gradient_boosting_optuna",
        estimator=best_estimator,
        train_features=train_features,
        train_target=train_target,
        validation_features=validation_features,
        validation_target=validation_target,
        features=features,
        parameters=best_params,
    )
    summary = {"metric": metric, "value": float(study.best_value), "trials": len(study.trials), "parameters": best_params}
    return result, summary


def train_and_evaluate_model(
    name: str,
    estimator,
    train_features: pd.DataFrame,
    train_target: pd.Series,
    validation_features: pd.DataFrame,
    validation_target: pd.Series,
    features: list[str],
    parameters: Optional[dict[str, Any]] = None,
) -> ModelResult:
    """Fit the estimator and collect metrics + predictions."""
    pipeline = build_model_pipeline(estimator, features)
    pipeline.fit(train_features, train_target)
    train_predictions = pipeline.predict(train_features)
    validation_predictions = pipeline.predict(validation_features)
    metrics = {
        "train": compute_regression_metrics(train_target, train_predictions),
        "validation": compute_regression_metrics(validation_target, validation_predictions),
    }
    predictions = {
        "train": build_prediction_frame(train_features, train_target, train_predictions),
        "validation": build_prediction_frame(validation_features, validation_target, validation_predictions),
    }
    return ModelResult(name=name, pipeline=pipeline, metrics=metrics, predictions=predictions, parameters=parameters)


def train_candidate_models(
    train_features: pd.DataFrame,
    train_target: pd.Series,
    validation_features: pd.DataFrame,
    validation_target: pd.Series,
    features: list[str],
) -> list[ModelResult]:
    """Train baseline and default gradient boosting candidates."""
    results: list[ModelResult] = []
    baseline_models = [
        ("dummy_mean", DummyRegressor(strategy="mean"), {"strategy": "mean"}),
        ("ridge", Ridge(alpha=1.0), {"alpha": 1.0}),
    ]
    for name, estimator, params in baseline_models:
        LOGGER.info("Training %s model", name)
        result = train_and_evaluate_model(
            name=name,
            estimator=estimator,
            train_features=train_features,
            train_target=train_target,
            validation_features=validation_features,
            validation_target=validation_target,
            features=features,
            parameters=params,
        )
        results.append(result)

    default_params = dict(DEFAULT_HIST_PARAMS)
    LOGGER.info("Training hist_gradient_boosting_default model with params %s", default_params)
    default_result = train_and_evaluate_model(
        name="hist_gradient_boosting_default",
        estimator=_make_hist_gradient_boosting_estimator(),
        train_features=train_features,
        train_target=train_target,
        validation_features=validation_features,
        validation_target=validation_target,
        features=features,
        parameters=default_params,
    )
    results.append(default_result)

    return results


def select_best_model(results: list[ModelResult], metric: str = "rmse") -> ModelResult:
    if not results:
        raise ValueError("No model results available to select from")
    return min(results, key=lambda res: res.metrics["validation"].get(metric, float("inf")))


def extract_feature_importances(result: ModelResult) -> list[tuple[str, float]]:
    """Return sorted feature importances if the estimator exposes them."""
    try:
        model = result.pipeline.named_steps["model"]
        preprocessor = result.pipeline.named_steps["preprocessor"]
    except KeyError:
        return []

    if not hasattr(model, "feature_importances_"):
        return []

    try:
        feature_names = preprocessor.get_feature_names_out()
    except AttributeError:
        return []

    importances = model.feature_importances_
    if len(feature_names) != len(importances):
        return []

    pairs = sorted(zip(feature_names, importances), key=lambda item: item[1], reverse=True)
    return [(name, float(score)) for name, score in pairs[:20]]
