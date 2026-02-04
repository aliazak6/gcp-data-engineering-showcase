"""End-to-end training orchestration for level move count prediction."""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import pandas as pd
from google.cloud import bigquery

from gameco.common.cloud import get_bigquery_client, get_storage_client

from .config import (
    HOLDOUT_FRACTION,
    LEVEL_MOVE_ARTIFACT_BUCKET,
    LEVEL_MOVE_ARTIFACT_PREFIX,
    MIN_VALIDATION_SIZE,
    MODEL_ARTIFACT_PATH,
    OPTUNA_METRIC,
    OPTUNA_TRIALS,
    REPORT_ARTIFACT_PATH,
    TRAINING_MODE,
)
from .data_io import load_agent_features, load_level_features, load_try_rates
from .features import (
    build_training_dataset,
    chronological_train_validation_split,
    split_features_and_target,
)
from .modeling import (
    ModelResult,
    select_best_model,
    train_candidate_models,
    tune_hist_gradient_boosting_optuna,
)
from .reporting import generate_training_report, persist_model_artifact

LOGGER = logging.getLogger(__name__)

storage_client = get_storage_client()

__all__ = ["run_training_pipeline", "create_bigquery_client"]


def create_bigquery_client() -> bigquery.Client:
    """Factory helper so tests can patch BigQuery client creation."""
    return get_bigquery_client()


def _validate_artifact_bucket() -> str:
    if not LEVEL_MOVE_ARTIFACT_BUCKET:
        raise RuntimeError("LEVEL_MOVE_ARTIFACT_BUCKET environment variable must be set.")
    return LEVEL_MOVE_ARTIFACT_BUCKET


def _load_dataset(client: bigquery.Client) -> pd.DataFrame:
    """Fetch raw sources and produce an engineered dataset."""
    level_features = load_level_features(client)
    agent_features = load_agent_features(client)
    try_rates = load_try_rates(client)
    dataset = build_training_dataset(level_features, agent_features, try_rates)
    LOGGER.info("Prepared dataset with %d rows and %d columns", len(dataset), len(dataset.columns))
    return dataset


def _train_models(
    train_features: pd.DataFrame,
    train_target: pd.Series,
    validation_features: pd.DataFrame,
    validation_target: pd.Series,
    features: list[str],
    use_optuna: bool,
) -> tuple[list[ModelResult], Optional[dict[str, Any]]]:
    results = train_candidate_models(
        train_features=train_features,
        train_target=train_target,
        validation_features=validation_features,
        validation_target=validation_target,
        features=features,
    )
    optuna_summary: Optional[dict[str, Any]] = None
    if use_optuna:
        optuna_result, optuna_summary = tune_hist_gradient_boosting_optuna(
            train_features=train_features,
            train_target=train_target,
            validation_features=validation_features,
            validation_target=validation_target,
            features=features,
            n_trials=OPTUNA_TRIALS,
            metric=OPTUNA_METRIC,
        )
        results.append(optuna_result)
    for result in results:
        LOGGER.info("%s validation metrics: %s", result.name, result.metrics["validation"])
    return results, optuna_summary


def _format_metric_tag(metrics: dict[str, Any], key: str = "rmse") -> str:
    value = metrics.get(key)
    if value is None:
        return f"{key}_unknown"
    return f"{key}_{value:.4f}".replace(".", "_")


def _build_object_name(kind: str, timestamp: str, metric_tag: str, suffix: str) -> str:
    segments = [LEVEL_MOVE_ARTIFACT_PREFIX] if LEVEL_MOVE_ARTIFACT_PREFIX else []
    segments.extend([kind, f"{timestamp}_{metric_tag}_{suffix}"])
    return "/".join(segments)


def _upload_artifact(local_path: Path, object_name: str) -> str:
    bucket_name = _validate_artifact_bucket()
    blob = storage_client.bucket(bucket_name).blob(object_name)
    blob.upload_from_filename(str(local_path))
    return f"gs://{bucket_name}/{object_name}"


def run_training_pipeline(
    client: Optional[bigquery.Client] = None,
    use_optuna: Optional[bool] = None,
) -> dict[str, Any]:
    """Run the full training workflow and return a structured summary."""
    client = client or create_bigquery_client()
    _validate_artifact_bucket()
    dataset = _load_dataset(client)

    train_df, validation_df = chronological_train_validation_split(
        dataset,
        holdout_fraction=HOLDOUT_FRACTION,
        min_validation_size=MIN_VALIDATION_SIZE,
    )
    LOGGER.info("Split dataset into %d training and %d validation rows", len(train_df), len(validation_df))

    train_features, train_target = split_features_and_target(train_df)
    validation_features, validation_target = split_features_and_target(validation_df)

    features = train_features.columns.tolist()
    LOGGER.info("Detected %d features", len(features))

    if use_optuna is None:
        use_optuna = TRAINING_MODE not in ("baseline", "none")

    model_results, optuna_summary = _train_models(
        train_features=train_features,
        train_target=train_target,
        validation_features=validation_features,
        validation_target=validation_target,
        features=features,
        use_optuna=use_optuna,
    )

    best_result = select_best_model(model_results)
    artifact_path = persist_model_artifact(best_result, MODEL_ARTIFACT_PATH)
    LOGGER.info("Persisted best model '%s' to %s", best_result.name, artifact_path)

    validation_metrics = best_result.metrics.get("validation", {})
    metric_tag = _format_metric_tag(validation_metrics, "rmse")
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")

    model_object = _build_object_name("models", timestamp, metric_tag, "model.joblib")
    artifact_gcs_uri = _upload_artifact(artifact_path, model_object)
    LOGGER.info("Uploaded best model artifact to %s", artifact_gcs_uri)

    dataset_summary = {
        "total_rows": len(dataset),
        "train_rows": len(train_df),
        "validation_rows": len(validation_df),
    }

    effective_mode = "optuna" if use_optuna else "baseline"

    report_path = generate_training_report(
        best_result=best_result,
        results=model_results,
        dataset_summary=dataset_summary,
        artifact_path=artifact_path,
        training_mode=effective_mode,
        report_path=REPORT_ARTIFACT_PATH,
        optuna_summary=optuna_summary,
    )
    LOGGER.info("Wrote training report to %s", report_path)

    report_object = _build_object_name("reports", timestamp, metric_tag, "report.json")
    report_gcs_uri = _upload_artifact(report_path, report_object)
    LOGGER.info("Uploaded training report to %s", report_gcs_uri)

    training_details = {
        "requested_mode": TRAINING_MODE,
        "effective_mode": effective_mode,
        "use_optuna": use_optuna,
    }
    if optuna_summary is not None:
        training_details["optuna"] = optuna_summary

    summary = {
        "best_model": {
            "name": best_result.name,
            "artifact_path": str(artifact_path),
            "validation_metrics": validation_metrics,
            "gcs_uri": artifact_gcs_uri,
        },
        "dataset": dataset_summary,
        "report_path": str(report_path),
        "report_gcs_uri": report_gcs_uri,
        "training": training_details,
    }
    return summary
