"""Artifact persistence and reporting helpers."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib

from .modeling import ModelResult, extract_feature_importances

__all__ = [
    "persist_model_artifact",
    "generate_training_report",
]


def persist_model_artifact(result: ModelResult, path: Path) -> Path:
    """Serialize the best-performing pipeline to disk along with metadata."""
    path = path.resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model": result.pipeline,
        "metadata": {
            "name": result.name,
            "metrics": result.metrics,
            "parameters": result.parameters,
            "saved_at": datetime.now(timezone.utc).isoformat() + "Z",
        },
    }
    joblib.dump(payload, path)
    return path


def generate_training_report(
    best_result: ModelResult,
    results: list[ModelResult],
    dataset_summary: dict[str, int],
    artifact_path: Path,
    training_mode: str = "default",
    report_path: Path | None = None,
    optuna_summary: dict[str, Any] | None = None,
) -> Path:
    """Write a JSON training report for documentation and review."""
    if report_path is None:
        raise ValueError("report_path must be provided")

    report_path = report_path.resolve()
    report_path.parent.mkdir(parents=True, exist_ok=True)

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat() + "Z",
        "dataset": dataset_summary,
        "training": {
            "mode": training_mode,
        },
        "best_model": {
            "name": best_result.name,
            "artifact_path": str(artifact_path),
            "metrics": best_result.metrics,
            "parameters": best_result.parameters,
            "top_features": extract_feature_importances(best_result),
        },
        "candidate_models": [
            {
                "name": result.name,
                "metrics": result.metrics,
                "parameters": result.parameters,
                "top_features": extract_feature_importances(result),
            }
            for result in results
        ],
    }
    if optuna_summary is not None:
        report["training"]["optuna"] = optuna_summary

    with report_path.open("w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)

    return report_path
