"""Feature assembly and transformation utilities."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .config import HOLDOUT_FRACTION, MIN_VALIDATION_SIZE

__all__ = [
    "assemble_feature_table",
    "engineer_features",
    "build_training_dataset",
    "chronological_train_validation_split",
    "split_features_and_target",
]


def assemble_feature_table(
    level_features: pd.DataFrame,
    agent_features: pd.DataFrame,
    try_rates: pd.DataFrame,
) -> pd.DataFrame:
    """Merge all feature sources on level_id."""
    df = level_features.merge(agent_features, on="level_id", how="left")
    df = df.merge(try_rates, on="level_id", how="left")
    df = df.sort_values("level_id").reset_index(drop=True)
    return df


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Derive extra model features from the merged dataset."""
    engineered = df.copy()

    if "agent_attempts" in engineered.columns:
        engineered["agent_attempts_log1p"] = np.log1p(engineered["agent_attempts"].fillna(0.0))

    if "agent_moves_avg" in engineered.columns:
        avg = engineered["agent_moves_avg"].replace({0.0: np.nan})
        engineered["agent_moves_avg_log1p"] = np.log1p(engineered["agent_moves_avg"].clip(lower=0.0))
        if "agent_moves_std" in engineered.columns:
            engineered["agent_moves_cv"] = engineered["agent_moves_std"] / avg
        max_moves = engineered.get("agent_moves_max")
        min_moves = engineered.get("agent_moves_min")
        if max_moves is not None and min_moves is not None:
            engineered["agent_moves_range"] = max_moves - min_moves
            engineered["agent_moves_spread_ratio"] = engineered["agent_moves_range"] / avg

    if "agent_moves_p90" in engineered.columns and "agent_moves_p10" in engineered.columns:
        engineered["agent_moves_p90_p10_ratio"] = engineered["agent_moves_p90"] / engineered["agent_moves_p10"].replace(
            {0.0: np.nan}
        )

    if "agent_moves_p75" in engineered.columns and "agent_moves_p25" in engineered.columns:
        engineered["agent_moves_p75_p25_gap"] = engineered["agent_moves_p75"] - engineered["agent_moves_p25"]

    if "agent_moves_std" in engineered.columns and "agent_moves_avg" in engineered.columns:
        if "agent_moves_range" in engineered.columns:
            engineered["agent_moves_std_over_range"] = engineered["agent_moves_std"] / engineered[
                "agent_moves_range"
            ].replace({0.0: np.nan})

    if "try_rate" in engineered.columns:
        tr = engineered["try_rate"].clip(lower=0.0)
        engineered["try_rate_log1p"] = np.log1p(tr)
        engineered["try_rate_squared"] = np.square(tr)

        avg = engineered.get("agent_moves_avg")
        if avg is not None:
            safe_avg = avg.replace({0.0: np.nan})
            engineered["try_rate_over_agent_moves_avg"] = tr / safe_avg
            engineered["try_rate_times_agent_moves_avg"] = tr * safe_avg

        if "agent_attempts" in engineered.columns:
            attempts = engineered["agent_attempts"].replace({0.0: np.nan})
            engineered["try_rate_over_agent_attempts"] = tr / attempts

    for column in engineered.columns:
        if pd.api.types.is_datetime64_any_dtype(engineered[column]):
            engineered[column] = engineered[column].view("int64")

    return engineered


def build_training_dataset(
    level_features: pd.DataFrame,
    agent_features: pd.DataFrame,
    try_rates: pd.DataFrame,
) -> pd.DataFrame:
    """Combine raw feature sources and engineer model-ready features."""
    merged = assemble_feature_table(level_features, agent_features, try_rates)
    dataset = engineer_features(merged)
    dataset = dataset.dropna(subset=["actual_move_count"]).reset_index(drop=True)
    return dataset


def chronological_train_validation_split(
    df: pd.DataFrame,
    holdout_fraction: float = HOLDOUT_FRACTION,
    min_validation_size: int = MIN_VALIDATION_SIZE,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Reserve the newest levels as validation set to mimic future-level performance."""
    if "level_id" not in df.columns:
        raise ValueError("level_id column is required for chronological split")

    ordered = df.sort_values("level_id").reset_index(drop=True)
    n_rows = len(ordered)
    if n_rows < 2:
        raise ValueError("Need at least 2 samples to split the dataset")

    holdout_size = max(int(n_rows * holdout_fraction), min_validation_size, 1)
    if holdout_size >= n_rows:
        holdout_size = max(1, n_rows // 5)
    train = ordered.iloc[:-holdout_size].reset_index(drop=True)
    validation = ordered.iloc[-holdout_size:].reset_index(drop=True)
    return train, validation


def split_features_and_target(
    df: pd.DataFrame,
    target_column: str = "actual_move_count",
) -> tuple[pd.DataFrame, pd.Series]:
    """Separate feature matrix and prediction target."""
    if target_column not in df.columns:
        raise ValueError(f"Target column '{target_column}' not present in dataset")
    features = df.drop(columns=[target_column])
    target = df[target_column].astype(float)
    return features, target       
