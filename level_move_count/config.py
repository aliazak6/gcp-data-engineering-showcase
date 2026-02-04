"""Configuration values for the level move count training pipeline."""

from pathlib import Path

from gameco.common.config import env_float, env_int, env_str

# BigQuery source configuration (override with environment variables as needed).
DATASET = env_str("DATASET", "example_dataset")
AGENT_TABLE = env_str("AGENT_TABLE", "example_dataset.ai.agent_level_try")
LEVEL_FEATURE_TABLE = env_str("LEVEL_FEATURE_TABLE", "example_dataset.level.feature")
TRY_RATE_TABLE = env_str("TRY_RATE_TABLE", "example_dataset.level_try_rate")

AGENT_LEVEL_FIELD = "level"
AGENT_MOVES_FIELD = "ai_moves_to_win"
FEATURE_LEVEL_FIELD = "level"
FEATURE_TARGET_FIELD = "moves"
FEATURE_SOURCE_COLUMNS = ["feature1", "feature2", "feature3", "feature4", "feature5", "feature6"]
TRY_RATE_LEVEL_FIELD = "level"
TRY_RATE_VALUE_FIELD = "try_rate"

HOLDOUT_FRACTION = float(env_float("HOLDOUT_FRACTION", 0.2))
MIN_VALIDATION_SIZE = int(env_int("MIN_VALIDATION_SIZE", 120))

MODEL_ARTIFACT_PATH = Path(env_str("MODEL_ARTIFACT_PATH", "artifacts/level_move_count_model.joblib"))
REPORT_ARTIFACT_PATH = Path(env_str("REPORT_ARTIFACT_PATH", "artifacts/level_move_count_report.json"))
_bucket = env_str("LEVEL_MOVE_ARTIFACT_BUCKET", "level-move-artifacts")
LEVEL_MOVE_ARTIFACT_BUCKET = (_bucket.strip() or None) if _bucket is not None else None
_prefix = env_str("LEVEL_MOVE_ARTIFACT_PREFIX", "prod")
LEVEL_MOVE_ARTIFACT_PREFIX = (_prefix or "").strip().rstrip("/")

TRAINING_MODE = (env_str("TRAINING_MODE", "optuna") or "optuna").strip().lower()
OPTUNA_TRIALS = int(env_int("OPTUNA_TRIALS", 50))
OPTUNA_METRIC = (env_str("OPTUNA_METRIC", "rmse") or "rmse").strip().lower()

DEFAULT_HIST_PARAMS = {
    "max_depth": 6,
    "max_iter": 400,
    "learning_rate": 0.08,
    "min_samples_leaf": 15,
    "l2_regularization": 0.1,
    "random_state": 42,
}

__all__ = [
    "DATASET",
    "AGENT_TABLE",
    "LEVEL_FEATURE_TABLE",
    "TRY_RATE_TABLE",
    "AGENT_LEVEL_FIELD",
    "AGENT_MOVES_FIELD",
    "FEATURE_LEVEL_FIELD",
    "FEATURE_TARGET_FIELD",
    "FEATURE_SOURCE_COLUMNS",
    "TRY_RATE_LEVEL_FIELD",
    "TRY_RATE_VALUE_FIELD",
    "HOLDOUT_FRACTION",
    "MIN_VALIDATION_SIZE",
    "MODEL_ARTIFACT_PATH",
    "REPORT_ARTIFACT_PATH",
    "LEVEL_MOVE_ARTIFACT_BUCKET",
    "LEVEL_MOVE_ARTIFACT_PREFIX",
    "TRAINING_MODE",
    "OPTUNA_TRIALS",
    "OPTUNA_METRIC",
    "DEFAULT_HIST_PARAMS",
]
