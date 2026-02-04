"""Data access helpers for the level move count pipeline."""

from __future__ import annotations

import pandas as pd
from google.cloud import bigquery

from .config import (
    AGENT_LEVEL_FIELD,
    AGENT_MOVES_FIELD,
    AGENT_TABLE,
    DATASET,
    FEATURE_LEVEL_FIELD,
    FEATURE_SOURCE_COLUMNS,
    FEATURE_TARGET_FIELD,
    TRY_RATE_LEVEL_FIELD,
    TRY_RATE_TABLE,
    TRY_RATE_VALUE_FIELD,
    LEVEL_FEATURE_TABLE,
)

__all__ = [
    "load_agent_features",
    "load_level_features",
    "load_try_rates",
]


def _qualify(table_name: str, dataset: str, project: str) -> str:
    """Return a fully-qualified BigQuery table id."""
    if table_name.count(".") == 2:
        return table_name
    if table_name.count(".") == 1:
        return f"{project}.{table_name}"
    return f"{project}.{dataset}.{table_name}"


def _build_agent_sql(table_id: str) -> str:
    """Aggregate agent runs into per-level statistics."""
    return f"""
    WITH source AS (
        SELECT
            SAFE_CAST({AGENT_LEVEL_FIELD} AS INT64) AS level_id,
            SAFE_CAST({AGENT_MOVES_FIELD} AS FLOAT64) AS agent_moves
        FROM `{table_id}`
    ),
    filtered AS (
        SELECT
            level_id,
            agent_moves
        FROM source
        WHERE level_id IS NOT NULL
          AND agent_moves IS NOT NULL
    ),
    agg AS (
        SELECT
            level_id,
            COUNT(*) AS agent_attempts,
            AVG(agent_moves) AS agent_moves_avg,
            STDDEV_POP(agent_moves) AS agent_moves_std,
            MIN(agent_moves) AS agent_moves_min,
            MAX(agent_moves) AS agent_moves_max,
            APPROX_QUANTILES(agent_moves, 101) AS quantiles
        FROM filtered
        GROUP BY level_id
    )
    SELECT
        level_id,
        agent_attempts,
        agent_moves_avg,
        agent_moves_std,
        agent_moves_min,
        agent_moves_max,
        quantiles[OFFSET(10)] AS agent_moves_p10,
        quantiles[OFFSET(25)] AS agent_moves_p25,
        quantiles[OFFSET(50)] AS agent_moves_p50,
        quantiles[OFFSET(75)] AS agent_moves_p75,
        quantiles[OFFSET(90)] AS agent_moves_p90,
        quantiles[OFFSET(75)] - quantiles[OFFSET(25)] AS agent_moves_iqr
    FROM agg
    ORDER BY level_id
    """


def load_agent_features(client: bigquery.Client, table_name: str | None = None) -> pd.DataFrame:
    """Return aggregated agent statistics keyed by level."""
    target = table_name or AGENT_TABLE
    qualified = _qualify(target, DATASET, client.project)
    query = _build_agent_sql(qualified)
    return client.query(query).to_dataframe()


def load_level_features(client: bigquery.Client, table_name: str | None = None) -> pd.DataFrame:
    """Fetch curated level features and rename the key + target columns."""
    target = table_name or LEVEL_FEATURE_TABLE
    qualified = _qualify(target, DATASET, client.project)
    feature_selects = ",\n        ".join(
        f"SAFE_CAST({column} AS FLOAT64) AS {column}" for column in FEATURE_SOURCE_COLUMNS
    )
    query = f"""
    SELECT
        SAFE_CAST({FEATURE_LEVEL_FIELD} AS INT64) AS level_id,
        SAFE_CAST({FEATURE_TARGET_FIELD} AS FLOAT64) AS actual_move_count,
        {feature_selects}
    FROM `{qualified}`
    """
    return client.query(query).to_dataframe()


def load_try_rates(client: bigquery.Client, table_name: str | None = None) -> pd.DataFrame:
    """Fetch per-level user try rate statistics."""
    target = table_name or TRY_RATE_TABLE
    qualified = _qualify(target, DATASET, client.project)
    query = f"""
    SELECT
        SAFE_CAST({TRY_RATE_LEVEL_FIELD} AS INT64) AS level_id,
        SAFE_CAST({TRY_RATE_VALUE_FIELD} AS FLOAT64) AS try_rate
    FROM `{qualified}`
    """
    return client.query(query).to_dataframe()
