import os
from typing import Optional

from google.cloud import bigquery

DATASET = os.environ.get("DATASET", "example_dataset")
SOURCE_TABLE = os.environ.get("SOURCE_TABLE", "user_level_success")
TARGET_TABLE = os.environ.get("TARGET_TABLE", "level_try_rate")


def _qualify(table_name: str, dataset: str, project: str) -> str:
    """Return a fully-qualified table id, honoring dataset/table overrides."""
    if table_name.count(".") == 2:
        return table_name
    if table_name.count(".") == 1:
        return f"{project}.{table_name}"
    return f"{project}.{dataset}.{table_name}"


def refresh_level_try_rate(request: Optional[object] = None) -> str:
    """Recompute per-level try rates using all historical user-level attempts."""
    client = bigquery.Client()
    project = client.project

    source = _qualify(SOURCE_TABLE, DATASET, project)
    target = _qualify(TARGET_TABLE, DATASET, project)

    query = f"""
    CREATE OR REPLACE TABLE `{target}` AS
    WITH normalized AS (
        SELECT
            user,
            level,
            eventTime AS event_time,
            LOWER(state) AS state
        FROM `{source}`
    ),
    prev_level_wins AS (
        SELECT DISTINCT
            user,
            level + 1 AS level
        FROM normalized
        WHERE state = 'win'
    ),
    user_level_summary AS (
        SELECT
            user,
            level,
            COUNTIF(state = 'win') AS win_count,
            MIN(IF(state = 'win', event_time, NULL)) AS win_time
        FROM normalized
        GROUP BY user, level
    ),
    eligible_levels AS (
        SELECT
            s.user,
            s.level,
            s.win_time
        FROM user_level_summary s
        LEFT JOIN prev_level_wins p
          ON s.user = p.user
         AND s.level = p.level
        WHERE s.win_count = 1
          AND s.win_time IS NOT NULL
          AND (s.level = 1 OR p.user IS NOT NULL)
    ),
    eligible_fail_attempts AS (
        SELECT
            user,
            level,
            event_time
        FROM (
            SELECT
                n.user,
                n.level,
                n.event_time,
                TIMESTAMP_DIFF(
                    n.event_time,
                    LAG(n.event_time) OVER(PARTITION BY n.user, n.level ORDER BY n.event_time),
                    SECOND
                ) AS prev_diff_seconds,
                TIMESTAMP_DIFF(
                    LEAD(n.event_time) OVER(PARTITION BY n.user, n.level ORDER BY n.event_time),
                    n.event_time,
                    SECOND
                ) AS next_diff_seconds
            FROM normalized n
            JOIN eligible_levels e
              ON n.user = e.user
             AND n.level = e.level
            WHERE n.state = 'fail'
              AND n.event_time <= e.win_time
        )
        WHERE NOT (
            prev_diff_seconds IS NOT NULL AND prev_diff_seconds < 120
            AND next_diff_seconds IS NOT NULL AND next_diff_seconds < 120
        )
    ),
    user_level_try_counts AS (
        SELECT
            user,
            level,
            COUNT(*) AS tries
        FROM (
            SELECT * FROM eligible_fail_attempts
            UNION ALL
            SELECT
                user,
                level,
                win_time AS event_time
            FROM eligible_levels
        )
        GROUP BY user, level
    )
    SELECT
        level,
        AVG(tries) AS try_rate
    FROM user_level_try_counts
    GROUP BY level
    ORDER BY level
    """

    client.query(query).result()
    return f"Recomputed level try rate into {target}"


if __name__ == "__main__":
    print(refresh_level_try_rate())