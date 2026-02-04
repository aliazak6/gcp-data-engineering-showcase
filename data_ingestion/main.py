from google.cloud import storage, bigquery
from google.api_core.exceptions import NotFound
from pathlib import Path
from typing import Optional
import json
import os


# --- NEW CONFIG ---
DATASET = os.environ.get("DATASET", "example_dataset")
TABLE = os.environ.get("TABLE", "user_level_success")
STAGING_TABLE = os.environ.get("STAGING_TABLE", "_staging_user_level_success")
RAW_STAGING_TABLE = os.environ.get("RAW_STAGING_TABLE", "_raw_user_level_success")
PROCESSED_TABLE = os.environ.get("PROCESSED_TABLE", "processed_files")
FORCE_DATE = os.environ.get("FORCE_DATE", "")
BUCKET = os.environ.get("BUCKET", "caseleveltry/case_daily")  # e.g. "caseleveltry/case_daily"

SCHEMA_FILE = Path(__file__).with_name("schema_user_level_success.json")
with SCHEMA_FILE.open() as f:
    _SCHEMA_DEFINITION = json.load(f)

TABLE_SCHEMA = [
    bigquery.SchemaField(field["name"], field["type"], field.get("mode", "NULLABLE"))
    for field in _SCHEMA_DEFINITION
]
RAW_TABLE_SCHEMA = [
    bigquery.SchemaField(field["name"], field["type"], field.get("mode", "NULLABLE"))
    for field in _SCHEMA_DEFINITION
    if field["name"] != "source_file"
]
TABLE_COLUMNS = [field["name"] for field in _SCHEMA_DEFINITION]
RAW_COLUMNS = [name for name in TABLE_COLUMNS if name != "source_file"]
RAW_COLUMNS_SQL = ", ".join(RAW_COLUMNS)
PROCESSED_TABLE_SCHEMA = [
    bigquery.SchemaField("bucket_name", "STRING"),
    bigquery.SchemaField("prefix_root", "STRING"),
    bigquery.SchemaField("file_date", "STRING"),
    bigquery.SchemaField("blob_name", "STRING"),
    bigquery.SchemaField("processed_at", "TIMESTAMP"),
]


def _ensure_tables(bq: bigquery.Client, target_tbl: str, staging_tbl: str, raw_staging_tbl: str, processed_tbl: str):
    def _ensure(table_id: str, schema):
        full_id = table_id if table_id.count(".") == 2 else f"{bq.project}.{table_id}"
        try:
            bq.get_table(full_id)
        except NotFound:
            bq.create_table(bigquery.Table(full_id, schema=schema))

    _ensure(raw_staging_tbl, RAW_TABLE_SCHEMA)
    _ensure(staging_tbl, TABLE_SCHEMA)
    _ensure(target_tbl, TABLE_SCHEMA)
    _ensure(processed_tbl, PROCESSED_TABLE_SCHEMA)


def _extract_partition_date(blob_name: str, prefix_root: str) -> Optional[str]:
    """Return the partition date (YYYY-MM-DD) encoded in prefix_root/<date>/..."""
    prefix = f"{prefix_root}/"
    if not blob_name.startswith(prefix):
        return None
    remainder = blob_name[len(prefix):]
    parts = remainder.split("/", 1)
    if len(parts) < 2 or not parts[0]:
        return None
    return parts[0]


def _get_processed_files(bq: bigquery.Client, processed_tbl: str,
                         bucket_name: str, prefix_root: str) -> dict[str, str]:
    """Return blob -> file_date mapping for blobs already processed under this prefix."""
    q = f"""
    SELECT blob_name, file_date
    FROM {processed_tbl}
    WHERE bucket_name=@b AND prefix_root=@p
    """
    job = bq.query(q, job_config=bigquery.QueryJobConfig(
        query_parameters=[
            bigquery.ScalarQueryParameter("b", "STRING", bucket_name),
            bigquery.ScalarQueryParameter("p", "STRING", prefix_root),
        ]
    ))
    return {row.blob_name: row.file_date for row in job.result()}


def _record_processed(bq: bigquery.Client, processed_tbl: str,
                      bucket_name: str, prefix_root: str, file_date: str, blob_name: str):
    """Log a successfully processed file into processed_files."""
    bq.query(f"""
    INSERT INTO {processed_tbl} (bucket_name, prefix_root, file_date, blob_name, processed_at)
    VALUES (@b, @p, @d, @n, CURRENT_TIMESTAMP())
    """, job_config=bigquery.QueryJobConfig(
        query_parameters=[
            bigquery.ScalarQueryParameter("b", "STRING", bucket_name),
            bigquery.ScalarQueryParameter("p", "STRING", prefix_root),
            bigquery.ScalarQueryParameter("d", "STRING", file_date),
            bigquery.ScalarQueryParameter("n", "STRING", blob_name),
        ]
    )).result()

def _delete_rows_for_files(bq: bigquery.Client, target_tbl: str, source_files: list[str]):
    """Remove rows in target that came from deleted source files."""
    if not source_files:
        return
    q = f"""
    DELETE FROM {target_tbl}
    WHERE source_file IN UNNEST(@files)
    """
    bq.query(
        q,
        job_config=bigquery.QueryJobConfig(
            query_parameters=[bigquery.ArrayQueryParameter("files", "STRING", source_files)]
        ),
    ).result()


def _prune_processed(bq: bigquery.Client, processed_tbl: str,
                     bucket_name: str, prefix_root: str, deleted_files: list[str]):
    """Remove metadata entries for deleted files."""
    if not deleted_files:
        return
    q = f"""
    DELETE FROM `{processed_tbl}`
    WHERE bucket_name=@b AND prefix_root=@p
          AND blob_name IN UNNEST(@names)
    """
    bq.query(
        q,
        job_config=bigquery.QueryJobConfig(
            query_parameters=[
                bigquery.ScalarQueryParameter("b", "STRING", bucket_name),
                bigquery.ScalarQueryParameter("p", "STRING", prefix_root),
                bigquery.ArrayQueryParameter("names", "STRING", deleted_files),
            ]
        ),
    ).result()

def ingest_daily_files(request):
    storage_client = storage.Client()
    bq = bigquery.Client()

    # Split "bucket/prefix_root" from BUCKET env (e.g. "caseleveltry/case_daily")
    bucket_name, prefix_root = BUCKET.split("/", 1)

    # Resolve the date folder automatically, unless overridden for testing
    forced_date = FORCE_DATE.strip() or None
    list_prefix = f"{prefix_root}/"
    scope_description = f"{prefix_root}/{forced_date}/" if forced_date else list_prefix

    # Fully qualified BigQuery table names
    target_tbl = f"{DATASET}.{TABLE}"
    staging_tbl = f"{DATASET}.{STAGING_TABLE}"
    raw_staging_tbl = f"{DATASET}.{RAW_STAGING_TABLE}"
    processed_tbl = f"{DATASET}.{PROCESSED_TABLE}"

    # Ensure target + staging tables exist
    _ensure_tables(bq, target_tbl, staging_tbl, raw_staging_tbl, processed_tbl)

    # Fetch which files were already processed
    processed_blob_map = _get_processed_files(bq, processed_tbl, bucket_name, prefix_root)
    if forced_date:
        processed_blob_names = {name for name, fdate in processed_blob_map.items() if fdate == forced_date}
    else:
        processed_blob_names = set(processed_blob_map.keys())

    candidate_by_name: dict[str, str] = {}
    for blob in storage_client.list_blobs(bucket_name, prefix=list_prefix):
        if not blob.name.endswith(".parquet"):
            continue
        partition_date = _extract_partition_date(blob.name, prefix_root)
        if partition_date is None:
            continue
        if forced_date and partition_date != forced_date:
            continue
        candidate_by_name[blob.name] = partition_date

    current_blob_names = set(candidate_by_name.keys())
    new_files = sorted(
        [(name, candidate_by_name[name]) for name in current_blob_names - processed_blob_names],
        key=lambda item: (item[1], item[0]),
    )

    deleted_files = sorted(list(processed_blob_names - current_blob_names))

    # Handle deletions in one atomic operation
    if deleted_files:
        _delete_rows_for_files(bq, target_tbl, deleted_files)
        _prune_processed(bq, processed_tbl, bucket_name, prefix_root, deleted_files)

    total_rows = 0
    total_files = 0

    for name, partition_date in new_files:
        uri = f"gs://{bucket_name}/{name}"
        load_job = bq.load_table_from_uri(
            uri,
            raw_staging_tbl,
            job_config=bigquery.LoadJobConfig(
                source_format=bigquery.SourceFormat.PARQUET,
                write_disposition=bigquery.WriteDisposition.WRITE_TRUNCATE,
            ),
        )
        load_job.result()

        dedupe_sql = f"""
        CREATE OR REPLACE TABLE `{staging_tbl}` AS
        SELECT {RAW_COLUMNS_SQL}, @source_file AS source_file
        FROM (
            SELECT {RAW_COLUMNS_SQL},
                   ROW_NUMBER() OVER (
                       PARTITION BY eventTime, user, level
                       ORDER BY processTime
                   ) AS _rn
            FROM `{raw_staging_tbl}`
        )
        WHERE _rn = 1
        """
        dedupe_job = bq.query(
            dedupe_sql,
            job_config=bigquery.QueryJobConfig(
                query_parameters=[
                    bigquery.ScalarQueryParameter("source_file", "STRING", name),
                ]
            ),
        )
        dedupe_job.result()

        # --- Merge staging -> target (earliest processTime wins)
        merge_sql = f"""
        MERGE `{target_tbl}` T
        USING `{staging_tbl}` S
        ON T.eventTime = S.eventTime
        AND T.user = S.user
        AND T.level = S.level
        WHEN MATCHED AND S.processTime < T.processTime THEN
        UPDATE SET -- T = S, doesnt work in BigQuery
            user = S.user,
            eventTime = S.eventTime,
            level = S.level,
            state = S.state,
            processTime = S.processTime,
            source_file = S.source_file
        WHEN NOT MATCHED THEN
        INSERT (user, eventTime, level, state, processTime, source_file)
        VALUES (S.user, S.eventTime, S.level, S.state, S.processTime, S.source_file)
        """
        bq.query(merge_sql).result()

        staging_rows = bq.get_table(staging_tbl).num_rows
        total_rows += staging_rows
        # --- Mark file as processed
        _record_processed(bq, processed_tbl, bucket_name, prefix_root, partition_date, name)

        total_files += 1

    parts = []
    if total_files:
        parts.append(f"Ingested {total_files} new file(s)")
    if deleted_files:
        parts.append(f"Pruned data from {len(deleted_files)} deleted file(s)")

    if not parts:
        return f"No changes detected under {scope_description}"

    return f"{' & '.join(parts)} under {scope_description}. (Total rows processed: {total_rows})"
