import base64
import json
import logging
import math
from datetime import datetime, timezone
from typing import Any, Iterable

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import Response
from google.api_core.exceptions import GoogleAPIError
from googleapiclient.discovery import build

from gameco.common.config import env_str, load_env_file
from gameco.common.cloud import get_bigquery_client, get_storage_client, google_credentials
from gameco.common.logging import configure_logging

load_env_file()
configure_logging()

LOGGER = logging.getLogger("prediction_worker")

SHEET_ID = env_str("SHEET_ID", required=True)
DATASET = env_str("DATASET", "example_dataset")
LEVEL_INPUT_TABLE = env_str("LEVEL_INPUT_TABLE", f"{DATASET}.level_input_external")
RESULT_TABLE = env_str("RESULT_TABLE", f"{DATASET}.ai_predict_result")
MODEL_URI_OVERRIDE = (env_str("MODEL_URI", "") or "").strip()
MODEL_GCS_BUCKET = (env_str("MODEL_GCS_BUCKET", "level-move-artifacts") or "").strip()
MODEL_GCS_PREFIX = (env_str("MODEL_GCS_PREFIX", "prod/models") or "").strip().strip("/")

app = FastAPI(title="Level Move Prediction Worker")

SCOPES = [
    "https://www.googleapis.com/auth/spreadsheets",
    "https://www.googleapis.com/auth/drive.readonly",
    "https://www.googleapis.com/auth/cloud-platform",
]

credentials, _ = google_credentials(SCOPES)
sheets = build("sheets", "v4", credentials=credentials, cache_discovery=False)
bq_client = get_bigquery_client(credentials=credentials)
storage_client = get_storage_client(credentials=credentials)

model_cache: Any = None
resolved_model_uri: str | None = None


def _get_level_features(level_ids: Iterable[int]) -> "pd.DataFrame": # noqa: F821
    import pandas as pd # noqa: F401
    from level_move_count.data_io import load_level_features

    df = load_level_features(bq_client)
    ids = set(level_ids)
    if ids:
        df = df[df["level_id"].isin(ids)]
    return df.reset_index(drop=True)


def _get_agent_features(level_ids: Iterable[int]) -> "pd.DataFrame": # noqa: F821
    import pandas as pd # noqa: F401
    from level_move_count.data_io import load_agent_features

    df = load_agent_features(bq_client)
    ids = set(level_ids)
    if ids:
        df = df[df["level_id"].isin(ids)]
    return df.reset_index(drop=True)


def _prepare_feature_frame(rows: list[dict[str, Any]]) -> "pd.DataFrame": # noqa: F821
    import pandas as pd
    from level_move_count.features import engineer_features
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows)
    required_cols = {"level_id", "try_rate"}
    missing_cols = required_cols - set(df.columns)
    if missing_cols:
        raise ValueError(f"Input data is missing required columns: {missing_cols}")
    
    df = df.copy()
    df["level_id"] = pd.to_numeric(df["level_id"], errors="coerce").astype("Int64")
    df = df.dropna(subset=["level_id"])

    df["try_rate"] = pd.to_numeric(df["try_rate"], errors="coerce")
    
    level_ids = df["level_id"].astype(int).unique().tolist()
    level_features = _get_level_features(level_ids)
    agent_features = _get_agent_features(level_ids)

    merged = df.merge(level_features, on="level_id", how="left", suffixes=("", "_level"))\
        .merge(agent_features, on="level_id", how="left", suffixes=("", "_agent"))
    
    features = engineer_features(merged)
    return features.drop(columns=["actual_move_count"], errors="ignore")


def _resolve_model_uri() -> str:
    global resolved_model_uri
    if resolved_model_uri:
        return resolved_model_uri

    if MODEL_URI_OVERRIDE:
        resolved_model_uri = MODEL_URI_OVERRIDE
        LOGGER.info("Using MODEL_URI override: %s", resolved_model_uri)
        return resolved_model_uri

    if not MODEL_GCS_BUCKET:
        raise RuntimeError(
            "MODEL_URI is unset and MODEL_GCS_BUCKET was not provided. "
            "Configure at least one of these variables so the worker can locate the model artifact."
        )

    prefix = MODEL_GCS_PREFIX
    list_prefix = f"{prefix}/" if prefix else ""
    LOGGER.info("Searching bucket %s for latest model under prefix '%s'", MODEL_GCS_BUCKET, list_prefix)
    blobs = storage_client.list_blobs(MODEL_GCS_BUCKET, prefix=list_prefix)
    candidates: list[str] = [
        blob.name
        for blob in blobs
        if blob.name.endswith(".joblib") and (not prefix or blob.name.startswith(list_prefix))
    ]
    if not candidates:
        raise RuntimeError(
            f"No model artifacts found in gs://{MODEL_GCS_BUCKET}/{list_prefix}. "
            "Ensure training has uploaded a model artifact."
        )

    latest = max(candidates)
    resolved_model_uri = f"gs://{MODEL_GCS_BUCKET}/{latest}"
    LOGGER.info("Resolved model artifact: %s", resolved_model_uri)
    return resolved_model_uri


def _load_model() -> Any:
    global model_cache
    if model_cache is not None:
        return model_cache

    model_uri = _resolve_model_uri()

    local_path = "/tmp/model.joblib"
    if model_uri.startswith("gs://"):
        bucket_name, blob_path = model_uri[5:].split("/", 1)
        storage_client.bucket(bucket_name).blob(blob_path).download_to_filename(local_path)
    else:
        local_path = model_uri

    import joblib

    loaded = joblib.load(local_path)
    if isinstance(loaded, dict) and "model" in loaded:
        model_cache = loaded["model"]
    else:
        model_cache = loaded

    return model_cache


def _decode_message(body: dict[str, Any]) -> dict[str, Any]:
    message = body.get("message")
    if not message or "data" not in message:
        raise HTTPException(status_code=400, detail="Invalid Pub/Sub message")

    data = base64.b64decode(message["data"]).decode("utf-8")
    payload = json.loads(data)
    return payload


def _fetch_level_inputs(trigger_number: int) -> list[dict[str, Any]]:
    LOGGER.info("Fetching level inputs for trigger %s", trigger_number)
    query = f"""
        SELECT level_id, try_rate
        FROM `{LEVEL_INPUT_TABLE}`
    """
    job = bq_client.query(query).result()
    return [dict(row) for row in job]


def _predict_move_counts(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if not rows:
        return []
    model = _load_model()

    import pandas as pd

    feature_frame = _prepare_feature_frame(rows)
    if feature_frame.empty:
        return []

    predictions = model.predict(feature_frame)
    result = feature_frame.copy()
    result["prediction"] = predictions

    # Retain only relevant columns for downstream sinks.
    keep_cols = [col for col in ["level_id", "try_rate", "prediction"] if col in result.columns]
    result = result[keep_cols]
    # Ensure plain Python types for serialization.
    return pd.DataFrame(result).to_dict(orient="records")


def _clean_value(value: Any) -> Any:
    if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
        return None
    return value


def _round_int(value: Any) -> Any:
    if isinstance(value, float) and math.isfinite(value):
        return round(value)
    return None


def _round_two_decimals(value: Any) -> Any:
    if isinstance(value, float) and math.isfinite(value):
        return round(value, 2)
    return None


def _ensure_run_sheet(title: str) -> None:
    metadata = sheets.spreadsheets().get(spreadsheetId=SHEET_ID).execute()
    sheets_meta = metadata.get("sheets", [])
    if any((sheet.get("properties") or {}).get("title") == title for sheet in sheets_meta):
        return
    LOGGER.info("Creating sheet '%s' in spreadsheet %s", title, SHEET_ID)
    sheets.spreadsheets().batchUpdate(
        spreadsheetId=SHEET_ID,
        body={
            "requests": [
                {
                    "addSheet": {
                        "properties": {
                            "title": title,
                        }
                    }
                }
            ]
        },
    ).execute()
    header_values = [["Level", "Try Rate", "Move Count Prediction", "Move Count Rounded"]]
    sheets.spreadsheets().values().update(
        spreadsheetId=SHEET_ID,
        range=f"{title}!A1:D1",
        valueInputOption="RAW",
        body={"values": header_values},
    ).execute()


def _write_results_to_sheet(trigger_number: int, predictions: list[dict[str, Any]]) -> None:
    LOGGER.info("Writing predictions to sheet for trigger %s", trigger_number)
    title = f"Run {trigger_number}"
    _ensure_run_sheet(title)
    values = [
        [
            _clean_value(row.get("level_id")),
            _clean_value(row.get("try_rate")),
            _clean_value(_round_two_decimals(row.get("prediction"))),
            _clean_value(_round_int(row.get("prediction"))),
        ]
        for row in predictions
    ]
    sheets.spreadsheets().values().update(
        spreadsheetId=SHEET_ID,
        range=f"{title}!A2:D",
        valueInputOption="RAW",
        body={"values": values},
    ).execute()
    
    sheets.spreadsheets().values().update(
        spreadsheetId=SHEET_ID,
        range="Control!B3",
        valueInputOption="RAW",
        body={"values": [[f'Prediction {trigger_number} completed successfully']]},
    ).execute()


def _write_results_to_bigquery(trigger_number: int, predictions: list[dict[str, Any]]) -> None:
    if not predictions:
        return
    LOGGER.info("Writing predictions to BigQuery table %s", RESULT_TABLE)
    created_at = datetime.now(timezone.utc).isoformat()
    sanitized = []
    for row in predictions:
        sanitized.append(
            {
                "trigger_number": trigger_number,
                "level_id": _clean_value(row.get("level_id")),
                "try_rate": _clean_value(row.get("try_rate")),
                "prediction": _clean_value(row.get("prediction")),
                "created_at": created_at,
            }
        )
    errors = bq_client.insert_rows_json(RESULT_TABLE, sanitized)
    if errors:
        raise RuntimeError(f"Failed to insert predictions: {errors}")


@app.post("/pubsub/push")
async def handle_pubsub(request: Request) -> Response:
    try:
        body = await request.json()
    except json.JSONDecodeError as exc:
        raise HTTPException(status_code=400, detail=f"Invalid JSON: {exc}") from exc

    payload = _decode_message(body)
    trigger_number = payload.get("trigger_number")
    if trigger_number is None:
        raise HTTPException(status_code=400, detail="trigger_number missing in payload")

    try:
        trigger_number_int = int(trigger_number)
        inputs = _fetch_level_inputs(trigger_number_int)
        predictions = _predict_move_counts(inputs)
        _write_results_to_sheet(trigger_number_int, predictions)
        _write_results_to_bigquery(trigger_number_int, predictions)
    except GoogleAPIError as err:
        LOGGER.exception("Prediction workflow failed")
        raise HTTPException(status_code=500, detail=str(err)) from err

    return Response(status_code=204)


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}
