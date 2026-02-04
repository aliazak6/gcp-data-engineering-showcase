import base64
import json
import logging
import os
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import Response
import google.auth
from google.api_core.exceptions import GoogleAPIError
from googleapiclient.discovery import build
from googleapiclient.errors import HttpError

SHEET_ID = os.environ["SHEET_ID"]

logger = logging.getLogger("sheet_manager")
app = FastAPI(title="Level Move Prediction Sheet Manager")

credentials, _ = google.auth.default(scopes=["https://www.googleapis.com/auth/spreadsheets"])
sheets = build("sheets", "v4", credentials=credentials, cache_discovery=False)


def _add_run_sheet(trigger_number: int) -> None:
    title = f"Run {trigger_number}"
    requests = [
        {
            "addSheet": {
                "properties": {
                    "title": title,
                }
            }
        }
    ]
    try:
        sheets.spreadsheets().batchUpdate(
            spreadsheetId=SHEET_ID,
            body={"requests": requests},
        ).execute()
    except HttpError as err:
        if err.resp.status == 400 and b'already exists' in err.content.lower():
            logger.info("Sheet %s already exists; reusing", title)
        else:
            logger.exception("Failed to add sheet for trigger %s", trigger_number)
            raise HTTPException(status_code=500, detail=err.reason)
    except GoogleAPIError as err:  # pragma: no cover - network call
        logger.exception("Failed to add sheet for trigger %s", trigger_number)
        raise HTTPException(status_code=500, detail=str(err)) from err

    headers = [["LevelID", "TryRate", "Move Count Prediction", "Move Count Rounded"]]
    try:
        sheets.spreadsheets().values().update(
            spreadsheetId=SHEET_ID,
            range=f"{title}!A1:D1",
            valueInputOption="RAW",
            body={"values": headers},
        ).execute()
    except GoogleAPIError as err:  # pragma: no cover
        logger.exception("Failed to seed headers for sheet %s", title)
        raise HTTPException(status_code=500, detail=str(err)) from err


@app.post("/pubsub/push")
async def handle_pubsub(request: Request) -> Response:
    envelope = await request.json()
    if not envelope:
        raise HTTPException(status_code=400, detail="No Pub/Sub message received")

    pubsub_message = envelope.get("message", {})
    if not pubsub_message:
        raise HTTPException(status_code=400, detail="Invalid Pub/Sub message format")

    data = pubsub_message.get("data")
    if not data:
        raise HTTPException(status_code=400, detail="Missing message data")

    payload = json.loads(base64.b64decode(data).decode("utf-8"))
    trigger_number = payload.get("trigger_number")
    if trigger_number is None:
        raise HTTPException(status_code=400, detail="trigger_number missing")

    _add_run_sheet(int(trigger_number))
    # Pub/Sub push expects 204 to acknowledge
    return Response(status_code=204)


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}
