import json
import logging
import os
from fastapi import FastAPI, HTTPException, Header
from typing import Optional
from google.api_core.exceptions import GoogleAPIError
from google.cloud import pubsub_v1
from googleapiclient.discovery import build

SHEET_ID = os.environ["SHEET_ID"]
TOPIC = os.environ["TOPIC"]
SECRET_TOKEN = os.environ.get("SECRET_TOKEN", "")

app = FastAPI(title="Prediction Trigger Service")
publisher = pubsub_v1.PublisherClient()
sheets = build("sheets", "v4")

@app.post("/trigger")
async def trigger(payload: dict, x_secret_token: Optional[str] = Header(None)) -> dict:
    # Verify secret token if configured
    if SECRET_TOKEN and x_secret_token != SECRET_TOKEN:
        raise HTTPException(status_code=401, detail="Invalid or missing secret token")
    
    trigger_number = payload.get("trigger_number")
    if trigger_number is None:
        raise HTTPException(status_code=400, detail="trigger_number required")

    try:
        publisher.publish(
            TOPIC,
            json.dumps(payload).encode("utf-8"),
            trigger_number=str(trigger_number),
        )
        return {"status": "queued"}
    except GoogleAPIError as err:
        logging.exception("Pub/Sub publish failed")
        raise HTTPException(status_code=500, detail=str(err))
