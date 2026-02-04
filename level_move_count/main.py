from __future__ import annotations

import json
import logging
import os

from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse

from gameco.common.config import load_env_file
from gameco.common.logging import configure_logging

load_env_file()
configure_logging()

try:  # pragma: no cover - allow running as a script or module
    from .pipeline import run_training_pipeline
except ImportError:  # pragma: no cover
    from level_move_count.pipeline import run_training_pipeline

LOGGER = logging.getLogger(__name__)


def main() -> None:
    summary = run_training_pipeline()
    print(json.dumps(summary, indent=2))


app = FastAPI()


@app.get("/")
def root() -> dict[str, str | list[str]]:
    return {"status": "ok", "message": "Level Move Count API", "endpoints": ["/health", "/train"]}


@app.get("/health")
def healthcheck() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/train")
def train() -> JSONResponse:
    try:
        summary = run_training_pipeline()
        return JSONResponse(summary)
    except Exception as exc:
        LOGGER.exception("Training failed")
        raise HTTPException(status_code=500, detail=str(exc)) from exc


if __name__ == "__main__":
    main()
