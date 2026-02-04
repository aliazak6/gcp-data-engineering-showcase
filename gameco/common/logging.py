"""Unified logging bootstrap for GameCo services."""

from __future__ import annotations

import logging
import logging.config
import os
from typing import Any, Mapping

DEFAULT_FORMAT = "%(asctime)s | %(levelname)s | %(name)s | %(message)s"

__all__ = ["configure_logging"]


def _build_config(level: str) -> Mapping[str, Any]:
    return {
        "version": 1,
        "disable_existing_loggers": False,
        "formatters": {
            "standard": {
                "format": DEFAULT_FORMAT,
            },
        },
        "handlers": {
            "stderr": {
                "class": "logging.StreamHandler",
                "formatter": "standard",
                "stream": "ext://sys.stderr",
            },
        },
        "root": {
            "handlers": ["stderr"],
            "level": level,
        },
    }


def configure_logging(level: str | int | None = None) -> None:
    """Install a consistent logging configuration for CLI apps and services."""
    target_level: str
    if isinstance(level, int):
        target_level = logging.getLevelName(level)  # type: ignore[assignment]
    else:
        target_level = (level or os.environ.get("LOG_LEVEL", "INFO")).upper()

    logging.config.dictConfig(_build_config(target_level))
