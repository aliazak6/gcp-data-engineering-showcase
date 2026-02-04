"""Environment configuration helpers shared across services."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Callable

__all__ = [
    "MissingEnvironmentVariable",
    "env_bool",
    "env_float",
    "env_int",
    "env_str",
    "load_env_file",
]


class MissingEnvironmentVariable(RuntimeError):
    """Raised when a required environment variable is missing."""


def _read_env(
    name: str,
    default: Any,
    *,
    required: bool,
    transform: Callable[[str], Any],
) -> Any:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        if required:
            raise MissingEnvironmentVariable(f"Environment variable '{name}' is required.")
        return default
    try:
        return transform(raw.strip())
    except Exception as exc: 
        raise RuntimeError(f"Failed to parse environment variable '{name}': {exc}") from exc


def env_str(name: str, default: str | None = None, *, required: bool = False) -> str | None:
    """Fetch an environment variable as a trimmed string."""
    return _read_env(name, default, required=required, transform=lambda value: value)


def env_int(name: str, default: int | None = None, *, required: bool = False) -> int | None:
    """Fetch an environment variable coerced to an integer."""
    return _read_env(name, default, required=required, transform=int)


def env_float(name: str, default: float | None = None, *, required: bool = False) -> float | None:
    """Fetch an environment variable coerced to a float."""
    return _read_env(name, default, required=required, transform=float)


def env_bool(name: str, default: bool | None = None, *, required: bool = False) -> bool | None:
    """Fetch an environment variable coerced to a boolean."""
    truthy = {"1", "true", "t", "yes", "y", "on"}
    falsy = {"0", "false", "f", "no", "n", "off"}

    def _to_bool(value: str) -> bool:
        lowered = value.lower()
        if lowered in truthy:
            return True
        if lowered in falsy:
            return False
        raise ValueError(f"Cannot parse '{value}' into a boolean")

    return _read_env(name, default, required=required, transform=_to_bool)


def load_env_file(path: str | Path = ".env", *, override: bool = False) -> dict[str, str]:
    """Load key/value pairs from a .env-style file into the environment."""
    env_path = Path(path)
    if not env_path.exists():
        return {}

    loaded: dict[str, str] = {}
    for raw_line in env_path.read_text().splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if not key:
            continue
        loaded[key] = value
        if override or key not in os.environ:
            os.environ[key] = value
    return loaded
