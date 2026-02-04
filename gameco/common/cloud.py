"""Google Cloud helpers shared across GameCo services."""

from __future__ import annotations

from functools import lru_cache
from typing import Sequence, Tuple

import google.auth
from google.auth.credentials import Credentials
from google.cloud import bigquery, storage

__all__ = ["get_bigquery_client", "get_storage_client", "google_credentials"]


def _normalize_scopes(scopes: Sequence[str] | None) -> Tuple[str, ...]:
    if not scopes:
        return tuple()
    return tuple(sorted(scopes))


@lru_cache(maxsize=4)
def _cached_credentials(scope_key: Tuple[str, ...]) -> tuple[Credentials, str | None]:
    credentials, project = google.auth.default(scopes=list(scope_key) or None)
    return credentials, project


def google_credentials(scopes: Sequence[str] | None = None) -> tuple[Credentials, str | None]:
    """Return application default credentials and the inferred project id."""
    scope_key = _normalize_scopes(scopes)
    return _cached_credentials(scope_key)


def get_bigquery_client(
    *,
    project: str | None = None,
    credentials: Credentials | None = None,
    scopes: Sequence[str] | None = None,
) -> bigquery.Client:
    """Construct a BigQuery client, reusing application default credentials."""
    if credentials is None:
        credentials, default_project = google_credentials(scopes)
        project = project or default_project
    return bigquery.Client(project=project, credentials=credentials)


def get_storage_client(
    *,
    project: str | None = None,
    credentials: Credentials | None = None,
    scopes: Sequence[str] | None = None,
) -> storage.Client:
    """Construct a Cloud Storage client, reusing application default credentials."""
    if credentials is None:
        credentials, default_project = google_credentials(scopes)
        project = project or default_project
    return storage.Client(project=project, credentials=credentials)
