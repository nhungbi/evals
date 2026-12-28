"""Minimal GitHub GraphQL client, standard library only."""

import json
import logging
import os
import subprocess
import time
import urllib.error
import urllib.request
from typing import Any

logger = logging.getLogger(__name__)

GRAPHQL_URL = "https://api.github.com/graphql"
_RETRY_STATUSES = {429, 502, 503, 504}
"""Also retried: a 403 with ``Retry-After``, GitHub's secondary rate limit."""


class GitHubError(RuntimeError):
    """A GitHub request failed or returned errors."""


def default_token() -> str:
    """Read a token from ``GITHUB_TOKEN`` or ``GH_TOKEN``, else from the GitHub CLI."""
    for var in ("GITHUB_TOKEN", "GH_TOKEN"):
        if token := os.environ.get(var):
            return token
    try:
        result = subprocess.run(["gh", "auth", "token"], capture_output=True, text=True, check=True)
    except (FileNotFoundError, subprocess.CalledProcessError) as e:
        raise GitHubError("no GitHub token: set GITHUB_TOKEN or sign in with `gh auth login`") from e
    return result.stdout.strip()


class GitHubClient:
    """Runs GraphQL queries against GitHub, retrying gateway errors."""

    def __init__(self, token: str | None = None, max_attempts: int = 3):
        self._token = token or default_token()
        self._max_attempts = max_attempts

    def graphql(self, query: str, variables: dict[str, Any]) -> dict[str, Any]:
        payload = json.dumps({"query": query, "variables": variables}).encode()
        request = urllib.request.Request(
            GRAPHQL_URL,
            data=payload,
            headers={"Authorization": f"bearer {self._token}", "Content-Type": "application/json"},
        )
        attempt = 1
        while True:
            try:
                with urllib.request.urlopen(request, timeout=60) as response:
                    body = json.loads(response.read())
                break
            except urllib.error.HTTPError as e:
                rate_limited = e.code == 403 and e.headers is not None and e.headers.get("Retry-After")
                if (e.code not in _RETRY_STATUSES and not rate_limited) or attempt >= self._max_attempts:
                    raise GitHubError(f"GitHub returned HTTP {e.code}") from e
                logger.warning("status=<%d>, attempt=<%d> | retrying github request", e.code, attempt)
                retry_after = e.headers.get("Retry-After") if e.headers else None
                time.sleep(int(retry_after) if retry_after and retry_after.isdigit() else 2**attempt)
                attempt += 1
            except (urllib.error.URLError, TimeoutError) as e:
                if attempt >= self._max_attempts:
                    raise GitHubError(f"GitHub request failed: {e}") from e
                logger.warning("error=<%s>, attempt=<%d> | retrying github request", e, attempt)
                time.sleep(2**attempt)
                attempt += 1
        if body.get("errors"):
            raise GitHubError(f"GitHub GraphQL errors: {body['errors']}")
        data: dict[str, Any] = body["data"]
        return data
