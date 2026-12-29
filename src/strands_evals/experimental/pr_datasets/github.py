"""Minimal GitHub GraphQL client, standard library only."""

import email.utils
import http.client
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
_RETRY_STATUSES = {502, 503, 504}
_RATE_LIMIT_WAIT = 60
"""GitHub's minimum wait after a secondary rate limit that names no time."""


class GitHubError(RuntimeError):
    """A GitHub request failed or returned errors.

    Attributes:
        data: The partial ``data`` GitHub sent alongside field errors, else None.
        errors: The GraphQL errors, if any.
    """

    def __init__(self, message: str, data: dict[str, Any] | None = None, errors: list[Any] | None = None):
        super().__init__(message)
        self.data = data
        self.errors = errors or []


def default_token() -> str:
    """Read a token from ``GH_TOKEN`` or ``GITHUB_TOKEN`` (the GitHub CLI's order), else from the GitHub CLI."""
    for var in ("GH_TOKEN", "GITHUB_TOKEN"):
        if token := os.environ.get(var):
            return token
    try:
        result = subprocess.run(["gh", "auth", "token"], capture_output=True, text=True, check=True)
    except (FileNotFoundError, subprocess.CalledProcessError) as e:
        raise GitHubError("no GitHub token: set GH_TOKEN or sign in with `gh auth login`") from e
    if not (token := result.stdout.strip()):
        raise GitHubError("no GitHub token: set GH_TOKEN or sign in with `gh auth login`")
    return token


class GitHubClient:
    """Runs GraphQL queries against GitHub, retrying gateway errors, dropped connections and rate limits.

    Rate limits follow GitHub's GraphQL docs ("Exceeding the rate limit"): a 429, or a 403 or 200 whose headers,
    body or errors say so. The wait is ``Retry-After``, else until ``x-ratelimit-reset`` when none are left, else
    at least a minute.
    """

    def __init__(self, token: str | None = None, max_attempts: int = 3):
        self._token = token or default_token()
        self._max_attempts = max_attempts

    def graphql(self, query: str, variables: dict[str, Any]) -> dict[str, Any]:
        """Return ``data``; raise ``GitHubError`` (with any partial ``data``) when GitHub returns errors."""
        payload = json.dumps({"query": query, "variables": variables}).encode()
        request = urllib.request.Request(
            GRAPHQL_URL,
            data=payload,
            headers={"Authorization": f"bearer {self._token}", "Content-Type": "application/json"},
        )
        attempt = 1
        while True:
            cause: Exception | None = None
            try:
                with urllib.request.urlopen(request, timeout=60) as response:
                    headers, body = response.headers, json.loads(response.read())
                errors = body.get("errors") or []
                if not any(_is_rate_limit_error(e) for e in errors):
                    break
                failure, wait = f"GitHub rate limit: {errors}", _rate_limit_wait(headers, attempt)
            except urllib.error.HTTPError as e:
                cause, failure, wait = e, f"GitHub returned HTTP {e.code}", None
                if e.code == 429 or (e.code == 403 and _is_rate_limit_response(e)):
                    wait = _rate_limit_wait(e.headers, attempt)
                elif e.code in _RETRY_STATUSES:
                    wait = 2**attempt
            # Errors while reading the response (a dropped connection) aren't wrapped in URLError.
            except (OSError, http.client.HTTPException) as e:
                cause, failure, wait = e, f"GitHub request failed: {e!r}", 2**attempt
            if wait is None or attempt >= self._max_attempts:
                raise GitHubError(failure) from cause
            logger.warning("failure=<%s>, attempt=<%d>, wait=<%s> | retrying github request", failure, attempt, wait)
            time.sleep(wait)
            attempt += 1
        data = body.get("data")
        if errors:
            raise GitHubError(f"GitHub GraphQL errors: {errors}", data=data, errors=errors)
        result: dict[str, Any] = data
        return result


def _is_rate_limit_error(error: Any) -> bool:
    return isinstance(error, dict) and (
        error.get("type") == "RATE_LIMITED" or "rate limit" in str(error.get("message", "")).lower()
    )


def _is_rate_limit_response(e: urllib.error.HTTPError) -> bool:
    headers: Any = e.headers or {}
    if headers.get("Retry-After") or headers.get("x-ratelimit-remaining") == "0":
        return True
    try:
        return b"rate limit" in e.read().lower()
    except (OSError, http.client.HTTPException):
        return False


def _rate_limit_wait(headers: Any, attempt: int) -> float:
    headers = headers or {}
    if retry_after := headers.get("Retry-After"):
        try:
            return max(float(retry_after), 0)
        except ValueError:
            pass
        try:  # The HTTP-date form.
            return max(email.utils.parsedate_to_datetime(retry_after).timestamp() - time.time(), 0)
        except (ValueError, TypeError):
            pass
    if headers.get("x-ratelimit-remaining") == "0" and (reset := headers.get("x-ratelimit-reset", "")).isdigit():
        return max(int(reset) - time.time(), 0) + 1
    return _RATE_LIMIT_WAIT * 2 ** (attempt - 1)
