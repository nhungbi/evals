import io
import json
import urllib.error

import pytest

from strands_evals.experimental.pr_datasets import github as gh


class Response(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def _client(monkeypatch, outcomes):
    calls = []

    def urlopen(request, timeout):
        calls.append(request)
        outcome = outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return Response(json.dumps(outcome).encode())

    monkeypatch.setattr(gh.urllib.request, "urlopen", urlopen)
    monkeypatch.setattr(gh.time, "sleep", lambda seconds: None)
    return gh.GitHubClient(token="t", max_attempts=3), calls


def _http(code, headers=None):
    return urllib.error.HTTPError("u", code, "x", headers or {}, None)


def test_retries_gateway_rate_limit_and_network_errors(monkeypatch):
    client, calls = _client(monkeypatch, [_http(502), urllib.error.URLError("reset"), {"data": {"ok": 1}}])
    assert client.graphql("q", {}) == {"ok": 1} and len(calls) == 3
    client, _ = _client(monkeypatch, [_http(403, {"Retry-After": "1"}), _http(429), {"data": {"ok": 2}}])
    assert client.graphql("q", {}) == {"ok": 2}


def test_gives_up_on_other_errors_and_graphql_errors(monkeypatch):
    client, calls = _client(monkeypatch, [_http(403)])
    with pytest.raises(gh.GitHubError, match="HTTP 403"):
        client.graphql("q", {})
    client, _ = _client(monkeypatch, [_http(502)] * 3)
    with pytest.raises(gh.GitHubError, match="HTTP 502"):
        client.graphql("q", {})
    client, _ = _client(monkeypatch, [{"errors": [{"type": "NOT_FOUND"}]}])
    with pytest.raises(gh.GitHubError, match="NOT_FOUND"):
        client.graphql("q", {})
