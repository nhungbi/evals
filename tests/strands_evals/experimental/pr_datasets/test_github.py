import http.client
import io
import json
import subprocess
import urllib.error

import pytest

from strands_evals.experimental.pr_datasets import github as gh


class Response(io.BytesIO):
    def __init__(self, body: bytes, headers=None):
        super().__init__(body)
        self.headers = headers or {}

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def _client(monkeypatch, outcomes, now=1000.0):
    calls, sleeps = [], []

    def urlopen(request, timeout):
        calls.append(request)
        outcome = outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        if isinstance(outcome, tuple):
            return Response(json.dumps(outcome[0]).encode(), outcome[1])
        return Response(json.dumps(outcome).encode())

    monkeypatch.setattr(gh.urllib.request, "urlopen", urlopen)
    monkeypatch.setattr(gh.time, "sleep", sleeps.append)
    monkeypatch.setattr(gh.time, "time", lambda: now)
    client = gh.GitHubClient(token="t", max_attempts=3)
    client.calls, client.sleeps = calls, sleeps
    return client, calls


def _http(code, headers=None, body=b""):
    return urllib.error.HTTPError("u", code, "x", headers or {}, io.BytesIO(body))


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


@pytest.mark.parametrize(
    ("first", "wait"),
    [
        (_http(403, body=b'{"message": "You have exceeded a secondary rate limit."}'), 60),
        (_http(403, {"x-ratelimit-remaining": "0", "x-ratelimit-reset": "1300"}), 301),
        (_http(429), 60),
        (_http(403, {"Retry-After": "1.5"}), 1.5),
        (_http(403, {"Retry-After": "Thu, 01 Jan 1970 00:20:00 GMT"}), 200),
        (({"data": None, "errors": [{"type": "RATE_LIMITED", "message": "API rate limit exceeded"}]}, {}), 60),
        (
            ({"errors": [{"message": "You have exceeded a secondary rate limit"}]}, {"Retry-After": "7"}),
            7,
        ),
    ],
)
def test_waits_out_githubs_documented_rate_limits(monkeypatch, first, wait):
    """GitHub's GraphQL docs, "Exceeding the rate limit": Retry-After, else the reset time, else a minute."""
    client, calls = _client(monkeypatch, [first, {"data": {"ok": 1}}])
    assert client.graphql("q", {}) == {"ok": 1} and len(calls) == 2
    assert client.sleeps == [wait]


def test_rate_limit_waits_grow_and_then_give_up(monkeypatch):
    client, _ = _client(monkeypatch, [_http(429)] * 3)
    with pytest.raises(gh.GitHubError, match="HTTP 429"):
        client.graphql("q", {})
    assert client.sleeps == [60, 120]


@pytest.mark.parametrize(
    "error",
    [
        http.client.RemoteDisconnected("closed"),
        ConnectionResetError("reset"),
        http.client.IncompleteRead(b"x"),
        TimeoutError("timed out"),
    ],
)
def test_retries_a_connection_dropped_while_reading(monkeypatch, error):
    client, calls = _client(monkeypatch, [error, {"data": {"ok": 1}}])
    assert client.graphql("q", {}) == {"ok": 1} and len(calls) == 2
    client, _ = _client(monkeypatch, [error] * 3)
    with pytest.raises(gh.GitHubError, match="request failed"):
        client.graphql("q", {})


def test_field_errors_keep_the_partial_data(monkeypatch):
    errors = [{"type": "FORBIDDEN", "path": ["repository", "pullRequests", "nodes", 0, "closingIssuesReferences"]}]
    client, _ = _client(monkeypatch, [{"data": {"repository": {"x": 1}}, "errors": errors}])
    with pytest.raises(gh.GitHubError) as raised:
        client.graphql("q", {})
    assert raised.value.data == {"repository": {"x": 1}} and raised.value.errors == errors


def _run(stdout="", missing=False, fails=False):
    def run(cmd, **kwargs):
        if missing:
            raise FileNotFoundError("gh")
        if fails:
            raise subprocess.CalledProcessError(1, cmd)
        return subprocess.CompletedProcess(cmd, 0, stdout=stdout)

    return run


def test_default_token_reads_gh_token_first_then_the_cli(monkeypatch):
    monkeypatch.setenv("GH_TOKEN", "from-gh-token")
    monkeypatch.setenv("GITHUB_TOKEN", "from-github-token")
    assert gh.default_token() == "from-gh-token", "the GitHub CLI's precedence"
    monkeypatch.setenv("GH_TOKEN", "")
    assert gh.default_token() == "from-github-token"
    monkeypatch.delenv("GITHUB_TOKEN")
    monkeypatch.setattr(gh.subprocess, "run", _run(stdout="from-cli\n"))
    assert gh.default_token() == "from-cli"


@pytest.mark.parametrize("run", [_run(missing=True), _run(fails=True), _run(stdout="  \n")])
def test_default_token_without_a_token_says_so(monkeypatch, run):
    monkeypatch.delenv("GH_TOKEN", raising=False)
    monkeypatch.delenv("GITHUB_TOKEN", raising=False)
    monkeypatch.setattr(gh.subprocess, "run", run)
    with pytest.raises(gh.GitHubError, match="no GitHub token"):
        gh.default_token()
