from typing import Any

from strands_evals.experimental.pr_datasets import mine_merged_prs


def _conn(nodes: list[Any], more: bool = False) -> dict[str, Any]:
    return {"pageInfo": {"hasNextPage": more}, "nodes": nodes}


def _pr(number: int, files: list[str], **overrides: Any) -> dict[str, Any]:
    node = {
        "number": number,
        "url": f"https://github.com/strands-agents/evals/pull/{number}",
        "title": f"PR {number}",
        "body": "",
        "createdAt": "2026-12-01T00:00:00Z",
        "mergedAt": "2026-12-02T00:00:00Z",
        "baseRefName": "main",
        "baseRefOid": "base",
        "headRefOid": "head",
        "mergeCommit": {"oid": "merge"},
        "author": {"__typename": "User", "login": "alice"},
        "authorAssociation": "MEMBER",
        "files": _conn([{"path": p} for p in files]),
        "commits": _conn(
            [
                {
                    "commit": {
                        "oid": "c1",
                        "committedDate": "2026-12-01T01:00:00Z",
                        "message": "m",
                        "author": {"user": None},
                    }
                }
            ]
        ),
        "reviews": _conn([]),
        "reviewThreads": _conn([]),
        "comments": _conn([]),
        "closingIssuesReferences": _conn([]),
    }
    node.update(overrides)
    return node


class FakeClient:
    def __init__(self, pages: list[list[dict[str, Any]]]):
        self.pages = pages
        self.calls: list[dict[str, Any]] = []

    def graphql(self, query: str, variables: dict[str, Any]) -> dict[str, Any]:
        self.calls.append(variables)
        index = len(self.calls) - 1
        return {
            "repository": {
                "nameWithOwner": "strands-agents/evals",
                "pullRequests": {
                    "pageInfo": {"hasNextPage": index + 1 < len(self.pages), "endCursor": f"cursor{index}"},
                    "nodes": self.pages[index],
                },
            }
        }


def test_follows_pages_and_stops_at_limit():
    client = FakeClient([[_pr(3, ["a.py"]), _pr(2, ["b.py"])], [_pr(1, ["c.py"]), _pr(0, ["d.py"])]])

    records = mine_merged_prs(client, "strands-agents/evals", limit=3)

    assert [r.number for r in records] == [3, 2, 1]
    assert [c["after"] for c in client.calls] == [None, "cursor0"]


def test_path_prefix_skips_prs_outside_it():
    client = FakeClient([[_pr(2, ["strands-ts/x.ts"]), _pr(1, ["strands-py/src/a.py", "site/b.md"])]])

    records = mine_merged_prs(client, "strands-agents/harness-sdk", limit=5, path_prefix="strands-py/")

    assert [r.number for r in records] == [1]


def test_uses_canonical_repo_name():
    records = mine_merged_prs(FakeClient([[_pr(1, ["a.py"])]]), "strands-agents/old-name", limit=1)

    assert records[0].repo == "strands-agents/evals"


def test_bot_logins_get_the_bot_suffix():
    comment = {
        "id": "rc1",
        "author": {"__typename": "Bot", "login": "github-actions"},
        "authorAssociation": "NONE",
        "body": "**Suggestion**: x",
        "path": "a.py",
        "line": 3,
        "startLine": None,
        "originalLine": 3,
        "diffHunk": "@@ -1 +1 @@",
        "createdAt": "2026-12-01T02:00:00Z",
        "commit": {"oid": "c1"},
        "originalCommit": {"oid": "c1"},
        "replyTo": None,
    }
    thread = {"id": "t1", "isResolved": True, "isOutdated": False, "comments": _conn([comment])}
    node = _pr(1, ["a.py"], reviewThreads=_conn([thread]))

    record = mine_merged_prs(FakeClient([[node]]), "strands-agents/evals", limit=1)[0]

    rc = record.review_comments[0]
    assert rc.author.login == "github-actions[bot]"
    assert rc.author.association == "NONE"
    assert rc.thread_id == "t1"
    assert rc.thread_resolved


def test_deleted_author_has_no_login():
    node = _pr(1, ["a.py"], author=None, authorAssociation="NONE")

    record = mine_merged_prs(FakeClient([[node]]), "strands-agents/evals", limit=1)[0]

    assert record.author.login is None


def test_records_truncated_connections():
    thread = {"id": "t1", "isResolved": False, "isOutdated": False, "comments": _conn([], more=True)}
    node = _pr(1, ["a.py"], commits=_conn([], more=True), reviewThreads=_conn([thread]))

    record = mine_merged_prs(FakeClient([[node]]), "strands-agents/evals", limit=1)[0]

    assert record.truncated == ["commits", "reviewThreads.comments"]


def test_linked_issues_keep_their_repo():
    issue = {
        "number": 9,
        "title": "Bug",
        "body": "It breaks",
        "url": "https://github.com/strands-agents/evals/issues/9",
        "createdAt": "2026-11-30T00:00:00Z",
        "repository": {"nameWithOwner": "strands-agents/evals"},
    }
    node = _pr(1, ["a.py"], closingIssuesReferences=_conn([issue]))

    record = mine_merged_prs(FakeClient([[node]]), "strands-agents/evals", limit=1)[0]

    assert [(i.repo, i.number) for i in record.linked_issues] == [("strands-agents/evals", 9)]


def test_a_commit_with_no_author_does_not_stop_the_run():
    commit = {"commit": {"oid": "c1", "committedDate": "2026-12-01T01:00:00Z", "message": "m", "author": None}}
    node = _pr(1, ["a.py"], commits=_conn([commit]))

    record = mine_merged_prs(FakeClient([[node]]), "strands-agents/evals", limit=1)[0]

    assert record.commits[0].author_login is None


def test_path_prefix_keeps_a_pr_whose_file_list_was_cut_off():
    cut = _pr(1, ["strands-ts/a.ts"])
    cut["files"] = _conn([{"path": "strands-ts/a.ts"}], more=True)
    outside = _pr(2, ["strands-ts/b.ts"])

    records = mine_merged_prs(FakeClient([[cut, outside]]), "strands-agents/evals", limit=5, path_prefix="strands-py/")

    assert [r.number for r in records] == [1] and records[0].truncated == ["files"]


def test_linked_issue_truncation_is_recorded():
    node = _pr(1, ["a.py"], closingIssuesReferences=_conn([], more=True))
    record = mine_merged_prs(FakeClient([[node]]), "strands-agents/evals", limit=1)[0]
    assert record.truncated == ["closingIssuesReferences"]
