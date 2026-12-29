from datetime import datetime, timezone

import pytest

from strands_evals.experimental.pr_datasets import (
    Author,
    AuthorType,
    Commit,
    IssueComment,
    LinkedIssue,
    PullRequestRecord,
    classify_author,
    tag_records,
)

NOW = datetime(2026, 12, 1, tzinfo=timezone.utc)


def _record(number: int, repo: str = "strands-agents/evals", body: str = "", issues: tuple[int, ...] = ()):
    return PullRequestRecord(
        repo=repo,
        number=number,
        url=f"https://github.com/{repo}/pull/{number}",
        title=f"PR {number}",
        body=body,
        author=Author(login="alice"),
        created_at=NOW,
        merged_at=NOW,
        base_ref="main",
        base_sha="base",
        head_sha="head",
        linked_issues=[LinkedIssue(repo=repo, number=n, title="t", body="b", url="u", created_at=NOW) for n in issues],
    )


@pytest.mark.parametrize(
    ("login", "body", "expected"),
    [
        ("alice", "", AuthorType.HUMAN),
        (None, "", AuthorType.HUMAN),
        ("strandly-the-agent", "", AuthorType.STRANDLY),
        ("github-actions[bot]", "**Assessment**: Approve", AuthorType.STRANDLY),
        ("github-actions[bot]", "Fixed in `abc123`.", AuthorType.STRANDLY),
        ("github-actions[bot]", "## Documentation Preview Ready\nlink", AuthorType.OTHER_BOT),
        ("github-actions[bot]", "\n<!-- catalog-editorial-review -->\nx", AuthorType.OTHER_BOT),
        ("codecov[bot]", "coverage", AuthorType.OTHER_BOT),
    ],
)
def test_classify_author(login, body, expected):
    assert classify_author(login, body) == expected


def test_tags_every_author_using_its_own_body():
    record = _record(1)
    record.issue_comments = [
        IssueComment(
            id="a", author=Author(login="github-actions[bot]"), body="**Assessment**: Comment", created_at=NOW
        ),
        IssueComment(
            id="b", author=Author(login="github-actions[bot]"), body="## Documentation Preview Ready", created_at=NOW
        ),
    ]

    tag_records([record])

    assert record.author.type == AuthorType.HUMAN
    assert [c.author.type for c in record.issue_comments] == [AuthorType.STRANDLY, AuthorType.OTHER_BOT]


def test_prs_closing_the_same_issue_are_related():
    a, b, c = _record(1, issues=(9,)), _record(2, issues=(9,)), _record(3, issues=(8,))

    tag_records([a, b, c])

    assert (a.related_prs, b.related_prs, c.related_prs) == ([2], [1], [])


def test_a_reference_relates_both_ways_when_the_prs_share_a_file():
    a = _record(1, body="Follow-up to #2 and https://github.com/strands-agents/evals/pull/3; also lists #4")
    b, c, d = _record(2), _record(3), _record(4)
    a.files, b.files, c.files, d.files = ["x.py", "y.py"], ["x.py"], ["y.py", "z.py"], ["w.py"]

    tag_records([a, b, c, d])

    assert (a.related_prs, b.related_prs, c.related_prs, d.related_prs) == ([2, 3], [1], [1], [])


def test_references_ignore_unmined_numbers_self_and_other_repos():
    a = _record(1, body="see #1, #99 and other/repo#2")
    b = _record(2, repo="strands-agents/harness-sdk", issues=(9,))
    c = _record(3, issues=(9,))

    tag_records([a, b, c])

    assert (a.related_prs, b.related_prs, c.related_prs) == ([], [], [])


def test_a_url_to_another_repos_pr_relates_nothing():
    a = _record(1, body="Needs https://github.com/strands-agents/telemetry-service/pull/2 first")
    b = _record(2)
    a.files = b.files = ["x.py"]

    tag_records([a, b])

    assert (a.related_prs, b.related_prs) == ([], [])


def test_a_pr_opened_by_github_actions_is_not_strandly():
    record = _record(1, body="Bump version to 1.2.3")
    record.author = Author(login="github-actions[bot]")
    tag_records([record])
    assert record.author.type == AuthorType.OTHER_BOT


def test_a_merge_from_main_note_relates_nothing():
    """harness-sdk #7287: "merges `main` again after #7314", sharing only a changelog with #7314."""
    a = _record(1, body="- `7de0fe7a0` merges `main` again after #2: the docs take main's layout")
    follow_up = _record(3, body="Follow-up to #2, merged main after review")
    b = _record(2)
    a.files = b.files = follow_up.files = ["docs/DIVERGENCES.md"]

    tag_records([a, b, follow_up])

    assert a.related_prs == [] and follow_up.related_prs == [2], "only the mention inside the merge note is ignored"


@pytest.mark.parametrize(
    ("body", "related"),
    [
        ("Builds on strands-agents/evals#2", True),
        ("Builds on Strands-Agents/Evals#2", True),
        ("Builds on other/repo#2", False),
        ("Fixes https://github.com/strands-agents/evals/issues/2", True),
        ("Follow-up to [#2](https://github.com/strands-agents/evals/pull/2)", True),
        ("Follow-up to (#2)", True),
        ("See docs/file.md#2", False),
        ("Use `color: #2` for the border", False),
        ("```css\n.box { color: #2; }\n```\nNo PR here", False),
        ("Fixed in a&#2;b", False),
    ],
)
def test_which_reference_forms_count(body, related):
    a, b = _record(1, body=body), _record(2)
    a.files = b.files = ["x.py"]

    tag_records([a, b])

    assert a.related_prs == ([2] if related else [])


def test_strandly_commits_are_flagged_by_author_or_co_author_trailer():
    trailer = "fix\n\nCo-authored-by: Strandly (The Agent) <strands-agents+strandly@amazon.com>"
    by_trailer, by_author, human = _record(1), _record(2), _record(3)
    by_trailer.commits = [Commit(sha="a", committed_at=NOW, message=trailer, author_login="sam")]
    by_author.commits = [Commit(sha="b", committed_at=NOW, message="fix", author_login="strandly-the-agent")]
    human.commits = [Commit(sha="c", committed_at=NOW, message="Co-authored-by: Pat <pat@x.com>", author_login="pat")]

    tag_records([by_trailer, by_author, human])

    assert (by_trailer.strandly_commits, by_author.strandly_commits, human.strandly_commits) == (True, True, False)
