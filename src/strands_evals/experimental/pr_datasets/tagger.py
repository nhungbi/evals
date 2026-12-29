"""Tag who wrote each PR, review and comment, and link related PRs."""

import re
from collections import defaultdict

from .records import Author, AuthorType, PullRequestRecord

STRANDLY_LOGINS = frozenset({"strandly-the-agent"})
"""Accounts that only Strandly posts from."""

ACTIONS_BOT = "github-actions[bot]"
"""Strandly's automated reviews and replies post from this account, as do some CI jobs."""

CI_MESSAGE_PREFIXES = (
    "## Documentation Preview",
    "<!-- catalog-editorial-review -->",
)
"""Starts of ``github-actions[bot]`` messages that come from CI jobs, not Strandly.

Found by reading every ``github-actions[bot]`` comment on the last 40 merged PRs of
strands-agents/harness-sdk and strands-agents/evals (2026-12-28). Everything else that
account posted was a Strandly review or reply, so its messages count as Strandly unless
they start with one of these.
"""

_PR_REFERENCE = re.compile(r"(?<![\w/&])#(\d+)\b|github\.com/([\w.-]+/[\w.-]+)/pull/(\d+)\b", re.IGNORECASE)
_MERGE_NOTE = re.compile(r"\bmerg(?:e|es|ed|ing)\b\W+main\b[^#\n]*$", re.IGNORECASE)
"""A line that so far reads like "merges `main` again after": a PR it then names only landed on main first."""


def classify_author(login: str | None, body: str = "") -> AuthorType:
    """Classify an account, using the message body to split ``github-actions[bot]``."""
    if login is None:
        return AuthorType.HUMAN
    if login in STRANDLY_LOGINS:
        return AuthorType.STRANDLY
    if login == ACTIONS_BOT:
        return AuthorType.OTHER_BOT if body.lstrip().startswith(CI_MESSAGE_PREFIXES) else AuthorType.STRANDLY
    if login.endswith("[bot]"):
        return AuthorType.OTHER_BOT
    return AuthorType.HUMAN


def tag_records(records: list[PullRequestRecord]) -> None:
    """Set ``Author.type`` everywhere and fill ``related_prs``, in place."""
    for record in records:
        # The body rule splits github-actions[bot] comments; a PR it opens is a workflow's, not Strandly's.
        record.author.type = classify_author(record.author.login)
        if record.author.type == AuthorType.STRANDLY and record.author.login == ACTIONS_BOT:
            record.author.type = AuthorType.OTHER_BOT
        for review in record.reviews:
            _tag(review.author, review.body)
        for comment in record.review_comments:
            _tag(comment.author, comment.body)
        for issue_comment in record.issue_comments:
            _tag(issue_comment.author, issue_comment.body)
    _link_related(records)


def _tag(author: Author, body: str) -> None:
    author.type = classify_author(author.login, body)


def _link_related(records: list[PullRequestRecord]) -> None:
    """PRs are related when they close the same issue, or one references the other by number or URL and the
    two change a file in common. The shared file keeps a PR that only lists others (a changelog, a list of
    earlier workflow changes) from chaining unrelated PRs together (Kiro's rule)."""
    related: dict[tuple[str, int], set[int]] = defaultdict(set)

    by_issue: dict[tuple[str, int], list[PullRequestRecord]] = defaultdict(list)
    for record in records:
        for issue in record.linked_issues:
            by_issue[(issue.repo, issue.number)].append(record)
    for group in by_issue.values():
        for a in group:
            for b in group:
                if a is not b and a.repo == b.repo:
                    related[(a.repo, a.number)].add(b.number)

    by_number = {(r.repo, r.number): r for r in records}
    for record in records:
        mentioned = _mentions(record) - {record.number}
        for number in mentioned:
            other = by_number.get((record.repo, number))
            if other is not None and set(record.files) & set(other.files):
                related[(record.repo, record.number)].add(number)
                related[(record.repo, number)].add(record.number)

    for record in records:
        record.related_prs = sorted(related[(record.repo, record.number)])


def _mentions(record: PullRequestRecord) -> set[int]:
    """Same-repo PRs the title or description names, except in a merge-from-main note ("merges main after #N")."""
    found = set()
    for line in f"{record.title}\n{record.body}".splitlines():
        for match in _PR_REFERENCE.finditer(line):
            short, other_repo, number = match.groups()
            if not short and other_repo.lower() != record.repo.lower():
                continue
            if _MERGE_NOTE.search(line[: match.start()]):
                continue
            found.add(int(short or number))
    return found
