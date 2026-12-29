"""Tag who wrote each PR, review and comment, and link related PRs."""

import re
from collections import defaultdict

from .records import Author, AuthorType, PullRequestRecord

STRANDLY_LOGINS = frozenset({"strandly-the-agent"})
"""Accounts that only Strandly posts from."""

STRANDLY_CO_AUTHOR = re.compile(r"^\s*Co-authored-by:.*\bstrandly\b", re.IGNORECASE | re.MULTILINE)
"""A ``Co-authored-by`` trailer naming Strandly ("Strandly (The Agent) <strands-agents+strandly@amazon.com>")."""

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

_PR_REFERENCE = re.compile(
    r"(?<![\w/&])#(\d+)\b"
    r"|(?<![\w./-])([\w.-]+/[\w.-]+)#(\d+)\b"
    r"|github\.com/([\w.-]+/[\w.-]+)/(?:pull|issues)/(\d+)\b",
    re.IGNORECASE,
)
"""``#N``, ``owner/repo#N`` or a ``/pull/N`` or ``/issues/N`` URL (GitHub redirects an issue URL to the PR)."""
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
    """Set ``Author.type`` everywhere, ``strandly_commits`` and ``related_prs``, in place."""
    for record in records:
        record.strandly_commits = any(
            c.author_login in STRANDLY_LOGINS or STRANDLY_CO_AUTHOR.search(c.message) for c in record.commits
        )
        # The body rule splits github-actions[bot] comments; a PR it opens is a workflow's, not Strandly's.
        login = record.author.login
        record.author.type = AuthorType.OTHER_BOT if login == ACTIONS_BOT else classify_author(login)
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
    """PRs are related when they close the same issue, or one references the other (``#N``, ``owner/repo#N``
    or a URL, outside code) and the two change a file in common. The shared file keeps a PR that only lists
    others (a changelog, a list of earlier workflow changes) from chaining unrelated PRs together (Kiro's rule)."""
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
    """Same-repo PRs the title or description names, except in a merge-from-main note ("merges main after #N")
    and in code (a fenced block or an inline span), where GitHub doesn't link them and ``#222`` may be a colour."""
    found = set()
    in_fence = False
    for line in f"{record.title}\n{record.body}".splitlines():
        if line.lstrip().startswith(("```", "~~~")):
            in_fence = not in_fence
            continue
        if in_fence:
            continue
        for match in _PR_REFERENCE.finditer(line):
            short, short_repo, short_repo_number, url_repo, url_number = match.groups()
            other_repo = short_repo or url_repo
            if other_repo and other_repo.lower() != record.repo.lower():
                continue
            before = line[: match.start()]
            if before.count("`") % 2 or _MERGE_NOTE.search(before):
                continue
            found.add(int(short or short_repo_number or url_number))
    return found
