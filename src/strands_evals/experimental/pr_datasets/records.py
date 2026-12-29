"""Records for a merged pull request and its review history, as mined from GitHub."""

from datetime import datetime
from enum import Enum

from pydantic import BaseModel, Field


class AuthorType(str, Enum):
    """Who wrote a PR, review or comment."""

    HUMAN = "human"
    STRANDLY = "strandly"
    OTHER_BOT = "other_bot"


class Author(BaseModel):
    """A GitHub account, with its relation to the repository.

    Attributes:
        login: GitHub login; bots end in ``[bot]``. None for a deleted account.
        association: GitHub's ``author_association``, e.g. ``MEMBER``, ``CONTRIBUTOR``, ``NONE``.
        type: Set by the tagger.
    """

    login: str | None = None
    association: str | None = None
    type: AuthorType | None = None


class Commit(BaseModel):
    sha: str
    committed_at: datetime
    message: str
    author_login: str | None = None


class LinkedIssue(BaseModel):
    """An issue the PR closes (GitHub's closing references)."""

    repo: str
    number: int
    title: str
    body: str
    url: str
    created_at: datetime


class Review(BaseModel):
    """A submitted review; ``body`` is the review's general comment, often empty."""

    id: str
    author: Author
    state: str
    body: str
    submitted_at: datetime | None = None
    commit_sha: str | None = None


class ReviewComment(BaseModel):
    """An inline comment on a file and line of the diff.

    Attributes:
        commit_sha: Commit the comment is shown on now.
        original_commit_sha: Commit the comment was made on.
        reply_to_id: Set when the comment replies to another comment in its thread.
    """

    id: str
    thread_id: str
    author: Author
    body: str
    path: str
    line: int | None = None
    start_line: int | None = None
    original_line: int | None = None
    diff_hunk: str
    commit_sha: str | None = None
    original_commit_sha: str | None = None
    created_at: datetime
    reply_to_id: str | None = None
    thread_resolved: bool = False
    thread_outdated: bool = False


class IssueComment(BaseModel):
    """A comment in the PR's discussion thread, not attached to a line."""

    id: str
    author: Author
    body: str
    created_at: datetime


class PullRequestRecord(BaseModel):
    """One merged PR with everything later stages need to build cases from it.

    Attributes:
        repo: Canonical ``owner/name`` (GitHub follows renames, so this may differ from the name asked for).
        truncated: Connections that hit their page limit, so the lists for them are incomplete.
        related_prs: Other mined PRs in the same repo that share a closing issue or reference this one.
    """

    repo: str
    number: int
    url: str
    title: str
    body: str
    author: Author
    created_at: datetime
    merged_at: datetime
    base_ref: str
    base_sha: str
    head_sha: str
    merge_commit_sha: str | None = None
    files: list[str] = Field(default_factory=list)
    commits: list[Commit] = Field(default_factory=list)
    reviews: list[Review] = Field(default_factory=list)
    review_comments: list[ReviewComment] = Field(default_factory=list)
    issue_comments: list[IssueComment] = Field(default_factory=list)
    linked_issues: list[LinkedIssue] = Field(default_factory=list)
    truncated: list[str] = Field(default_factory=list)
    related_prs: list[int] = Field(default_factory=list)
    strandly_commits: bool = False
    """Set by the tagger: Strandly wrote or co-authored at least one of the PR's commits."""
