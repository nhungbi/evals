"""Fetch merged PRs with their commits, reviews, comments and closing issues."""

import logging
from collections.abc import Callable
from typing import Any, Protocol

from .github import GitHubError
from .records import (
    Author,
    Commit,
    IssueComment,
    LinkedIssue,
    PullRequestRecord,
    Review,
    ReviewComment,
)

logger = logging.getLogger(__name__)

_AUTHOR = "author { __typename login }"

MERGED_PRS_QUERY = f"""
query($owner: String!, $name: String!, $first: Int!, $after: String) {{
  repository(owner: $owner, name: $name) {{
    nameWithOwner
    pullRequests(states: MERGED, first: $first, after: $after, orderBy: {{field: CREATED_AT, direction: DESC}}) {{
      pageInfo {{ hasNextPage endCursor }}
      nodes {{
        number url title body createdAt mergedAt
        baseRefName baseRefOid headRefOid
        mergeCommit {{ oid }}
        {_AUTHOR} authorAssociation
        files(first: 100) {{ pageInfo {{ hasNextPage }} nodes {{ path }} }}
        commits(first: 100) {{
          pageInfo {{ hasNextPage }}
          nodes {{ commit {{ oid committedDate message author {{ user {{ login }} }} }} }}
        }}
        reviews(first: 100) {{
          pageInfo {{ hasNextPage }}
          nodes {{ id {_AUTHOR} authorAssociation state body submittedAt commit {{ oid }} }}
        }}
        reviewThreads(first: 100) {{
          pageInfo {{ hasNextPage }}
          nodes {{
            id isResolved isOutdated
            comments(first: 50) {{
              pageInfo {{ hasNextPage }}
              nodes {{
                id {_AUTHOR} authorAssociation body path line startLine originalLine diffHunk createdAt
                commit {{ oid }} originalCommit {{ oid }} replyTo {{ id }}
              }}
            }}
          }}
        }}
        comments(first: 100) {{
          pageInfo {{ hasNextPage }}
          nodes {{ id {_AUTHOR} authorAssociation body createdAt }}
        }}
        closingIssuesReferences(first: 10) {{
          pageInfo {{ hasNextPage }}
          nodes {{ number title body url createdAt repository {{ nameWithOwner }} }}
        }}
      }}
    }}
  }}
}}
"""


class GraphQLClient(Protocol):
    def graphql(self, query: str, variables: dict[str, Any]) -> dict[str, Any]: ...


def mine_merged_prs(
    client: GraphQLClient,
    repo: str,
    limit: int,
    path_prefix: str | None = None,
    page_size: int = 10,
    on_page: Callable[[list[PullRequestRecord]], None] | None = None,
) -> list[PullRequestRecord]:
    """Return up to ``limit`` merged PRs, newest first by creation date.

    A GraphQL error inside one PR (e.g. a closing issue the token can't read) doesn't stop the run: GitHub
    nulls that field, the PR's list for it counts as truncated, and a PR GitHub nulled whole is skipped.

    Args:
        client: Anything with a ``graphql(query, variables)`` method.
        repo: ``owner/name``. A renamed repo is followed; records carry the canonical name.
        limit: Number of PRs to return after filtering.
        path_prefix: Keep only PRs that change a file under this path, e.g. ``strands-py/``.
        page_size: PRs per GraphQL request; larger pages can hit GitHub's node limit.
        on_page: Called with each page's kept records as they arrive, so a caller can save them before a
            later page fails.
    """
    owner, name = repo.split("/", 1)
    records: list[PullRequestRecord] = []
    cursor: str | None = None
    while len(records) < limit:
        data = _page(client, {"owner": owner, "name": name, "first": page_size, "after": cursor})
        repository = data["repository"]
        page = repository["pullRequests"]
        kept: list[PullRequestRecord] = []
        for node in page["nodes"]:
            if node is None:
                logger.warning("repo=<%s> | skipping a PR GitHub returned as null", repository["nameWithOwner"])
                continue
            record = _to_record(repository["nameWithOwner"], node)
            # A PR whose file list was cut off may change the prefix past the cut, so it is kept.
            if (
                path_prefix
                and "files" not in record.truncated
                and not any(p.startswith(path_prefix) for p in record.files)
            ):
                continue
            if record.truncated:
                logger.warning(
                    "repo=<%s>, pr=<%d>, truncated=<%s> | lists incomplete",
                    record.repo,
                    record.number,
                    record.truncated,
                )
            records.append(record)
            kept.append(record)
            if len(records) == limit:
                break
        if on_page is not None and kept:
            on_page(kept)
        if not page["pageInfo"]["hasNextPage"]:
            break
        cursor = page["pageInfo"]["endCursor"]
    return records


def _page(client: GraphQLClient, variables: dict[str, Any]) -> dict[str, Any]:
    """One page of PRs, keeping GitHub's partial data when every error is inside a PR."""
    try:
        return client.graphql(MERGED_PRS_QUERY, variables)
    except GitHubError as e:
        inside_a_pr = [
            error
            for error in e.errors
            if isinstance(error, dict) and (error.get("path") or [])[:3] == ["repository", "pullRequests", "nodes"]
        ]
        if not e.data or not e.data.get("repository") or len(inside_a_pr) != len(e.errors):
            raise
        logger.warning("errors=<%s> | keeping the rest of the page", inside_a_pr)
        return e.data


def _nodes(node: dict[str, Any], key: str, truncated: list[str], name: str | None = None) -> list[Any]:
    """A connection's items. A null connection, a null item or a next page counts as truncated."""
    connection = node[key]
    items = connection["nodes"] if connection else []
    if not connection or connection["pageInfo"]["hasNextPage"] or None in items:
        if (name or key) not in truncated:
            truncated.append(name or key)
    return [item for item in items if item is not None]


def _to_record(repo: str, node: dict[str, Any]) -> PullRequestRecord:
    truncated: list[str] = []
    files, commits, reviews, threads, comments, issues = (
        _nodes(node, key, truncated)
        for key in ("files", "commits", "reviews", "reviewThreads", "comments", "closingIssuesReferences")
    )
    review_comments: list[ReviewComment] = []
    for thread in threads:
        for c in _nodes(thread, "comments", truncated, "reviewThreads.comments"):
            review_comments.append(
                ReviewComment(
                    id=c["id"],
                    thread_id=thread["id"],
                    author=_author(c),
                    body=c["body"],
                    path=c["path"],
                    line=c["line"],
                    start_line=c["startLine"],
                    original_line=c["originalLine"],
                    diff_hunk=c["diffHunk"],
                    commit_sha=_oid(c["commit"]),
                    original_commit_sha=_oid(c["originalCommit"]),
                    created_at=c["createdAt"],
                    reply_to_id=_oid(c["replyTo"], key="id"),
                    thread_resolved=thread["isResolved"],
                    thread_outdated=thread["isOutdated"],
                )
            )
    return PullRequestRecord(
        repo=repo,
        number=node["number"],
        url=node["url"],
        title=node["title"],
        body=node["body"],
        author=_author(node),
        created_at=node["createdAt"],
        merged_at=node["mergedAt"],
        base_ref=node["baseRefName"],
        base_sha=node["baseRefOid"],
        head_sha=node["headRefOid"],
        merge_commit_sha=_oid(node["mergeCommit"]),
        files=[f["path"] for f in files],
        commits=[
            Commit(
                sha=c["commit"]["oid"],
                committed_at=c["commit"]["committedDate"],
                message=c["commit"]["message"],
                author_login=((c["commit"]["author"] or {}).get("user") or {}).get("login"),
            )
            for c in commits
        ],
        reviews=[
            Review(
                id=r["id"],
                author=_author(r),
                state=r["state"],
                body=r["body"],
                submitted_at=r["submittedAt"],
                commit_sha=_oid(r["commit"]),
            )
            for r in reviews
        ],
        review_comments=review_comments,
        issue_comments=[
            IssueComment(id=c["id"], author=_author(c), body=c["body"], created_at=c["createdAt"]) for c in comments
        ],
        linked_issues=[
            LinkedIssue(
                repo=i["repository"]["nameWithOwner"],
                number=i["number"],
                title=i["title"],
                body=i["body"],
                url=i["url"],
                created_at=i["createdAt"],
            )
            for i in issues
        ],
        truncated=truncated,
    )


def _author(node: dict[str, Any]) -> Author:
    """GraphQL drops the ``[bot]`` suffix that REST and the web UI show, so add it back for bots."""
    author = node.get("author")
    if author is None:
        return Author(association=node.get("authorAssociation"))
    login = author["login"]
    if author["__typename"] == "Bot" and not login.endswith("[bot]"):
        login = f"{login}[bot]"
    return Author(login=login, association=node.get("authorAssociation"))


def _oid(value: dict[str, Any] | None, key: str = "oid") -> str | None:
    return value[key] if value else None
