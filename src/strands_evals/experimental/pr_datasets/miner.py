"""Fetch merged PRs with their commits, reviews, comments and closing issues."""

import logging
from typing import Any, Protocol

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
) -> list[PullRequestRecord]:
    """Return up to ``limit`` merged PRs, newest first by creation date.

    Args:
        client: Anything with a ``graphql(query, variables)`` method.
        repo: ``owner/name``. A renamed repo is followed; records carry the canonical name.
        limit: Number of PRs to return after filtering.
        path_prefix: Keep only PRs that change a file under this path, e.g. ``strands-py/``.
        page_size: PRs per GraphQL request; larger pages can hit GitHub's node limit.
    """
    owner, name = repo.split("/", 1)
    records: list[PullRequestRecord] = []
    cursor: str | None = None
    while len(records) < limit:
        data = client.graphql(MERGED_PRS_QUERY, {"owner": owner, "name": name, "first": page_size, "after": cursor})
        repository = data["repository"]
        page = repository["pullRequests"]
        for node in page["nodes"]:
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
            if len(records) == limit:
                break
        if not page["pageInfo"]["hasNextPage"]:
            break
        cursor = page["pageInfo"]["endCursor"]
    return records


def _to_record(repo: str, node: dict[str, Any]) -> PullRequestRecord:
    truncated = [
        key
        for key in ("files", "commits", "reviews", "reviewThreads", "comments", "closingIssuesReferences")
        if node[key]["pageInfo"]["hasNextPage"]
    ]
    review_comments: list[ReviewComment] = []
    for thread in node["reviewThreads"]["nodes"]:
        if thread["comments"]["pageInfo"]["hasNextPage"] and "reviewThreads.comments" not in truncated:
            truncated.append("reviewThreads.comments")
        for c in thread["comments"]["nodes"]:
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
        files=[f["path"] for f in node["files"]["nodes"]],
        commits=[
            Commit(
                sha=c["commit"]["oid"],
                committed_at=c["commit"]["committedDate"],
                message=c["commit"]["message"],
                author_login=((c["commit"]["author"] or {}).get("user") or {}).get("login"),
            )
            for c in node["commits"]["nodes"]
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
            for r in node["reviews"]["nodes"]
        ],
        review_comments=review_comments,
        issue_comments=[
            IssueComment(id=c["id"], author=_author(c), body=c["body"], created_at=c["createdAt"])
            for c in node["comments"]["nodes"]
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
            for i in node["closingIssuesReferences"]["nodes"]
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
