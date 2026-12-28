from datetime import datetime, timezone

from strands_evals.experimental.pr_datasets import Author, AuthorType, PullRequestRecord, load_records, save_records

NOW = datetime(2026, 12, 1, tzinfo=timezone.utc)


def test_round_trip_one_file_per_pr(tmp_path):
    records = [
        PullRequestRecord(
            repo=repo,
            number=number,
            url="u",
            title="t",
            body="b",
            author=Author(login="alice", association="MEMBER", type=AuthorType.HUMAN),
            created_at=NOW,
            merged_at=NOW,
            base_ref="main",
            base_sha="base",
            head_sha="head",
            related_prs=[2],
        )
        for repo, number in [("strands-agents/evals", 1), ("strands-agents/harness-sdk", 7)]
    ]

    paths = save_records(records, tmp_path)

    assert [p.relative_to(tmp_path).as_posix() for p in paths] == [
        "strands-agents__evals/pr-1.json",
        "strands-agents__harness-sdk/pr-7.json",
    ]
    assert load_records(tmp_path) == records
