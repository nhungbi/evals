import json
from datetime import datetime, timezone

import pytest

from strands_evals.experimental.pr_datasets import __main__ as cli
from strands_evals.experimental.pr_datasets import save_records
from strands_evals.experimental.pr_datasets.records import Author, PullRequestRecord


def _pr(number, merged, body=""):
    when = datetime.fromisoformat(merged).replace(tzinfo=timezone.utc)
    return PullRequestRecord(
        repo="strands-agents/evals",
        number=number,
        url="u",
        title="t",
        body=body,
        author=Author(login="a"),
        created_at=when,
        merged_at=when,
        base_ref="main",
        base_sha="b",
        head_sha="h",
        files=["x.py"],
    )


def test_split_counts_the_cutoff_day_as_training_and_needs_a_store(tmp_path, capsys):
    save_records([_pr(1, "2026-12-10T19:00:00"), _pr(2, "2026-12-11T01:00:00")], tmp_path / "store")
    out = tmp_path / "split.json"

    assert cli.main(["split", "--store", str(tmp_path / "store"), "--cutoff", "2026-12-10", "--out", str(out)]) == 0
    assert {row["pr"]: row["split"] for row in json.loads(out.read_text())} == {1: "train", 2: "test"}

    assert cli.main(["split", "--store", str(tmp_path / "none"), "--cutoff", "2026-12-10", "--out", str(out)]) == 1
    with pytest.raises(SystemExit):
        cli.main(["split", "--store", str(tmp_path / "store"), "--cutoff", "2026-13-01", "--out", str(out)])
    with pytest.raises(SystemExit):
        cli.main(["env-check", "--store", "s", "--repo", "r", "--limit", "0", "--work", "w"])


def test_mine_retags_the_whole_store_so_related_prs_link_across_runs(tmp_path, monkeypatch, capsys):
    save_records([_pr(1, "2026-12-01T00:00:00")], tmp_path / "store")
    monkeypatch.setattr(cli, "GitHubClient", lambda: None)
    monkeypatch.setattr(cli, "mine_merged_prs", lambda *a, **k: [_pr(2, "2026-12-02T00:00:00", body="Follow-up to #1")])

    assert cli.main(["mine", "--repo", "strands-agents/evals", "--out", str(tmp_path / "store")]) == 0

    from strands_evals.experimental.pr_datasets import load_records

    related = {r.number: r.related_prs for r in load_records(tmp_path / "store")}
    assert related == {1: [2], 2: [1]}
