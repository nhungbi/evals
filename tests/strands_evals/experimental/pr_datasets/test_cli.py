import json
from datetime import datetime, timezone

import pytest

from strands_evals.experimental.pr_datasets import __main__ as cli
from strands_evals.experimental.pr_datasets import review_cases as rv
from strands_evals.experimental.pr_datasets import save_records
from strands_evals.experimental.pr_datasets.records import Author, LinkedIssue, PullRequestRecord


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


def _linked(number):
    record = _pr(number, f"2026-12-{number:02d}T00:00:00")
    record.linked_issues = [
        LinkedIssue(repo=record.repo, number=9, title="Bug", body="b", url="u", created_at=record.created_at)
    ]
    return record


def test_commands_needing_a_container_runtime_say_so_when_it_is_missing(tmp_path, capsys):
    save_records([_linked(1)], tmp_path / "store")
    common = ["--store", str(tmp_path / "store"), "--repo", "strands-agents/evals", "--work", str(tmp_path / "w")]
    missing = ["--runtime", "no-such-container-runtime"]
    for command in (["env-check", *common, *missing], ["fix-cases", *common, "--out", str(tmp_path / "o"), *missing]):
        assert cli.main(command) == 1
        assert "no-such-container-runtime not found" in capsys.readouterr().err


def test_fix_cases_goes_on_after_one_prs_error(tmp_path, monkeypatch, capsys):
    save_records([_linked(1), _linked(2)], tmp_path / "store")
    monkeypatch.setattr(cli, "_runtime", lambda executable: object())

    def build(record, *args, **kwargs):
        if record.number == 2:
            raise FileNotFoundError("no pyproject.toml")
        return None

    monkeypatch.setattr(cli, "build_fix_case", build)
    work = str(tmp_path / "w")
    command = ["fix-cases", "--store", str(tmp_path / "store"), "--repo", "strands-agents/evals"]

    assert cli.main([*command, "--work", work, "--out", work]) == 0
    assert "2 PRs: 0 became cases (0 through Change2Task, 1 failed with an error)" in capsys.readouterr().out


def test_judge_check_fails_when_every_judge_call_failed(tmp_path, monkeypatch, capsys):
    example = rv.JudgeExample(
        example_id="x",
        repo="o/r",
        sha="s",
        tree_state="head",
        title="",
        body="",
        patch="",
        comment=rv.CommentToJudge(body="b"),
        label=True,
        kind="original",
    )
    monkeypatch.setattr(cli, "load_crjudgebench", lambda path: [example])
    monkeypatch.setattr(cli, "agent_call", lambda model_id: None)
    monkeypatch.setattr(cli, "llm_judge", lambda model_id: None)

    async def every_call_fails(judge, examples, tree_for):
        return rv.summarize_judge(examples, [None]), [None]

    monkeypatch.setattr(cli, "check_judge", every_call_fails)
    out = tmp_path / "check.json"
    command = ["judge-check", "--crjudgebench", "x.jsonl", "--model", "m", "--work", str(tmp_path), "--out", str(out)]

    assert cli.main(command) == 1
    assert "every judge call failed" in capsys.readouterr().err
