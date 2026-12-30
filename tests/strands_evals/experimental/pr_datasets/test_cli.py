import json
from datetime import datetime, timezone

import pytest

from strands_evals.experimental.pr_datasets import __main__ as cli
from strands_evals.experimental.pr_datasets import review_cases as rv
from strands_evals.experimental.pr_datasets import save_records
from strands_evals.experimental.pr_datasets.address_review import AddressCase, Checklist, CommentToAddress
from strands_evals.experimental.pr_datasets.fix_cases import FixInputs
from strands_evals.experimental.pr_datasets.records import Author, LinkedIssue, PullRequestRecord
from strands_evals.experimental.pr_datasets.review_comments import ReviewLabels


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


def test_fix_cases_inputs_only_saves_each_prs_inputs_without_a_container_runtime(tmp_path, monkeypatch, capsys):
    save_records([_linked(1), _linked(2)], tmp_path / "store")

    def prepare(record, *args):
        return FixInputs(repo=record.repo, pr=record.number, skipped="no merge commit" if record.number == 2 else None)

    monkeypatch.setattr(cli, "prepare_fix_case", prepare)
    out = tmp_path / "out"
    command = ["fix-cases", "--store", str(tmp_path / "store"), "--repo", "strands-agents/evals", "--out", str(out)]

    assert cli.main([*command, "--work", str(tmp_path / "w"), "--inputs-only", "--runtime", "no-such-runtime"]) == 0
    saved = sorted(p.name for p in (out / "inputs").iterdir())
    assert saved == ["strands-agents__evals-pr-1.json", "strands-agents__evals-pr-2.json"]
    assert "2 PRs: 1 reach the container step, 1 stop before it, 0 failed" in capsys.readouterr().out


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


def _labels(tmp_path):
    """A `review-labels` output directory with one PR and no rounds."""
    labels = ReviewLabels(
        repo="strands-agents/evals",
        pr=1,
        title="t",
        author=Author(login="a"),
        merged_at=_pr(1, "2026-12-01").merged_at,
        rounds=[],
    )
    (tmp_path / "labels").mkdir(exist_ok=True)
    (tmp_path / "labels" / "pr-1.json").write_text(labels.model_dump_json())
    return str(tmp_path / "labels")


def test_case_commands_reject_a_missing_input_dir_and_need_a_store(tmp_path, capsys):
    save_records([_pr(1, "2026-12-01T00:00:00")], tmp_path / "store")
    store, work, out, labels = str(tmp_path / "store"), str(tmp_path / "w"), str(tmp_path / "o"), _labels(tmp_path)
    for command in ("review-cases", "address-cases"):
        with pytest.raises(SystemExit):
            cli.main([command, "--store", store, "--labels", str(tmp_path / "typo"), "--work", work, "--out", out])
        assert "no directory" in capsys.readouterr().err
        assert (
            cli.main([command, "--store", str(tmp_path / "none"), "--labels", labels, "--work", work, "--out", out])
            == 1
        )
        assert "no records in" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        cli.main(["dashboard", "--store", store, "--out", out, "--labels", str(tmp_path / "typo")])
    with pytest.raises(SystemExit):
        cli.main(["judge-check", "--cases", str(tmp_path / "typo"), "--model", "m", "--work", work, "--out", out])


def test_review_and_address_cases_save_what_the_builders_return(tmp_path, monkeypatch, capsys):
    save_records([_pr(1, "2026-12-01T00:00:00")], tmp_path / "store")
    labels = _labels(tmp_path)
    review = rv.ReviewCase(
        case_id="review_1_0", repo="strands-agents/evals", pr=1, round_index=0, title="t", body="", base_sha="b",
        head_sha="h", diff="", reference=[], merged_at="",
    )  # fmt: skip
    comment = CommentToAddress(
        id="c", body="This is not thread-safe", kind="inline", path="a.py", line=1, criterion="Design focus"
    )
    address = AddressCase(
        case_id="address_1_0", repo="strands-agents/evals", pr=1, round_index=0, title="t", body="", head_sha="h",
        comments=[comment], developer_patch="", merged_at="",
    )  # fmt: skip
    monkeypatch.setattr(cli, "build_review_cases", lambda labels, record, clones: [review])
    monkeypatch.setattr(cli, "build_address_cases", lambda labels, record, clones: [address])
    common = ["--store", str(tmp_path / "store"), "--labels", labels, "--work", str(tmp_path / "w")]

    assert cli.main(["review-cases", *common, "--out", str(tmp_path / "rc")]) == 0
    assert "saved 1 review cases" in capsys.readouterr().out
    assert [p.name for p in (tmp_path / "rc").iterdir()] == ["review_1_0.json"]
    assert cli.main(["address-cases", *common, "--out", str(tmp_path / "ac")]) == 0
    assert "{'cases': 1, 'with resolution tests': 0, 'push-back': 1}" in capsys.readouterr().out


def test_dashboard_writes_the_page_and_needs_a_store(tmp_path, capsys):
    save_records([_pr(1, "2026-12-01T00:00:00")], tmp_path / "store")
    out = tmp_path / "site" / "index.html"

    assert cli.main(["dashboard", "--store", str(tmp_path / "store"), "--out", str(out), "--cutoff", "2026-11"]) == 0
    assert out.exists() and "wrote 1 PRs" in capsys.readouterr().out
    assert cli.main(["dashboard", "--store", str(tmp_path / "none"), "--out", str(out)]) == 1


def test_a_bad_cutoff_says_what_format_to_use(tmp_path, capsys):
    with pytest.raises(SystemExit):
        cli.main(["split", "--store", str(tmp_path), "--cutoff", "2026-12-10Z", "--out", str(tmp_path / "s.json")])
    err = capsys.readouterr().err
    assert "use YYYY-MM, YYYY-MM-DD" in err and "parse_cutoff" not in err


def test_repo_names_match_in_any_case_and_by_an_old_name(tmp_path, capsys):
    record = _pr(1, "2026-12-01T00:00:00").model_copy(update={"repo": "strands-agents/harness-sdk"})
    save_records([record], tmp_path / "store")

    for name in ("strands-agents/harness-sdk", "Strands-Agents/Harness-SDK", "strands-agents/sdk-python"):
        assert [r.number for r in cli._newest(tmp_path / "store", name, None)] == [1]
    assert cli._newest(tmp_path / "store", "strands-agents/evals", None) == []
    assert "(it has strands-agents/harness-sdk)" in capsys.readouterr().err


def test_review_cases_keep_the_issues_left_out_as_about_the_pr_apart(tmp_path, monkeypatch, capsys):
    save_records([_pr(1, "2026-12-01T00:00:00")], tmp_path / "store")
    review = rv.ReviewCase(
        case_id="review_1_0", repo="strands-agents/evals", pr=1, round_index=0, title="t", body="", base_sha="b",
        head_sha="h", diff="", reference=[], merged_at="",
    )  # fmt: skip
    issue, rebase = (
        rv.Issue(id="R1", text="fix the test", comment_ids=["c"]),
        rv.Issue(id="R2", text="rebase", comment_ids=["c"]),
    )
    monkeypatch.setattr(cli, "build_review_cases", lambda labels, record, clones: [review])
    monkeypatch.setattr(cli, "agent_call", lambda model_id: object())
    monkeypatch.setattr(cli, "llm_judge", lambda model_id: object())
    monkeypatch.setattr(cli, "checkout", lambda *args: tmp_path)
    monkeypatch.setattr(cli, "_derive", lambda call, labeler, case, tree: ([issue], [rebase]))
    common = ["--store", str(tmp_path / "store"), "--labels", _labels(tmp_path), "--work", str(tmp_path / "w")]

    assert cli.main(["review-cases", *common, "--out", str(tmp_path / "rc"), "--model", "m"]) == 0

    assert "issues left out as requests about the PR itself: 1" in capsys.readouterr().out
    saved = rv.ReviewCase.model_validate_json((tmp_path / "rc" / "review_1_0.json").read_text())
    assert [i.id for i in saved.issues] == ["R1"] and [i.id for i in saved.process_issues] == ["R2"]


def test_address_cases_build_resolution_tests_only_after_a_checklist(tmp_path, monkeypatch, capsys):
    save_records([_pr(1, "2026-12-01T00:00:00")], tmp_path / "store")
    comment = CommentToAddress(id="c", body="b", kind="inline", path="a.py", line=1, criterion="Design focus")
    address = AddressCase(
        case_id="address_1_0", repo="strands-agents/evals", pr=1, round_index=0, title="t", body="", head_sha="h",
        comments=[comment], developer_patch="", developer_test_patch="+def test_x(): pass", merged_at="",
    )  # fmt: skip
    built = []
    monkeypatch.setattr(cli, "build_address_cases", lambda labels, record, clones: [address.model_copy()])
    monkeypatch.setattr(cli, "agent_call", lambda model_id: object())
    monkeypatch.setattr(cli, "llm_judge", lambda model_id: object())
    monkeypatch.setattr(cli, "checkout_head", lambda *args: tmp_path)
    monkeypatch.setattr(cli, "ensure_clone", lambda repo, clones: tmp_path)
    monkeypatch.setattr(cli, "_runtime", lambda executable: object())
    monkeypatch.setattr(cli, "resolution_tests", lambda case, *args: built.append(case.case_id))
    common = ["--store", str(tmp_path / "store"), "--labels", _labels(tmp_path), "--work", str(tmp_path / "w")]
    command = ["address-cases", *common, "--out", str(tmp_path / "ac"), "--model", "m", "--runtime", "docker"]

    def no_checklist(*args):
        raise ValueError("no valid checklist")

    monkeypatch.setattr(cli, "_checklist", no_checklist)
    assert cli.main(command) == 0 and built == [], "no image builds for a case that gets no checklist"
    monkeypatch.setattr(cli, "_checklist", lambda *args: Checklist([], [], []))
    assert cli.main(command) == 0 and built == ["address_1_0"]


def test_mine_keeps_the_pages_fetched_before_a_failure(tmp_path, monkeypatch):
    from strands_evals.experimental.pr_datasets import load_records
    from strands_evals.experimental.pr_datasets.github import GitHubError

    def mine(client, repo, limit, path_prefix=None, on_page=None):
        on_page([_pr(1, "2026-12-01T00:00:00")])
        raise GitHubError("GitHub returned HTTP 502")

    monkeypatch.setattr(cli, "GitHubClient", lambda: None)
    monkeypatch.setattr(cli, "mine_merged_prs", mine)

    with pytest.raises(GitHubError):
        cli.main(["mine", "--repo", "strands-agents/evals", "--out", str(tmp_path / "store")])
    assert [r.number for r in load_records(tmp_path / "store")] == [1]


def test_judge_check_with_only_unchecked_examples_gives_no_result(tmp_path, monkeypatch, capsys):
    example = rv.JudgeExample(
        example_id="x", repo="o/r", sha="s", tree_state="head", title="", body="", patch="",
        comment=rv.CommentToJudge(body="b"), label=False, kind="location", needs_check=True,
    )  # fmt: skip
    monkeypatch.setattr(cli, "load_crjudgebench", lambda path: [example])
    monkeypatch.setattr(cli, "agent_call", lambda model_id: None)
    monkeypatch.setattr(cli, "llm_judge", lambda model_id: None)
    verdict = rv.Trust(trustworthy=False, reason="r")

    async def judged(judge, examples, tree_for):
        return rv.summarize_judge(examples, [False]), [verdict]

    monkeypatch.setattr(cli, "check_judge", judged)
    out = tmp_path / "check.json"
    command = ["judge-check", "--crjudgebench", "x.jsonl", "--model", "m", "--work", str(tmp_path), "--out", str(out)]

    assert cli.main(command) == 1 and "no example has a confirmed label" in capsys.readouterr().err
    assert json.loads(out.read_text())["verdicts"][0]["needs_check"] is True
