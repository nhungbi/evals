import json
import re
from datetime import datetime, timezone

from strands_evals.experimental.pr_datasets import dashboard, save_records
from strands_evals.experimental.pr_datasets.environment import EnvironmentSpec
from strands_evals.experimental.pr_datasets.fix_cases import FixInputs
from strands_evals.experimental.pr_datasets.records import Author, AuthorType, Commit, LinkedIssue, PullRequestRecord
from strands_evals.experimental.pr_datasets.review_comments import (
    Feedback,
    LabeledComment,
    Link,
    ReviewLabels,
    ReviewRound,
)

NOW = datetime(2026, 12, 12, tzinfo=timezone.utc)


def _pr(number, title="Fix parse", files=("src/a.py", "tests/test_a.py"), issue=True, author=AuthorType.HUMAN):
    return PullRequestRecord(
        repo="strands-agents/evals",
        number=number,
        url=f"https://github.com/strands-agents/evals/pull/{number}",
        title=title,
        body="",
        author=Author(login="dev", type=author),
        created_at=NOW,
        merged_at=NOW,
        base_ref="main",
        base_sha="b",
        head_sha="h",
        files=list(files),
        linked_issues=[
            LinkedIssue(repo="strands-agents/evals", number=9, title="Bug", body="see #3", url="u", created_at=NOW)
        ]
        if issue
        else [],
    )


def _data(page: str) -> dict:
    return json.loads(re.search(r'<script type="application/json" id="data">(.*?)</script>', page, re.S).group(1))


def test_dashboard_shows_each_step_and_escapes_pr_text(tmp_path):
    records = [
        _pr(1, title="</script><script>alert(1)</script>"),
        _pr(2, files=("docs/a.md",), issue=False, author=AuthorType.STRANDLY),
    ]
    save_records(records, tmp_path / "store")
    comment = Feedback(
        id="c",
        kind="inline",
        author=Author(login="rev", type=AuthorType.HUMAN),
        body="<b>x</b>",
        created_at=NOW,
        anchor_sha="h",
        path="src/a.py",
        line=3,
    )
    labels = ReviewLabels(
        repo="strands-agents/evals",
        pr=1,
        title="t",
        author=Author(login="dev"),
        merged_at=NOW,
        rounds=[
            ReviewRound(
                index=0, head_sha="h" * 40, commits=["h"], later_commits=[], comments=[LabeledComment(feedback=comment)]
            )
        ],
    )
    (tmp_path / "labels").mkdir()
    (tmp_path / "labels" / "pr-1.json").write_text(labels.model_dump_json())
    out = tmp_path / "dash.html"

    count = dashboard.build_dashboard(
        tmp_path / "store", out, labels=tmp_path / "labels", cutoff=datetime(2026, 12, 10, tzinfo=timezone.utc)
    )

    page = out.read_text()
    assert count == 2 and page.count("</script>") == 3, "PR text can't close the data element"
    assert "__CSS__" not in page and "--brand: #00cc60" in page, "styled by the strands-evals UI's ui.css"
    bar = page[page.index('<header class="bar">') : page.index('<span class="name">')]
    assert '<div class="brand"' in bar and "<svg" in bar, "the UI's wordmark, not the plain-text fallback"
    assert 'class="theme-toggle"' in page
    assert set(_data(page)["tag_meanings"]) == {
        "B2",
        "B2-private",
        "B3",
        "port",
        "leftover-hint",
        "underspecified",
        "test-scope",
    }
    assert 'id="tag-legend"' in page, "every quality tag on a row is explained"
    rows = {r["number"]: r for r in _data(page)["rows"]}
    steps = {s["name"]: s for s in rows[1]["steps"]}
    assert steps["Fix inputs"]["status"] == "done"
    assert steps["Review rounds"]["status"] == "partial" and "1 eligible comment" in steps["Review rounds"]["summary"]
    assert steps["Fix case"]["status"] == "not-run" and steps["Split"]["summary"].startswith("test side")
    assert (
        steps["Split"]["fields"][-1]["label"] == "memorization check" and steps["Split"]["fields"][-1]["value"] is None
    )
    assert rows[1]["tags"] == ["B3"] and rows[1]["rounds"][0]["comments"][0]["body"] == "<b>x</b>"
    assert rows[1]["rounds"][0]["comments"][0]["trail"][-1]["needs"] == "review-labels --model"
    second = {s["name"]: s for s in rows[2]["steps"]}
    assert second["Fix inputs"]["status"] == "skipped" and second["Review rounds"]["status"] == "skipped"
    assert (second["Split"]["status"], second["Split"]["summary"]) == ("train", "train: written by Strandly")
    models = _data(page)["step_models"]
    assert set(models) <= set(steps), "model badges only name real steps"
    assert [m["kind"] for m in models["Review rounds"]] == ["DecisionModel"]
    assert [m["kind"] for m in models["Review cases"]] == ["Agent", "DecisionModel"]
    assert [m["kind"] for m in models["Split"]] == ["Agent", "DecisionModel"], "the memorization check"


def test_dashboard_reads_case_directories_and_screened_rounds(tmp_path):
    from strands_evals.experimental.pr_datasets.address_review import AddressCase, CommentToAddress
    from strands_evals.experimental.pr_datasets.fix_cases import FixCase
    from strands_evals.experimental.pr_datasets.judges import JudgeVerdict
    from strands_evals.experimental.pr_datasets.quality import LeftoverHint
    from strands_evals.experimental.pr_datasets.review_cases import ReviewCase

    hostile = _pr(2).model_copy(update={"url": "javascript:alert(1)"})
    fix = FixCase(
        case_id="task_1",
        repo="strands-agents/evals",
        pr=1,
        start_sha="s" * 40,
        problem_statement="Bug",
        linked_issues=[9],
        environment=EnvironmentSpec(repo="strands-agents/evals", start_sha="s", start_date=NOW, package_dir="."),
        source_patch="",
        test_patch="",
        test_files=["tests/test_a.py"],
        fail_to_pass=["t::f"],
        pass_to_pass=[],
        merged_at=NOW.isoformat(),
        tags=["underspecified"],
        judge_verdicts=[JudgeVerdict(issue_clarity=2, test_scope=0)],
    )
    leftover = fix.model_copy(
        update={
            "case_id": "task_2",
            "pr": 2,
            "construction": "patch-reversal",
            "fidelity": 0.9,
            "tags": ["leftover-hint", "port"],
            "leftover_hints": [LeftoverHint(path="README.md", line=3, term="parse", text="parse")],
        }
    )
    review = ReviewCase(
        case_id="review_1_0", repo="strands-agents/evals", pr=1, round_index=0, title="t", body="", base_sha="b",
        head_sha="h", diff="", reference=[], merged_at="",
    )  # fmt: skip
    comment = CommentToAddress(id="c", body="b", kind="inline", path="a.py", line=1, criterion="Design focus")
    address = AddressCase(
        case_id="address_1_0", repo="strands-agents/evals", pr=1, round_index=0, title="t", body="", head_sha="h",
        comments=[comment], developer_patch="", merged_at="",
    )  # fmt: skip
    for name, cases in {"fix": [fix, leftover], "review": [review], "address": [address]}.items():
        (tmp_path / name).mkdir()
        for case in cases:
            (tmp_path / name / f"{case.case_id}.json").write_text(case.model_dump_json())
    pushed = address.model_copy(update={"case_id": "address_1_0_pushback_c_negation", "push_back": True})
    (tmp_path / "address" / f"{pushed.case_id}.json").write_text(pushed.model_dump_json())
    feedback = Feedback(
        id="c", kind="inline", author=Author(login="rev"), body="b", created_at=NOW, anchor_sha="h", path="a.py"
    )
    acted = LabeledComment(feedback=feedback, actionable=True, link=Link(status="resolved", commits=["c2"]))
    screened = ReviewLabels(
        repo="strands-agents/evals",
        pr=1,
        title="t",
        author=Author(login="dev"),
        merged_at=NOW,
        rounds=[ReviewRound(index=0, head_sha="h" * 40, commits=["h"], later_commits=["c2"], comments=[acted])],
    )
    (tmp_path / "labels").mkdir()
    (tmp_path / "labels" / "pr-1.json").write_text(screened.model_dump_json())

    data = dashboard.dashboard_data(
        [_pr(1), hostile], tmp_path / "labels", tmp_path / "fix", tmp_path / "review", tmp_path / "address"
    )

    rows = {r["number"]: {s["name"]: s for s in r["steps"]} for r in data["rows"]}
    assert (rows[1]["Fix case"]["status"], rows[1]["Fix case"]["summary"]) == (
        "done",
        "test-set eligible, reported apart: underspecified",
    ), "a judge's flag is a tag, not a drop"
    first = {f["label"]: f["value"] for f in rows[1]["Fix case"]["fields"]}
    assert first["quality judges"] == ["judge: issue clarity 2, test scope 0"]
    assert first["fail-to-pass"] == ["1 test", "t::f"] and first["held-out test set"] == "eligible"
    second = rows[2]["Fix case"]
    assert (second["status"], second["summary"]) == ("train", "training only (a port task)"), "not unfinished"
    fields = {f["label"]: f["value"] for f in second["fields"]}
    assert fields["start"] == "patch-reversal at ssssssssssss · Change2Task fidelity 0.9"
    assert fields["leftover hints"] == ["README.md:3 parse"] and fields["held-out test set"] == "a leftover hint"
    assert (rows[1]["Review rounds"]["status"], rows[1]["Review rounds"]["summary"]) == (
        "done",
        "1 acted-on of 1 screened",
    )
    assert rows[1]["Review cases"]["summary"] == "1 case" and rows[2]["Review cases"]["status"] == "skipped"
    assert rows[1]["Review cases"]["fields"][0]["value"][-1] == "issues: not derived yet (review-cases --model)"
    assert rows[1]["Address-review cases"]["summary"] == "1 case + 1 push-back"
    assert rows[2]["Review rounds"]["summary"] == "no review round"
    tasks = {t["title"]: t for t in next(r for r in data["rows"] if r["number"] == 1)["tasks"]}
    assert list(tasks) == [
        "Fix case task_1",
        "Review case, round 0",
        "Address-review case, round 0",
        "Address-review case, round 0 · push-back",
    ]
    assert tasks["Fix case task_1"]["agent"] == [{"label": "problem statement", "text": "Bug"}], "the agent view only"
    assert tasks["Fix case task_1"]["grader"][0] == {"label": "fail-to-pass tests (1)", "text": "t::f"}
    assert [b["label"] for b in tasks["Review case, round 0"]["agent"]] == ["title", "description", "diff at h"]
    address_agent = {b["label"]: b["text"] for b in tasks["Address-review case, round 0"]["agent"]}
    assert address_agent["comment 1 · inline · a.py:1"] == "b"
    pushed_grader = tasks["Address-review case, round 0 · push-back"]["grader"]
    assert pushed_grader[0]["label"] == "the comment before it was made wrong"
    assert [t["title"] for t in next(r for r in data["rows"] if r["number"] == 2)["tasks"]] == ["Port case task_2"]
    assert dashboard._block("x", "a" * (dashboard.TASK_TEXT_CHARS + 5))["text"].endswith("5 more characters cut")
    page = dashboard._page(data)
    assert 'r.url.startsWith("https://github.com/")' in page, "only GitHub URLs become links (not javascript:)"


def test_tasks_show_what_was_left_out_as_about_the_pr_itself():
    from strands_evals.experimental.pr_datasets.address_review import AddressCase, CommentToAddress, Requirement
    from strands_evals.experimental.pr_datasets.review_cases import Issue, ReviewCase

    validity = "Test validity (not just presence)"
    review = ReviewCase(
        case_id="review_1_0", repo="strands-agents/evals", pr=1, round_index=0, title="t", body="", base_sha="b",
        head_sha="h", diff="", reference=[], merged_at="",
        issues=[Issue(id="R1", text="fix the test", comment_ids=["c"], criterion=validity)],
        process_issues=[Issue(id="R2", text="rebase onto main", comment_ids=["c"])],
    )  # fmt: skip
    address = AddressCase(
        case_id="address_1_0", repo="strands-agents/evals", pr=1, round_index=0, title="t", body="", head_sha="h",
        comments=[CommentToAddress(id="c", body="b", kind="discussion")], developer_patch="", merged_at="",
        requirements=[Requirement(id="Q1", text="the test passes", comment_ids=["c"], criterion=validity)],
        process_requirements=[Requirement(id="Q2", text="the branch is rebased", comment_ids=["c"])],
        unaddressed_requirements=[Requirement(id="Q3", text="a release note says so", comment_ids=["c"])],
    )  # fmt: skip

    tasks = {
        t["title"]: {b["label"]: b["text"] for b in t["grader"]} for t in dashboard._tasks(None, [review], [address])
    }

    left_out = "left out: asks only for something done to the PR, not graded"
    assert tasks["Review case, round 0"][left_out] == "R2 rebase onto main"
    assert tasks["Address-review case, round 0"]["checklist (RRSJ)"] == f"Q1 [{validity}]: the test passes"
    assert tasks["Address-review case, round 0"][left_out] == "Q2: the branch is rebased"
    not_done = "left out: the developer didn't do these (partially resolved comments), not graded"
    assert tasks["Address-review case, round 0"][not_done] == "Q3: a release note says so"
    lines = dashboard._review_cases([review], True)["fields"][0]["value"]
    assert lines[-2:] == ["R1: fix the test", "R2 (left out, about the PR itself): rebase onto main"]


def test_rounds_with_nothing_to_label_are_stopped_not_partial():
    comment = Feedback(
        id="c", kind="inline", author=Author(login="dev"), body="b", created_at=NOW, anchor_sha="h", path="a.py"
    )
    round_ = ReviewRound(index=0, head_sha="h" * 40, commits=["h"], later_commits=[])

    def labels(*rounds):
        return ReviewLabels(repo="o/r", pr=1, title="t", author=Author(login="dev"), merged_at=NOW, rounds=list(rounds))

    skipped = round_.model_copy(update={"skipped": "diff over 1000 lines"})
    own = round_.model_copy(update={"comments": [LabeledComment(feedback=comment, dropped="written by the PR author")]})
    screened = round_.model_copy(
        update={"comments": [LabeledComment(feedback=comment, actionable=False, dropped="not actionable")]}
    )

    assert dashboard._rounds(labels(skipped), True)["summary"] == "no used round"
    assert dashboard._rounds(labels(own), True)["summary"] == "no eligible comment"
    after_screening = dashboard._rounds(labels(screened), True)
    assert (after_screening["status"], after_screening["summary"]) == ("skipped", "0 acted-on of 1 screened")


def test_each_step_shows_what_it_extracted_or_what_it_needs(tmp_path):
    record = _pr(1)
    fix_sha = "c2" * 20
    record.commits = [Commit(sha=fix_sha, committed_at=NOW, message="fix: handle None\n\nbody", author_login="dev")]
    patch = "diff --git a/src/a.py b/src/a.py\n--- a/src/a.py\n+++ b/src/a.py\n@@ -1 +1,2 @@\n-x\n+y\n+z\n"
    spec = EnvironmentSpec(repo=record.repo, start_sha="s" * 40, start_date=NOW, version="1.2.0")
    inputs = FixInputs(
        repo=record.repo, pr=1, problem_statement="Bug", statement_source="issue", environment=spec,
        source_patch=patch, test_files=["tests/test_a.py"], tags=["B3"],
    )  # fmt: skip
    (tmp_path / "fix" / "inputs").mkdir(parents=True)
    (tmp_path / "fix" / "inputs" / "pr-1.json").write_text(inputs.model_dump_json())
    feedback = Feedback(
        id="c", kind="inline", author=Author(login="rev"), body="b", created_at=NOW, anchor_sha="h", path="src/a.py"
    )
    pending = LabeledComment(feedback=feedback, link=Link(candidates=[fix_sha]))
    round_ = ReviewRound(index=0, head_sha="h" * 40, commits=["h"], later_commits=[fix_sha], comments=[pending])
    labels = ReviewLabels(repo=record.repo, pr=1, title="t", author=Author(login="dev"), merged_at=NOW, rounds=[round_])
    (tmp_path / "labels").mkdir()
    (tmp_path / "labels" / "pr-1.json").write_text(labels.model_dump_json())

    (row,) = dashboard.dashboard_data([record], tmp_path / "labels", tmp_path / "fix")["rows"]

    steps = {s["name"]: s for s in row["steps"]}
    fields = {f["label"]: f["value"] for f in steps["Fix inputs"]["fields"]}
    assert fields["start commit"] == "ssssssssssss, dependencies pinned to 2026-12-12 00:00"
    assert fields["source patch (the answer)"] == ["1 file, +2 −1", "src/a.py +2 −1"]
    assert fields["quality tags"] == "B3" and steps["Fix inputs"]["summary"] == "ready for the container"
    assert steps["Fix case"]["status"] == "not-run", "inputs only: the container step hasn't run"
    assert steps["Fix case"]["fields"][0]["needs"] == "Docker or Finch (fix-cases)"
    trail = {f["label"]: f for f in row["rounds"][0]["comments"][0]["trail"]}
    assert trail["linker candidates"]["value"] == ["c2c2c2c2 fix: handle None"]
    assert trail["screener, labeler, linker"]["needs"] == "review-labels --model"
    rounds = {f["label"]: f["value"] for f in steps["Review rounds"]["fields"]}
    assert rounds["with a later commit to link"] == "1 of 1"
