import json
import re
from datetime import datetime, timezone

from strands_evals.experimental.pr_datasets import dashboard, save_records
from strands_evals.experimental.pr_datasets.records import Author, AuthorType, LinkedIssue, PullRequestRecord
from strands_evals.experimental.pr_datasets.review_comments import Feedback, LabeledComment, ReviewLabels, ReviewRound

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
    assert '<div class="brand"' in page and 'class="theme-toggle"' in page
    rows = {r["number"]: r for r in _data(page)["rows"]}
    steps = {s["name"]: s for s in rows[1]["steps"]}
    assert steps["Fix pre-check"]["status"] == "done"
    assert steps["Review rounds"]["status"] == "partial" and "1 eligible comment" in steps["Review rounds"]["summary"]
    assert steps["Fix case"]["status"] == "not-run" and steps["Split"]["summary"].startswith("test")
    assert rows[1]["tags"] == ["B3"] and rows[1]["rounds"][0]["comments"][0]["body"] == "<b>x</b>"
    second = {s["name"]: s for s in rows[2]["steps"]}
    assert second["Fix pre-check"]["status"] == "skipped" and second["Review rounds"]["status"] == "skipped"
    assert second["Split"]["summary"] == "train: written by Strandly"
    models = _data(page)["step_models"]
    assert set(models) <= set(steps), "model badges only name real steps"
    assert [m["kind"] for m in models["Review rounds"]] == ["DecisionModel"]
    assert [m["kind"] for m in models["Review cases"]] == ["Agent", "DecisionModel"]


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
