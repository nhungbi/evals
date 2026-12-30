import subprocess
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
from strands.decisions import DecisionMetadata, DecisionModel, DecisionResult, Uncertain

from strands_evals.experimental.pr_datasets import reports
from strands_evals.experimental.pr_datasets import review_comments as rc
from strands_evals.experimental.pr_datasets.records import (
    Author,
    AuthorType,
    Commit,
    IssueComment,
    PullRequestRecord,
    Review,
    ReviewComment,
)

T0 = datetime(2026, 12, 1, tzinfo=timezone.utc)
GIT = ["git", "-c", "user.name=t", "-c", "user.email=t@t", "-c", "commit.gpgsign=false"]
AUTHOR = Author(login="dev", association="MEMBER", type=AuthorType.HUMAN)
REVIEWER = Author(login="rev", association="MEMBER", type=AuthorType.HUMAN)
STRANDLY = Author(login="github-actions", type=AuthorType.STRANDLY)
CI_BOT = Author(login="codecov", type=AuthorType.OTHER_BOT)


def _at(minutes: int) -> datetime:
    return T0 + timedelta(minutes=minutes)


def _git(repo: Path, *args: str) -> str:
    return subprocess.run([*GIT, "-C", str(repo), *args], check=True, capture_output=True, text=True).stdout.strip()


def _record(commits, reviews=(), inline=(), discussion=(), files=("a.py",), merge_sha=None) -> PullRequestRecord:
    return PullRequestRecord(
        repo="strands-agents/evals",
        number=9,
        url="u",
        title="Add parse",
        body="Adds parse().",
        author=AUTHOR,
        created_at=T0,
        merged_at=_at(500),
        base_ref="main",
        base_sha="b",
        head_sha=commits[-1].sha,
        merge_commit_sha=merge_sha,
        files=list(files),
        commits=list(commits),
        reviews=list(reviews),
        review_comments=list(inline),
        issue_comments=list(discussion),
    )


def _commit(sha, minutes, message="change"):
    return Commit(sha=sha, committed_at=_at(minutes), message=message, author_login="dev")


def _inline(id_, author, body, sha, minutes, path="a.py", reply_to=None):
    return ReviewComment(
        id=id_,
        thread_id="t-" + (reply_to or id_),
        author=author,
        body=body,
        path=path,
        line=1,
        diff_hunk="@@ -0,0 +1 @@\n+def parse(x):",
        commit_sha=sha,
        original_commit_sha=sha,
        created_at=_at(minutes),
        reply_to_id=reply_to,
    )


class ScriptedModel(DecisionModel):
    """Answers with ``answer(state, questions)``; records every call."""

    def __init__(self, answer):
        self.answer = answer
        self.calls = []

    async def _ask(self, state, questions, **kwargs):
        self.calls.append((state, sorted(questions)))
        return DecisionResult(answers=self.answer(state, questions), metadata=DecisionMetadata(latency_ms=1))


def test_criteria_are_finecr_table_2():
    assert len(rc.CRITERIA) == 14
    assert {category for category, _, _ in rc.CRITERIA.values()} == {
        "Design & Architecture",
        "Correctness & Behavior",
        "Readability, Maintainability & Standards",
        "Testing & Verification",
        "Risk & Non-Functional",
    }
    choices = rc.classify_questions()["criterion"]["choices"]
    assert choices[-1] == rc.NO_CRITERION and len(choices) == 15


@pytest.mark.parametrize(
    ("body", "expected"),
    [
        ("**Important**: races", "important"),
        ("**Issue (Important)**: x", "important"),
        ("**Issue** (Suggestion): For the tests", "suggestion"),
        ("**Issue** (Important, API): A new s", "important"),
        ("**Issue (Suggestion)**: z", "suggestion"),
        ("**Issue**: no level", "issue"),
        ("🟡 **Important: the cache leaks**", "important"),
        ("🔵 **Suggestion: rename it**", "suggestion"),
        ("**Suggestion** (coverage): y", "suggestion"),
        ("**Assessment**: Comment", None),
        ("Fixed in 9faf26f.", None),
    ],
)
def test_strandly_severity(body, expected):
    assert rc.strandly_severity(body) == expected


def test_rounds_follow_the_commit_each_reviewer_saw():
    commits = [_commit("c1", 0), _commit("c2", 60), _commit("c3", 120)]
    record = _record(
        commits,
        reviews=[
            Review(
                id="r1",
                author=REVIEWER,
                state="COMMENTED",
                body="Please add tests",
                submitted_at=_at(10),
                commit_sha="c1",
            ),
            Review(id="r2", author=REVIEWER, state="APPROVED", body="", submitted_at=_at(130), commit_sha="c3"),
        ],
        inline=[
            _inline("i1", REVIEWER, "Handle None", "c1", 11),
            _inline("i2", AUTHOR, "Done", "c1", 70, reply_to="i1"),
            _inline("i3", STRANDLY, "**Important**: old head", "gone", 30),
        ],
        discussion=[
            IssueComment(id="d1", author=REVIEWER, body="One more thing", created_at=_at(65)),
            IssueComment(id="d2", author=CI_BOT, body="Coverage 90%", created_at=_at(66)),
        ],
    )

    rounds = rc.extract_rounds(record)

    assert [(r.head_sha, r.head_in_pr, r.commits, r.later_commits) for r in rounds] == [
        ("c1", True, ["c1"], ["c2", "c3"]),
        ("gone", False, ["gone"], ["c2", "c3"]),
        ("c2", True, ["c2"], ["c3"]),
    ]
    first = {c.feedback.id: c.dropped for c in rounds[0].comments}
    assert first == {"r1": None, "i1": None, "i2": "written by the PR author"}
    assert rounds[0].comments[2].feedback.thread == ["rev: Handle None"]
    assert rounds[1].comments[0].feedback.severity == "important"
    assert {c.feedback.id: c.dropped for c in rounds[2].comments} == {
        "d1": None,
        "d2": "written by a bot other than Strandly",
    }
    assert rounds[1].step_base("c2") == "gone" and rounds[1].step_base("c3") == "c2"


@pytest.fixture
def pr_clone(tmp_path):
    """main has a base commit; the PR adds parse() (c1), then fixes the None case after review (c2)."""
    repo = tmp_path / "clone"
    repo.mkdir()
    _git(tmp_path, "init", "-q", "-b", "main", str(repo))
    (repo / "README.md").write_text("x\n")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "base")
    _git(repo, "checkout", "-q", "-b", "pr")
    (repo / "a.py").write_text("def parse(x):\n    return int(x)\n")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "add parse")
    c1 = _git(repo, "rev-parse", "HEAD")
    (repo / "b.py").write_text("UNRELATED = 1\n")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "add b")
    c_b = _git(repo, "rev-parse", "HEAD")
    (repo / "a.py").write_text("def parse(x):\n    if x is None:\n        return None\n    return int(x)\n")
    _git(repo, "commit", "-q", "-am", "handle None")
    c2 = _git(repo, "rev-parse", "HEAD")
    _git(repo, "checkout", "-q", "main")
    _git(repo, "merge", "-q", "--no-ff", "-m", "merge", "pr")
    return repo, c1, c_b, c2, _git(repo, "rev-parse", "HEAD")


def _labeled(pr_clone, monkeypatch, screener_answer=True, criterion="Edge cases & failure scenarios"):
    clone, c1, c_b, c2, merge = pr_clone
    monkeypatch.setattr(rc, "ensure_clone", lambda repo, clones: clone)
    record = _record(
        [_commit(c1, 0), _commit(c_b, 30), _commit(c2, 60)],
        inline=[
            _inline("h1", REVIEWER, "parse(None) crashes", c1, 10),
            _inline("s1", STRANDLY, "**Important**: parse(None) raises TypeError", c1, 11),
        ],
        discussion=[IssueComment(id="d1", author=STRANDLY, body="Looks good", created_at=_at(12))],
        files=["a.py", "b.py"],
        merge_sha=merge,
    )

    def screen(state, questions):
        own_text = state.split("<text>\n", 1)[1].split("\n</text>", 1)[0]
        return {"actionable": False if own_text == "Looks good" else screener_answer}

    screener = ScriptedModel(screen)
    classifier = ScriptedModel(lambda s, q: {"criterion": criterion, "defect": True})
    linker = ScriptedModel(
        lambda s, q: {"status": "resolved", **{k: c2[:12] in q[k]["question"] for k in q if k.startswith("commit_")}}
    )
    labelers = rc.Labelers(screener=screener, classifier=classifier, linker=linker)
    labels = rc.label_record(record, clone.parent / "clones", labelers, modern_ref="main")
    return labels, (screener, classifier, linker), (c1, c_b, c2)


def test_label_record_screens_classifies_links_and_checks_strandly(pr_clone, monkeypatch):
    labels, (screener, classifier, linker), (c1, c_b, c2) = _labeled(pr_clone, monkeypatch)

    comments = {c.feedback.id: c for c in labels.rounds[0].comments}
    assert sorted(c.feedback.id for _, kept in labels.acted_on() for c in kept) == ["h1", "s1"]
    assert comments["d1"].dropped == "not actionable" and comments["d1"].criterion is None
    human = comments["h1"]
    assert (human.criterion, human.category, human.defect) == (
        "Edge cases & failure scenarios",
        "Correctness & Behavior",
        True,
    )
    # The inline comment's candidates are only the commits that touch a.py, in order.
    assert human.link.candidates == [c_b, c2], "c_b changes another of the PR's files, so it's a candidate"
    assert human.link.commits == [c2] and human.link.acted_on
    assert human.compliance is None
    strandly = comments["s1"].compliance
    assert strandly.fix_lines == 2 and strandly.kept_at_merge == 1.0 and strandly.kept_on_main == 1.0
    assert len(screener.calls) == 3 and len(classifier.calls) == 2 and len(linker.calls) == 2
    state = linker.calls[0][0]
    assert "if x is None" in state and "+UNRELATED = 1" in state, "another PR file shows too, cut to 150 lines"
    online = reports.online_report([labels])
    assert {k: (v.acted_on, v.actionable) for k, v in online.strandly_by_severity.items()} == {"important": (1, 1)}
    assert online.strandly_compliance.comments == 1 and online.strandly_compliance.mean_fix_lines == 2


def test_without_a_model_each_eligible_comment_gets_its_linker_candidates(pr_clone, monkeypatch):
    clone, c1, c_b, c2, merge = pr_clone
    monkeypatch.setattr(rc, "ensure_clone", lambda repo, clones: clone)
    record = _record(
        [_commit(c1, 0), _commit(c_b, 30), _commit(c2, 60)],
        inline=[_inline("h1", REVIEWER, "parse(None) crashes", c1, 10), _inline("own", AUTHOR, "done", c1, 20)],
        files=["a.py", "b.py"],
        merge_sha=merge,
    )

    labels = rc.label_record(record, clone.parent / "clones", None, modern_ref="main")

    comments = {c.feedback.id: c for c in labels.rounds[0].comments}
    assert comments["h1"].link == rc.Link(candidates=[c_b, c2]), "candidates by rule, no linker answer yet"
    assert comments["own"].link is None, "a comment the eligibility rule drops gets none"
    unlinked = comments["h1"].model_copy(update={"actionable": True, "dropped": "fits no criterion"})
    labels.rounds[0].comments = [unlinked]
    assert reports.online_report([labels]).human.actionable == 0, "a comment the linker never saw isn't counted"


def test_the_screener_drops_a_summary_that_only_repeats_the_rounds_comments(pr_clone, monkeypatch):
    """Strandly's "**Assessment**" summary restated its inline findings and doubled the answer key (#711, #7150)."""
    _, (screener, _, _), _ = _labeled(pr_clone, monkeypatch)

    assert "a summary whose every finding repeats another comment in the round" in rc.SCREEN_QUESTION["question"]
    assert "<other_comments_in_round>" in screener.calls[0][0], "the screener sees what the summary could repeat"


def test_a_request_about_the_pr_itself_is_not_actionable():
    """harness-sdk #7323 round 0 asked to rebase with ``git rebase --onto``: no reviewer sees that in the diff and no
    patch can meet it. Linking an issue from a test changes a file, so that stays."""
    screen = rc.SCREEN_QUESTION["question"]
    assert (
        f"only asks for something done to the pull request rather than to the repository's files: {rc.PR_REQUESTS}"
        in (screen)
    )
    assert "if any part of it requests such a change, answer true" in screen, "not a request about the PR alone"
    assert "rebasing" in rc.PR_REQUESTS and "a test that refers to an issue" in rc.process_question("x")["question"]
    comment = rc.classify_questions()["criterion"]["question"]
    assert comment.startswith("Which criterion matches the comment's main request? Classify"), "comments as before"


def test_a_comment_that_fits_no_criterion_is_kept_and_linked(pr_clone, monkeypatch):
    """Evals #687 round 0: three of nine human requests (remove an example, shorten a docstring) fit none of the 14
    criteria; FineCR drops them, here they stay with no criterion."""
    labels, (_, _, linker), _ = _labeled(pr_clone, monkeypatch, criterion=rc.NO_CRITERION)

    kept = [c for _, comments in labels.acted_on() for c in comments]
    assert {c.feedback.id for c in kept} == {"h1", "s1"} and linker.calls, "linked like any other comment"
    assert {(c.criterion, c.category) for c in kept} == {(None, None)}


def test_a_comment_that_only_points_at_other_comments_is_not_actionable():
    """Harness-sdk #7155: "@strandly-the-agent Address the findings" passed the screener; with no criterion to drop
    it at, it would join the answer key."""
    assert 'only asks the author to act on other comments ("address the findings")' in rc.SCREEN_QUESTION["question"]


def test_uncertain_screener_answer_is_not_actionable(pr_clone, monkeypatch):
    labels, (_, classifier, linker), _ = _labeled(pr_clone, monkeypatch, screener_answer=Uncertain("unclear"))

    assert labels.acted_on() == [] and classifier.calls == [] and linker.calls == []
    assert {c.dropped for c in labels.rounds[0].comments} == {"not actionable"}


def test_link_without_candidates_asks_nothing():
    model = ScriptedModel(lambda s, q: {})
    link = rc.run_async(lambda: rc.link(model, "state", []))
    assert link.status == "not resolved" and not link.acted_on and model.calls == []


def test_link_drops_commits_when_the_status_is_not_resolved():
    model = ScriptedModel(lambda s, q: {"status": "not resolved", "commit_0": True})
    link = rc.run_async(lambda: rc.link(model, "state", ["abc"]))
    assert link.commits == [] and not link.acted_on


def test_measure_rounds_skips_large_diffs(pr_clone, monkeypatch):
    clone, c1, c_b, c2, merge = pr_clone
    rounds = [
        rc.ReviewRound(index=0, head_sha=c1, commits=[c1], later_commits=[c2, "f" * 40]),
        rc.ReviewRound(index=1, head_sha=c2, commits=[c_b, c2], later_commits=[]),
    ]
    monkeypatch.setattr(rc, "MAX_ROUND_DIFF_LINES", 4)
    monkeypatch.setattr(rc, "ensure_commit", _ensure_known(clone))

    rc.measure_rounds(rounds, clone, _git(clone, "rev-parse", f"{merge}^1"))

    assert (rounds[0].diff_lines, rounds[0].skipped) == (2, None)
    assert rounds[0].later_commits == [c2], "a state that can't be fetched is dropped"
    assert rounds[1].diff_lines == 5 and rounds[1].skipped == "diff over 4 lines"


def _ensure_known(clone):
    def ensure(repo, sha):
        subprocess.run(
            ["git", "-C", str(clone), "cat-file", "-e", f"{sha}^{{commit}}"], check=True, capture_output=True
        )

    return ensure


def test_inline_comments_use_the_line_at_the_commit_the_reviewer_saw():
    comment = _inline("i1", REVIEWER, "x", "c1", 5)
    comment.line, comment.original_line = 142, 145
    (item,) = rc.feedback_items(_record([_commit("c1", 0)], inline=[comment]))
    assert item.line == 145


def test_candidates_are_made_after_the_comment_and_include_files_the_pr_reverted(tmp_path):
    """c1 adds a.py and tmp.py; c2 fixes a.py (t=60); c3 deletes tmp.py, so the merged PR no longer changes it."""
    repo = tmp_path / "r"
    repo.mkdir()
    _git(tmp_path, "init", "-q", "-b", "main", str(repo))
    (repo / "README.md").write_text("x\n")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "base")
    (repo / "a.py").write_text("a\n")
    (repo / "tmp.py").write_text("t\n")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "c1")
    c1 = _git(repo, "rev-parse", "HEAD")
    (repo / "a.py").write_text("a2\n")
    _git(repo, "commit", "-q", "-am", "c2")
    c2 = _git(repo, "rev-parse", "HEAD")
    (repo / "tmp.py").unlink()
    _git(repo, "commit", "-q", "-am", "c3")
    c3 = _git(repo, "rev-parse", "HEAD")
    round_ = rc.ReviewRound(index=0, head_sha=c1, commits=[c1], later_commits=[c2, c3], pr_files=["a.py"])
    times = {c1: _at(0), c2: _at(60), c3: _at(90)}

    reply = rc.Feedback(
        id="r", kind="inline", author=REVIEWER, body="thanks", created_at=_at(70), anchor_sha=c1, path="a.py"
    )
    assert rc.link_candidates(reply, round_, repo, times) == ([], False), "c2 was committed before the reply"
    revert = reply.model_copy(update={"body": "drop tmp.py", "created_at": _at(5), "path": "tmp.py"})
    assert rc.link_candidates(revert, round_, repo, times) == ([c2, c3], False), "its own file and the PR's"


def test_step_diffs_cancel_out_main_merged_into_the_pr(tmp_path):
    """The PR (head h) merges main, which changed the PR's own file; the merge step must show no change."""
    repo = tmp_path / "r"
    repo.mkdir()
    _git(tmp_path, "init", "-q", "-b", "main", str(repo))
    (repo / "a.py").write_text("one\ntwo\nthree\nfour\n")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "base")
    _git(repo, "checkout", "-q", "-b", "pr")
    (repo / "a.py").write_text("ONE\ntwo\nthree\nfour\n")
    _git(repo, "commit", "-q", "-am", "pr change")
    head = _git(repo, "rev-parse", "HEAD")
    _git(repo, "checkout", "-q", "main")
    (repo / "a.py").write_text("one\ntwo\nthree\nFOUR from main\n")
    _git(repo, "commit", "-q", "-am", "main change")
    pre = _git(repo, "rev-parse", "HEAD")
    _git(repo, "checkout", "-q", "pr")
    _git(repo, "merge", "-q", "--no-edit", "main")
    merged = _git(repo, "rev-parse", "HEAD")
    (repo / "a.py").write_text("ONE\nTWO fix\nthree\nFOUR from main\n")
    _git(repo, "commit", "-q", "-am", "fix")
    fix = _git(repo, "rev-parse", "HEAD")
    round_ = rc.ReviewRound(index=0, head_sha=head, commits=[head], later_commits=[merged, fix], pr_files=["a.py"])

    rc.measure_rounds([round_], repo, pre)

    merge_step = _git(repo, "diff", round_.step_base(merged), merged)
    assert merge_step == "", "main's change is not the PR's"
    assert _changed(_git(repo, "diff", round_.step_base(fix), fix)) == ["-two", "+TWO fix"]
    assert rc.rebased_base(repo, pre, head, fix) != head
    assert _changed(_git(repo, "diff", rc.rebased_base(repo, pre, head, fix), fix)) == ["-two", "+TWO fix"]


def _changed(diff):
    return [line for line in diff.splitlines() if line[:1] in "+-" and line[:3] not in ("+++", "---")]


def test_a_force_pushed_step_with_a_conflicting_merge_keeps_the_prs_fix(tmp_path):
    """Head b was reviewed, then force-pushed away by an amended a (the fix in x.py), and a merges main, which
    conflicts with the PR's f.txt. The step diff from b to the merge must still show the x.py fix."""
    repo = tmp_path / "r"
    repo.mkdir()
    _git(tmp_path, "init", "-q", "-b", "main", str(repo))
    (repo / "f.txt").write_text("1\n")
    (repo / "x.py").write_text("a\n")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "base")
    main0 = _git(repo, "rev-parse", "HEAD")
    _git(repo, "checkout", "-q", "-b", "pr")
    (repo / "f.txt").write_text("pr\n")
    _git(repo, "commit", "-q", "-am", "pr")
    reviewed = _git(repo, "rev-parse", "HEAD")
    (repo / "x.py").write_text("fixed\n")
    _git(repo, "commit", "-q", "--amend", "-am", "pr, amended with the fix")
    _git(repo, "checkout", "-q", "main")
    (repo / "f.txt").write_text("main\n")
    _git(repo, "commit", "-q", "-am", "main change")
    pre = _git(repo, "rev-parse", "HEAD")
    _git(repo, "checkout", "-q", "pr")
    subprocess.run([*GIT, "-C", str(repo), "merge", "-q", "--no-edit", "main"], capture_output=True)
    (repo / "f.txt").write_text("pr and main\n")
    _git(repo, "commit", "-q", "-am", "merge main")
    merged = _git(repo, "rev-parse", "HEAD")
    assert _git(repo, "merge-base", reviewed, merged) == main0, "the reviewed head was force-pushed away"

    base = rc.rebased_base(repo, pre, reviewed, merged)

    assert _changed(_git(repo, "diff", base, merged, "--", "x.py")) == ["-a", "+fixed"]
    assert _git(repo, "diff", base, merged, "--", "f.txt") == "", "main's change and the conflict fix are left out"


def test_a_conflicting_rebase_from_a_force_pushed_head_never_takes_mains_merge_as_the_base(tmp_path):
    """Main's tip x is itself a merge commit; the reviewed head r is rebased onto x with a conflict. x is in
    ``r..sha`` but is main's, not the PR's, so the base falls back to r."""
    repo = tmp_path / "r"
    repo.mkdir()
    _git(tmp_path, "init", "-q", "-b", "main", str(repo))
    (repo / "f.txt").write_text("1\n")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "base")
    _git(repo, "checkout", "-q", "-b", "pr")
    (repo / "f.txt").write_text("pr\n")
    _git(repo, "commit", "-q", "-am", "pr")
    reviewed = _git(repo, "rev-parse", "HEAD")
    _git(repo, "checkout", "-q", "-b", "side", "main")
    (repo / "f.txt").write_text("side\n")
    _git(repo, "commit", "-q", "-am", "side")
    _git(repo, "checkout", "-q", "main")
    _git(repo, "merge", "-q", "--no-ff", "--no-edit", "side")
    x = _git(repo, "rev-parse", "HEAD")
    _git(repo, "checkout", "-q", "-b", "rebased")
    (repo / "f.txt").write_text("pr on side\n")
    _git(repo, "commit", "-q", "-am", "pr, rebased")
    sha = _git(repo, "rev-parse", "HEAD")

    assert rc.rebased_base(repo, x, reviewed, sha) == reviewed


def test_compliance_reads_paths_with_spaces_and_non_ascii_names(tmp_path):
    repo = tmp_path / "r"
    repo.mkdir()
    _git(tmp_path, "init", "-q", "-b", "main", str(repo))
    names = ["a.py", "my file.py", "café.py"]
    for name in names:
        (repo / name).write_text("start\n")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "c1")
    c1 = _git(repo, "rev-parse", "HEAD")
    for name in names:
        (repo / name).write_text(f"start\nfixed line in {name}\n")
    _git(repo, "commit", "-q", "-am", "fix")
    fix = _git(repo, "rev-parse", "HEAD")
    round_ = rc.ReviewRound(index=0, head_sha=c1, commits=[c1], later_commits=[fix], pr_files=names)
    general = rc.Feedback(id="g", kind="discussion", author=STRANDLY, body="b", created_at=_at(5), anchor_sha=c1)
    comment = rc.LabeledComment(feedback=general, link=rc.Link(status="resolved", commits=[fix], candidates=[fix]))

    result = rc.compliance(comment, round_, repo, fix, None)

    assert result is not None and result.fix_lines == 3
    assert result.kept_at_merge == 1.0, "each added line is looked up in its own file"


def test_general_comment_candidates_skip_steps_that_change_no_pr_file(tmp_path):
    repo = tmp_path / "r"
    repo.mkdir()
    _git(tmp_path, "init", "-q", "-b", "main", str(repo))
    (repo / "a.py").write_text("a\n")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "c1")
    c1 = _git(repo, "rev-parse", "HEAD")
    (repo / "notes.txt").write_text("n\n")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "unrelated")
    unrelated = _git(repo, "rev-parse", "HEAD")
    (repo / "a.py").write_text("a2\n")
    _git(repo, "commit", "-q", "-am", "fix")
    fix = _git(repo, "rev-parse", "HEAD")
    round_ = rc.ReviewRound(index=0, head_sha=c1, commits=[c1], later_commits=[unrelated, fix], pr_files=["a.py"])
    general = rc.Feedback(id="g", kind="discussion", author=REVIEWER, body="b", created_at=_at(5), anchor_sha=c1)

    candidates, _ = rc.link_candidates(general, round_, repo, {c1: _at(0), unrelated: _at(10), fix: _at(20)})

    assert candidates == [fix], "a step with no change to a PR file doesn't use up a candidate slot"


def _test_only_fix(tmp_path):
    """c1 adds a.py; later, ``other`` changes only notes.py and ``fix`` adds tests/test_a.py."""
    repo = tmp_path / "r"
    repo.mkdir()
    _git(tmp_path, "init", "-q", "-b", "main", str(repo))
    (repo / "a.py").write_text("def parse(x):\n    return x\n")
    (repo / "notes.py").write_text("n = 1\n")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "c1")
    c1 = _git(repo, "rev-parse", "HEAD")
    (repo / "notes.py").write_text("n = 2\n")
    _git(repo, "commit", "-q", "-am", "other")
    other = _git(repo, "rev-parse", "HEAD")
    (repo / "tests").mkdir()
    (repo / "tests" / "test_a.py").write_text("def test_parse_none():\n    assert parse(None) is None\n")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "fix")
    fix = _git(repo, "rev-parse", "HEAD")
    files = ["a.py", "notes.py", "tests/test_a.py"]
    round_ = rc.ReviewRound(index=0, head_sha=c1, commits=[c1], later_commits=[other, fix], pr_files=files)
    ask = rc.Feedback(
        id="i", kind="inline", author=STRANDLY, body="Add a test", created_at=_at(5), anchor_sha=c1, path="a.py"
    )
    return repo, round_, {c1: _at(0), other: _at(10), fix: _at(20)}, fix, ask


def test_an_inline_comment_can_be_resolved_in_another_of_the_prs_files(tmp_path):
    """A requested test lands in a test file (harness-sdk #7206's comment on _mime.py), and a fix asked for
    "elsewhere in the code" in another source file (evals #687 round 0, fixed in b215d452)."""
    repo, round_, times, fix, ask = _test_only_fix(tmp_path)
    other = round_.later_commits[0]

    candidates, _ = rc.link_candidates(ask, round_, repo, times)
    record = _record([_commit(round_.head_sha, 0)])
    state = rc.link_state(record, round_, rc.LabeledComment(feedback=ask), candidates, repo)

    assert candidates == [other, fix], "a step that changes another of the PR's files is a candidate too"
    assert "test_parse_none" in state and "+n = 2" in state


def test_compliance_counts_a_test_only_fix_of_an_inline_comment(tmp_path):
    repo, round_, _, fix, ask = _test_only_fix(tmp_path)
    comment = rc.LabeledComment(feedback=ask, link=rc.Link(status="resolved", commits=[fix], candidates=[fix]))

    result = rc.compliance(comment, round_, repo, fix, None)

    assert result is not None and (result.fix_lines, result.kept_at_merge) == (2, 1.0)


def test_a_force_pushed_head_committed_before_the_comment_is_not_a_candidate(tmp_path, monkeypatch):
    round_ = rc.ReviewRound(index=0, head_sha="h", commits=["h"], later_commits=["old", "new"], pr_files=["a.py"])
    pushed = {"old": _at(10), "new": _at(30)}
    monkeypatch.setattr(rc, "commit_date", lambda clone, sha: pushed[sha])
    monkeypatch.setattr(rc, "_step_files", lambda clone, round_, sha, paths: {"a.py"})
    reply = rc.Feedback(id="r", kind="discussion", author=REVIEWER, body="b", created_at=_at(20), anchor_sha="h")

    assert rc.link_candidates(reply, round_, tmp_path, {}) == (["new"], False)


def test_an_inline_reply_sees_every_earlier_comment_in_its_thread():
    record = _record(
        [_commit("c1", 0)],
        inline=[
            _inline("i1", REVIEWER, "Handle None", "c1", 1),
            _inline("i2", AUTHOR, "Which None?", "c1", 2, reply_to="i1"),
            _inline("i3", REVIEWER, "parse(None)", "c1", 3, reply_to="i1"),
        ],
    )
    (round_,) = rc.extract_rounds(record)
    third = next(c for c in round_.comments if c.feedback.id == "i3")
    assert third.feedback.thread == ["rev: Handle None", "dev: Which None?"]


def test_discussion_is_placed_by_force_pushed_head_times_and_never_dropped():
    record = _record(
        [_commit("c2", 100)],
        reviews=[
            Review(id="r1", author=REVIEWER, state="COMMENTED", body="b1", submitted_at=_at(50), commit_sha="gone")
        ],
        discussion=[
            IssueComment(id="early", author=REVIEWER, body="before any head", created_at=_at(1)),
            IssueComment(id="d", author=REVIEWER, body="Re-reviewed at gone", created_at=_at(30)),
        ],
    )

    rounds = rc.extract_rounds(record, head_times={"gone": _at(20)})

    placed = {c.feedback.id: r.head_sha for r in rounds for c in r.comments}
    assert placed == {"r1": "gone", "d": "gone", "early": "gone"}, "pushed at 20, so the comment at 30 is on it"


def test_a_comment_whose_labeling_keeps_failing_is_dropped_not_the_pr(pr_clone, monkeypatch):
    clone, c1, c_b, c2, merge = pr_clone
    monkeypatch.setattr(rc, "ensure_clone", lambda repo, clones: clone)
    record = _record(
        [_commit(c1, 0), _commit(c_b, 30), _commit(c2, 60)],
        inline=[_inline("h1", REVIEWER, "parse(None) crashes", c1, 10), _inline("h2", REVIEWER, "flaky one", c1, 11)],
        files=["a.py", "b.py"],
        merge_sha=merge,
    )
    calls = []

    def screen(state, questions):
        calls.append(state)
        if _own_text(state) == "flaky one":
            raise RuntimeError("throttled")
        return {"actionable": False}

    model = ScriptedModel(screen)
    labels = rc.label_record(record, clone.parent / "clones", rc.Labelers(model, model, model), modern_ref=None)

    dropped = {c.feedback.id: c.dropped for c in labels.rounds[0].comments}
    assert dropped == {"h1": "not actionable", "h2": "labeling failed"}
    assert sum(_own_text(s) == "flaky one" for s in calls) == rc.LABEL_ATTEMPTS


def _own_text(state):
    return state.split("<text>\n", 1)[1].split("\n</text>", 1)[0]


def test_strandly_reporting_its_own_fix_is_not_review():
    record = _record(
        [_commit("c1", 0)],
        inline=[
            _inline("s1", STRANDLY, "Fixed in 9faf26f. Both now keep it.", "c1", 5),
            _inline("s2", STRANDLY, "**Important**: races", "c1", 6),
        ],
    )
    (round_,) = rc.extract_rounds(record)
    assert {c.feedback.id: c.dropped for c in round_.comments} == {"s1": "Strandly reporting its own fix", "s2": None}


@pytest.mark.parametrize(
    ("body", "fix_report"),
    [
        ("Checked in 2cc7db9: the test is now split", True),
        ("Confirmed and fixed in 0d4e5e5. A test resolves", True),
        ("@nhungbi Done in `cc191228e`, all three:", True),
        ("@nhungbi @Unshure Done in `ea2f6fd66`, `d75338406`", True),
        ("@yonib05 done in b16f3d5c3: the retry", True),
        ("Resolved in 529bb6854. The test now compares", True),
        ("Removed in `e6feb70f3`. The model still checks", True),
        ("Reverted in `e6feb70f3`.", True),
        ("Added the comment at both call sites in 4cdf89e.", True),
        ("@nhungbi Updated in `7e6aefeaa`. The Python sentences", True),
        ("Pushed `3023ade94` after an API bar-raiser pass.", True),
        ("This is fixed at `8cd8658`. The `case_summary` call", True),
        ("Good catch. Fixed in 7768fd6ca: `_CONNECT_TIMEOUTS`", True),
        ("Mostly resolved by the rescope in `c9acba0`.", True),
        ("**Important**: the change added in `abc1234` breaks parse()", False),
        ("I checked this on 13d51059a. It still fails on None.", False),
        ("**Approve.** @nhungbi both findings are fixed at `fdc1655`. Two nits:", False),
        ("Fixed the typo? Please also rename it.", False),
    ],
)
def test_fix_report_forms(body, fix_report):
    assert bool(rc._FIX_REPORT.match(body)) is fix_report
