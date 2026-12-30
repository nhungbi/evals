from datetime import datetime, timezone

import pytest

from strands_evals._async import run_async
from strands_evals.experimental.pr_datasets import address_review as ar
from strands_evals.experimental.pr_datasets import reports, splits
from strands_evals.experimental.pr_datasets import review_cases as rv
from strands_evals.experimental.pr_datasets.fix_cases import FixCase, FixGrade
from strands_evals.experimental.pr_datasets.records import Author, AuthorType, Commit, PullRequestRecord
from strands_evals.experimental.pr_datasets.review_comments import (
    Feedback,
    LabeledComment,
    Link,
    ReviewLabels,
    ReviewRound,
)
from tests.strands_evals.experimental.pr_datasets.decision_fakes import Decider

CUTOFF = datetime(2026, 12, 10, tzinfo=timezone.utc)


def _pr(number, day, author=AuthorType.HUMAN, related=()):
    when = datetime(2026, 12, day, tzinfo=timezone.utc)
    return PullRequestRecord(
        repo="o/r",
        number=number,
        url="u",
        title=f"PR {number}",
        body="",
        author=Author(login="a", type=author),
        created_at=when,
        merged_at=when,
        base_ref="main",
        base_sha="b",
        head_sha="h",
        related_prs=list(related),
    )


def test_split_by_date_strandly_to_training_and_related_groups_together():
    records = [
        _pr(1, 5),
        _pr(2, 15),
        _pr(3, 16, author=AuthorType.STRANDLY),
        _pr(4, 17, related=[5]),
        _pr(5, 18, related=[4, 6]),
        _pr(6, 2, related=[5]),
        _pr(7, 20, related=[99]),
    ]

    decisions = splits.assign_splits(records, CUTOFF)

    assert {n: decisions[("o/r", n)].split for n in range(1, 8)} == {
        1: "train",
        2: "test",
        3: "train",
        4: "train",
        5: "train",
        6: "train",
        7: "test",
    }
    assert decisions[("o/r", 3)].reason == "written by Strandly"
    assert decisions[("o/r", 4)].reason == "related PR #6: merged on or before 2026-12-10"
    assert decisions[("o/r", 4)].group == [4, 5, 6] and decisions[("o/r", 7)].group == [7]


def test_a_pr_public_before_the_cutoff_goes_to_training_even_if_merged_after():
    opened_early, early_commit, clean = _pr(1, 15), _pr(2, 15), _pr(3, 15)
    opened_early.created_at = datetime(2026, 11, 30, tzinfo=timezone.utc)
    early_commit.commits = [Commit(sha="s", committed_at=datetime(2026, 11, 17, tzinfo=timezone.utc), message="m")]

    decisions = splits.assign_splits([opened_early, early_commit, clean], CUTOFF)

    assert decisions[("o/r", 1)].reason == "opened on or before 2026-12-10"
    assert decisions[("o/r", 2)].reason == "has a commit from on or before 2026-12-10"
    assert (decisions[("o/r", 3)].split, decisions[("o/r", 3)].reason) == (
        "test",
        "opened and first committed after 2026-12-10",
    )


def test_a_human_pr_with_strandly_commits_goes_to_training():
    record = _pr(1, 15)
    record.strandly_commits = True
    decision = splits.assign_splits([record], CUTOFF)[("o/r", 1)]
    assert (decision.split, decision.reason) == ("train", "Strandly wrote or co-authored a commit")


def test_case_split_needs_the_pr_side_the_case_gate_and_a_clean_memorization_check():
    test_side = splits.SplitDecision(repo="o/r", pr=1, split="test", reason="r")
    clean = splits.MemorizationCheck(case_id="c", severity="weak", probes=[])
    strong = clean.model_copy(update={"severity": "strong"})
    assert splits.case_split(test_side, True, clean) == "test"
    assert splits.case_split(test_side, True, None) == "train"
    assert splits.case_split(test_side, True, strong) == "train"
    assert splits.case_split(test_side, False, clean) == "train"
    assert splits.case_split(test_side.model_copy(update={"split": "train"}), True, clean) == "train"


class Scripted:
    def __init__(self, **replies):
        self.replies = {k: list(v) for k, v in replies.items()}
        self.calls = []

    async def __call__(self, system, prompt, output, tools):
        self.calls.append((output.__name__, prompt))
        return output.model_validate(self.replies[output.__name__].pop(0))


def test_check_memorization_takes_the_strongest_rating_and_hides_gold_from_the_target():
    target = Scripted(_Answer=[{"answer": "no idea"}, {"answer": "if x is None: return None"}])
    judge = Decider({"severity": "none"}, {"severity": "strong"})

    check = run_async(
        lambda: splits.check_memorization(
            target, judge, "c", "o/r", 4, "Fix parse", gold="+    if x is None:", statement="parse(None) crashes"
        )
    )

    assert check.severity == "strong" and check.contaminated
    assert [p.name for p in check.probes] == ["pr", "statement"]
    assert all("if x is None" not in prompt for _, prompt in target.calls)
    assert "+    if x is None:" in judge.calls[1][0] and judge.calls[1][1] == ["severity"]


def test_probes_skip_the_statement_when_there_is_none():
    assert [name for name, _ in splits.probes("o/r", 1, "t", None, "ask")] == ["pr"]


# --- Reports ---------------------------------------------------------------------------------


def _fix(case_id, tags=(), author=AuthorType.HUMAN, construction="pre-merge"):
    return FixCase.model_construct(case_id=case_id, tags=list(tags), pr_author_type=author, construction=construction)


def test_fix_report_by_tag_author_and_construction():
    cases = [
        _fix("a", ["B3"]),
        _fix("b", ["B3"], construction="code-mapping"),
        _fix("c", author=None),
        _fix("d"),
        _fix("e", ["port"]),
    ]
    grades = {
        "a": FixGrade(passed=True, score=1.0, fail_to_pass_passed=1, pass_to_pass_passed=1),
        "b": FixGrade(passed=False, score=0.5, fail_to_pass_passed=1, pass_to_pass_passed=0),
        "c": FixGrade(passed=False, score=0.0, fail_to_pass_passed=0, pass_to_pass_passed=0),
        "e": FixGrade(passed=True, score=1.0, fail_to_pass_passed=1, pass_to_pass_passed=1),
    }

    report = reports.fix_report(cases, grades)

    assert (report.overall.cases, report.overall.passed, report.overall.mean_score) == (3, pytest.approx(1 / 3), 0.5)
    assert report.by_tag["B3"].passed == 0.5 and report.by_tag["untagged"].cases == 1
    assert set(report.by_author) == {"human", "untagged"} and report.by_construction["code-mapping"].cases == 1
    assert (report.ports.cases, report.ports.passed) == (1, 1.0) and "port" not in report.by_tag, "its own task type"


def test_fix_report_clean_leaves_out_flaw_tags():
    cases = [
        _fix("a", ["B3"]),
        _fix("b", ["underspecified"]),
        _fix("c", ["B2", "B2-private"]),
        _fix("d", ["test-scope"]),
    ]
    grades = {
        k: FixGrade(passed=k == "a", score=float(k == "a"), fail_to_pass_passed=0, pass_to_pass_passed=0)
        for k in "abcd"
    }

    report = reports.fix_report(cases, grades)

    assert (report.overall.cases, report.overall.passed) == (4, 0.25)
    assert (report.clean.cases, report.clean.passed) == (1, 1.0), "B3 alone isn't a flaw"


def test_review_report_macro_averages_overall_defects_and_criteria():
    def grade(recall, precision, defect=None, criterion=None):
        score = rv.Score(correct=recall == 1.0, recall=recall, precision=precision)
        return rv.Grade(
            score=rv.CaseScore(case_id="x", overall=score, defects=defect, by_criterion=criterion or {}),
            match=rv.MatchResult(raised=[], matches={}),
        )

    full = rv.Score(correct=True, recall=1.0, precision=1.0)
    grades = [grade(1.0, 1.0, defect=full, criterion={"Naming clarity": full}), grade(0.0, 0.0), grade(None, 0.5)]

    report = reports.review_report(grades)

    assert (report.overall.recall, report.overall.precision, report.overall.cases) == (0.5, 0.5, 2)
    assert report.overall.without_issues == 1
    assert report.defects.cases == 1 and report.by_criterion["Naming clarity"].correct_rate == 1.0


def test_address_report_keeps_push_back_apart():
    def case(case_id, push_back=False):
        return ar.AddressCase.model_construct(case_id=case_id, push_back=push_back)

    def res(rsr, correct, by=None):
        return ar.Resolution(rsr=rsr, correct=correct, destructive=False, resolved_comments=[], by_criterion=by or {})

    grades = {
        "a": ar.AddressGrade(solved=True, resolution=res(1.0, True, {"C1": (1.0, True)})),
        "b": ar.AddressGrade(solved=False, resolution=res(1.0, True, {"C1": (0.5, False)})),
        "p": ar.AddressGrade(solved=True, push_back=True),
    }

    report = reports.address_report([case("a"), case("b"), case("p", push_back=True)], grades)

    assert (report.overall.cases, report.overall.solved_rate, report.overall.correct_rate) == (2, 0.5, 1.0)
    assert report.by_criterion["C1"].mean_rsr == 0.75 and report.by_criterion["C1"].correct_rate == 0.5
    assert report.push_back.cases == 1 and report.push_back.passed == 1.0

    grades["q"] = ar.AddressGrade(solved=False, judge_error="bad answer")
    with_error = reports.address_report([case("a"), case("b"), case("q"), case("p", push_back=True)], grades)
    assert (with_error.overall.cases, with_error.judge_errors) == (2, 1), "a judge error is counted apart"


def test_online_report_counts_screened_linked_comments_in_used_rounds():
    def comment(author_type, severity, acted, criterion="Naming clarity"):
        feedback = Feedback(
            id="x",
            kind="inline",
            author=Author(login="a", type=author_type),
            body="b",
            created_at=CUTOFF,
            anchor_sha="h",
            severity=severity,
        )
        link = Link(
            status="resolved" if acted else "not resolved",
            commits=["c"] if acted else [],
            candidates=[] if acted is None else ["c"],
        )
        # A comment the linker never saw (no link, e.g. its labeling failed) isn't counted.
        return LabeledComment(feedback=feedback, actionable=True, criterion=criterion, link=link if criterion else None)

    used = ReviewRound(
        index=0,
        head_sha="h",
        commits=["h"],
        later_commits=[],
        comments=[
            comment(AuthorType.STRANDLY, "important", True),
            comment(AuthorType.STRANDLY, "suggestion", False),
            comment(AuthorType.STRANDLY, None, True),
            comment(AuthorType.STRANDLY, "suggestion", None),
            comment(AuthorType.HUMAN, None, True),
            comment(AuthorType.HUMAN, None, True, criterion=None),
        ],
    )
    skipped = used.model_copy(update={"skipped": "diff over 1000 lines"})
    labels = ReviewLabels(
        repo="o/r", pr=1, title="t", author=Author(login="a"), merged_at=CUTOFF, rounds=[used, skipped]
    )

    report = reports.online_report([labels])

    assert (report.strandly.actionable, report.strandly.acted_on, report.strandly.no_candidate) == (3, 2, 1)
    assert report.strandly_by_severity["suggestion"].rate == 0.0 and "unlabeled" in report.strandly_by_severity
    assert (report.human.actionable, report.human.rate) == (1, 1.0)
    assert report.model_dump()["strandly"]["rate"] == 2 / 3, "the rate is in the saved report"


def test_by_split_groups_items():
    assert reports.by_split([1, 2, 3], lambda n: "test" if n == 2 else "train") == {"test": [2], "train": [1, 3]}


def test_a_date_only_cutoff_includes_that_day():
    cutoff = splits.parse_cutoff("2026-12-10")
    records = [_pr(1, 10), _pr(2, 11)]
    records[0].merged_at = datetime(2026, 12, 10, 19, 4, tzinfo=timezone.utc)
    decisions = splits.assign_splits(records, cutoff)
    assert decisions[("o/r", 1)].split == "train" and decisions[("o/r", 1)].reason == "merged on or before 2026-12-10"
    assert decisions[("o/r", 2)].split == "test"
    assert splits.parse_cutoff("2026-12-10T12:00").tzinfo == timezone.utc
    assert splits.parse_cutoff("2028-02") == splits.parse_cutoff("2028-02-29"), "a month means its last day"
    with pytest.raises(ValueError, match="timezone-aware"):
        splits.assign_splits(records, datetime(2026, 12, 10))


def test_empty_reports_say_no_data():
    assert reports.fix_report([], {}).overall.passed is None
    assert reports.address_report([], {}).overall.model_dump() == {
        "cases": 0,
        "solved_rate": None,
        "correct_rate": None,
        "mean_rsr": None,
    }
    assert reports.review_report([]).overall.precision is None
