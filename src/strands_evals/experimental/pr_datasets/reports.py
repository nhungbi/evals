"""Reports per the plan's component 21, each split into the held-out test set and training.

- **Fix:** pass rate (all tests pass) and mean partial-credit score, overall and for clean cases (no
  ``FLAW_TAGS`` tag), by tag, PR author type and how the start state was built; port cases on their own.
- **Review:** CorrectRate, recall, strict and judge-checked precision, for all kept comments and for
  defects only, and by criterion (FineCR's metrics, macro over cases).
- **Address review:** solved rate, CorrectRate and mean RSR, by criterion; push-back cases on their own.
- **Online:** the share of Strandly's actionable comments developers acted on, by Strandly's severity
  label (Martian's online metric), with human reviewers' rate next to it.
"""

from collections import defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import TypeVar

from pydantic import BaseModel, Field, computed_field

from .address_review import AddressCase, AddressGrade
from .fix_cases import FLAW_TAGS, FixCase, FixGrade
from .records import AuthorType
from .review_cases import Grade, Score, Summary, summarize
from .review_comments import Compliance, ReviewLabels
from .splits import Split

K = TypeVar("K")


class Rate(BaseModel):
    cases: int
    passed: float | None
    mean_score: float | None = None


class FixReport(BaseModel):
    """Every rate but ``ports`` covers fix cases only, since a port is its own task type (``FixCase.task``).
    ``clean`` leaves out cases with a ``FLAW_TAGS`` tag, which ``overall`` counts."""

    overall: Rate
    clean: Rate
    ports: Rate
    by_tag: dict[str, Rate] = Field(default_factory=dict)
    by_author: dict[str, Rate] = Field(default_factory=dict)
    by_construction: dict[str, Rate] = Field(default_factory=dict)


def fix_report(cases: Sequence[FixCase], grades: Mapping[str, FixGrade]) -> FixReport:
    """Over the cases that have a grade; a case with several tags counts under each."""
    graded = [(c, grades[c.case_id]) for c in cases if c.case_id in grades and c.task == "fix"]
    ports = [(c, grades[c.case_id]) for c in cases if c.case_id in grades and c.task == "port"]

    def rate(items: Sequence[tuple[FixCase, FixGrade]]) -> Rate:
        n = len(items)
        return Rate(
            cases=n,
            passed=sum(g.passed for _, g in items) / n if n else None,
            mean_score=sum(g.score for _, g in items) / n if n else None,
        )

    by_tag: dict[str, list[tuple[FixCase, FixGrade]]] = defaultdict(list)
    for item in graded:
        for tag in item[0].tags or ["untagged"]:
            by_tag[tag].append(item)
    return FixReport(
        overall=rate(graded),
        clean=rate([item for item in graded if not FLAW_TAGS.intersection(item[0].tags)]),
        ports=rate(ports),
        by_tag={k: rate(v) for k, v in sorted(by_tag.items())},
        by_author={k: rate(v) for k, v in _group(graded, lambda i: author_label(i[0].pr_author_type)).items()},
        by_construction={k: rate(v) for k, v in _group(graded, lambda i: i[0].construction).items()},
    )


class ReviewReport(BaseModel):
    overall: Summary
    defects: Summary
    by_criterion: dict[str, Summary] = Field(default_factory=dict)


def review_report(grades: Sequence[Grade]) -> ReviewReport:
    by_criterion: dict[str, list[Score]] = defaultdict(list)
    for grade in grades:
        for criterion, score in grade.score.by_criterion.items():
            by_criterion[criterion].append(score)
    return ReviewReport(
        overall=summarize([g.score.overall for g in grades]),
        defects=summarize([g.score.defects for g in grades if g.score.defects is not None]),
        by_criterion={k: summarize(v) for k, v in sorted(by_criterion.items())},
    )


class AddressSummary(BaseModel):
    cases: int
    solved_rate: float | None
    correct_rate: float | None
    mean_rsr: float | None


class CriterionRSR(BaseModel):
    """Per criterion, RRSJ only: resolution tests belong to the whole case."""

    cases: int
    correct_rate: float
    mean_rsr: float


class AddressReport(BaseModel):
    """``judge_errors``: graded cases left out of every rate because the judge's answer stayed malformed."""

    overall: AddressSummary
    by_criterion: dict[str, CriterionRSR] = Field(default_factory=dict)
    push_back: Rate | None = None
    judge_errors: int = 0


def address_report(cases: Sequence[AddressCase], grades: Mapping[str, AddressGrade]) -> AddressReport:
    graded = [(c, grades[c.case_id]) for c in cases if c.case_id in grades]
    judge_errors = sum(g.judge_error is not None for _, g in graded)
    graded = [(c, g) for c, g in graded if g.judge_error is None]
    normal = [(g, g.resolution) for c, g in graded if not c.push_back and g.resolution is not None]
    pushed = [g for c, g in graded if c.push_back]
    n = len(normal)
    overall = AddressSummary(
        cases=n,
        solved_rate=sum(g.solved for g, _ in normal) / n if n else None,
        correct_rate=sum(r.correct for _, r in normal) / n if n else None,
        mean_rsr=sum(r.rsr for _, r in normal) / n if n else None,
    )
    per: dict[str, list[tuple[float, bool]]] = defaultdict(list)
    for _, r in normal:
        for criterion, value in r.by_criterion.items():
            per[criterion].append(value)
    by_criterion = {
        k: CriterionRSR(
            cases=len(v), correct_rate=sum(ok for _, ok in v) / len(v), mean_rsr=sum(x for x, _ in v) / len(v)
        )
        for k, v in sorted(per.items())
    }
    push_back = Rate(cases=len(pushed), passed=sum(g.solved for g in pushed) / len(pushed)) if pushed else None
    return AddressReport(overall=overall, by_criterion=by_criterion, push_back=push_back, judge_errors=judge_errors)


class ActedOn(BaseModel):
    """``no_candidate``: actionable comments with no later commit that could act on them (the round's last
    head, or no later change to their file). They can't be acted on in the data, so the rate leaves them out."""

    actionable: int
    acted_on: int
    no_candidate: int = 0

    @computed_field  # type: ignore[prop-decorator]
    @property
    def rate(self) -> float | None:
        return self.acted_on / self.actionable if self.actionable else None


class ComplianceSummary(BaseModel):
    """Means over acted-on Strandly comments of the plan's compliance measures (``review_comments.Compliance``)."""

    comments: int
    mean_fix_lines: float
    mean_kept_at_merge: float | None
    mean_kept_on_main: float | None


class OnlineReport(BaseModel):
    """A flat Strandly acted-on rate across severities hints at blind compliance (Martian's planned check)."""

    strandly: ActedOn
    strandly_by_severity: dict[str, ActedOn] = Field(default_factory=dict)
    human: ActedOn
    strandly_compliance: ComplianceSummary | None = None


def online_report(labels: Iterable[ReviewLabels]) -> OnlineReport:
    """Acted-on rates over comments in used rounds that were screened actionable, fit a criterion and had a
    later commit to link (actionable comments that fit no criterion are dropped before linking, so not counted;
    those with no candidate are counted apart, as ``no_candidate``)."""
    counts: dict[str, list[int]] = defaultdict(lambda: [0, 0, 0])
    compliance: list[Compliance] = []
    for record in labels:
        for round_ in record.rounds:
            if round_.skipped:
                continue
            for c in round_.comments:
                if not c.actionable or c.link is None or c.link.status is None:  # no status: never linked
                    continue
                if c.compliance is not None:
                    compliance.append(c.compliance)
                keys = ["human"]
                if c.feedback.author.type == AuthorType.STRANDLY:
                    keys = ["strandly", f"strandly:{c.feedback.severity or 'unlabeled'}"]
                for key in keys:
                    if not c.link.candidates:
                        counts[key][2] += 1
                        continue
                    counts[key][0] += 1
                    counts[key][1] += c.link.acted_on

    def acted(key: str) -> ActedOn:
        actionable, acted_on, no_candidate = counts.get(key, [0, 0, 0])
        return ActedOn(actionable=actionable, acted_on=acted_on, no_candidate=no_candidate)

    severities = sorted(k.split(":", 1)[1] for k in counts if k.startswith("strandly:"))
    return OnlineReport(
        strandly=acted("strandly"),
        strandly_by_severity={s: acted(f"strandly:{s}") for s in severities},
        human=acted("human"),
        strandly_compliance=_compliance(compliance),
    )


def _compliance(items: Sequence[Compliance]) -> ComplianceSummary | None:
    if not items:
        return None
    merge = [c.kept_at_merge for c in items if c.kept_at_merge is not None]
    main = [c.kept_on_main for c in items if c.kept_on_main is not None]
    return ComplianceSummary(
        comments=len(items),
        mean_fix_lines=sum(c.fix_lines for c in items) / len(items),
        mean_kept_at_merge=sum(merge) / len(merge) if merge else None,
        mean_kept_on_main=sum(main) / len(main) if main else None,
    )


def by_split(items: Iterable[K], split_of: Callable[[K], Split]) -> dict[Split, list[K]]:
    """Group cases or grades by split, so each report is made once per side."""
    grouped: dict[Split, list[K]] = {"test": [], "train": []}
    for item in items:
        grouped[split_of(item)].append(item)
    return grouped


def _group(items: Iterable[K], key: Callable[[K], str]) -> dict[str, list[K]]:
    grouped: dict[str, list[K]] = defaultdict(list)
    for item in items:
        grouped[key(item)].append(item)
    return dict(sorted(grouped.items()))


def author_label(author_type: AuthorType | None) -> str:
    return author_type.value if author_type else "untagged"
