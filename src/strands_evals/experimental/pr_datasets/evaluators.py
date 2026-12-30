"""strands-evals evaluators for the three task types, so an ``Experiment`` or the ``Optimizer`` grades agents on the
cases this pipeline builds, each made a ``Case`` with ``to_case()``.

Each evaluator wraps its task's grader and keeps the whole grade in ``EvaluationOutput.metadata`` for ``reports``.
An output the agent got wrong (not a patch, not a list of comments) scores 0. A failure of the grading itself (a
container that doesn't run, a judge whose answer stays malformed) raises, so the optimizer judges the saved output
again instead of scoring it.
"""

import threading
from pathlib import Path
from typing import Any, Literal

from pydantic import ValidationError
from strands.decisions import DecisionModel

from ..._async import run_async
from ...evaluators.evaluator import Evaluator
from ...types.evaluation import EvaluationData, EvaluationOutput
from .address_review import AddressCase, AgentResponse, grade_address
from .environment import ContainerRuntime
from .fix_cases import FixCase, grade_fix
from .review_cases import (
    MAX_GENERATED_COMMENTS,
    CommentJudge,
    GeneratedComment,
    ReviewCase,
    checkout,
    checkout_head,
    grade_review,
)

ReviewMetric = Literal["recall", "correct", "precision", "judged_precision"]

_CHECKOUTS = threading.Lock()
"""A case's evaluators run at once, and two of them would write one checkout at the same time."""


class FixTestsEvaluator(Evaluator[dict[str, str], str]):
    """Runs a fix or port case's hidden tests on the agent's patch (``grade_fix``).

    ``actual_output`` is the patch, a diff from the case's start commit. The score is the training partial credit
    (the share of fail-to-pass tests passing times the share of pass-to-pass tests still passing); the case passes
    when every test does, the test-set rule.
    """

    def __init__(self, runtime: ContainerRuntime, timeout: float = 3600, name: str | None = None):
        super().__init__(name=name or "fix_tests")
        self._runtime = runtime
        self.timeout = timeout

    def evaluate(self, evaluation_case: EvaluationData[dict[str, str], str]) -> list[EvaluationOutput]:
        case = FixCase.from_case(evaluation_case)
        patch = evaluation_case.actual_output
        if not isinstance(patch, str):
            return [_wrong_output("the output isn't a patch")]
        grade = grade_fix(case, patch, self._runtime, self.timeout)
        reason = (
            f"{grade.fail_to_pass_passed}/{len(case.fail_to_pass)} fail-to-pass and "
            f"{grade.pass_to_pass_passed}/{len(case.pass_to_pass)} pass-to-pass tests pass"
            if grade.applied
            else "the patch didn't apply, or the tests gave no report"
        )
        return [EvaluationOutput(score=grade.score, test_pass=grade.passed, reason=reason, metadata=grade.model_dump())]


class ReviewEvaluator(Evaluator[dict[str, str], list[dict[str, Any]]]):
    """Matches the agent's review to a review case's issues (``grade_review``) and scores one of FineCR's measures.

    ``actual_output`` is a list of comments, each ``{"body", "path", "line"}`` (no path or line for a general comment);
    only the first 10 count. ``metric`` is ``recall`` (the share of issues raised), ``correct`` (1 when every issue
    is raised), ``precision`` (the share of comments that raise an issue) or ``judged_precision``, which also counts
    unmatched comments the right-or-wrong ``judge`` accepts. Each instance grades on its own, so scoring two metrics
    runs the matcher twice. The case passes when the metric is 1.

    With ``work``, the matcher and the judge read the round's head, checked out as ``review-cases`` lays it out
    (``work/clones``, ``work/checkouts/<case_id>``); the judge needs it.
    """

    def __init__(
        self,
        matcher: DecisionModel,
        metric: ReviewMetric = "recall",
        judge: CommentJudge | None = None,
        work: Path | None = None,
        name: str | None = None,
    ):
        if metric == "judged_precision" and (judge is None or work is None):
            raise ValueError("judged_precision needs the right-or-wrong judge and a work directory for the checkout")
        super().__init__(name=name or f"review_{metric}")
        self._matcher = matcher
        self._judge = judge if metric == "judged_precision" else None
        self._work = work
        self.metric = metric

    def evaluate(self, evaluation_case: EvaluationData[dict[str, str], list[dict[str, Any]]]) -> list[EvaluationOutput]:
        case = ReviewCase.from_case(evaluation_case)
        try:
            comments = [GeneratedComment.model_validate(c) for c in evaluation_case.actual_output or []]
        except (TypeError, ValidationError):
            return [_wrong_output("the output isn't a list of review comments")]
        tree = None
        if self._work is not None:
            with _CHECKOUTS:
                tree = checkout(case, self._work / "clones", self._work / "checkouts" / case.case_id)
        grade = run_async(lambda: grade_review(self._matcher, case, comments, tree, self._judge))
        overall = grade.score.overall
        value = {
            "recall": overall.recall,
            "correct": float(overall.correct),
            "precision": overall.precision,
            "judged_precision": overall.judged_precision,
        }[self.metric]
        if value is None:  # grade_review needs issues to grade, and this evaluator has a judge for judged precision
            raise ValueError(f"case=<{case.case_id}> | no {self.metric}")
        counted = len(comments[:MAX_GENERATED_COMMENTS])
        reason = f"{len(grade.match.raised)} of {len(case.issues)} issues raised by {counted} comments"
        return [EvaluationOutput(score=value, test_pass=value == 1.0, reason=reason, metadata=grade.model_dump())]


class AddressEvaluator(Evaluator[dict[str, object], dict[str, str]]):
    """Grades the agent's patch and reply on an address-review case (``grade_address``).

    ``actual_output`` is ``{"patch": ..., "reply": ...}`` (``AgentResponse``), the patch a diff from the round's head.
    The score is RSR, the share of the checklist the patch meets; a push-back case scores 1 when the patch is empty
    and the reply says why the comment is wrong. The case passes when it is solved, which also needs its resolution
    tests, if any, to pass on ``runtime``. With ``work``, the judge also reads the head's code around the changes.
    """

    def __init__(
        self,
        judge: DecisionModel,
        runtime: ContainerRuntime | None = None,
        work: Path | None = None,
        name: str | None = None,
    ):
        super().__init__(name=name or "address_review")
        self._judge = judge
        self._runtime = runtime
        self._work = work

    def evaluate(self, evaluation_case: EvaluationData[dict[str, object], dict[str, str]]) -> list[EvaluationOutput]:
        case = AddressCase.from_case(evaluation_case)
        try:
            response = AgentResponse.model_validate(evaluation_case.actual_output or {})
        except ValidationError:
            return [_wrong_output("the output isn't {'patch', 'reply'}")]
        tree = None
        if self._work is not None:
            with _CHECKOUTS:
                dest = self._work / "checkouts" / case.case_id
                tree = checkout_head(case.repo, case.head_sha, self._work / "clones", dest)
        grade = run_async(lambda: grade_address(self._judge, case, response, tree, self._runtime))
        if grade.judge_error is not None:
            raise RuntimeError(f"case=<{case.case_id}> | the judge's answer stayed malformed: {grade.judge_error}")
        if grade.resolution is not None:
            score = grade.resolution.rsr
            reason = f"{len(grade.resolution.resolved_comments)} of {len(case.comments)} comments resolved"
            if grade.tests is not None:
                reason += f"; resolution tests {'pass' if grade.tests.passed else 'fail'}"
        else:
            score = float(grade.solved)
            reason = grade.reason or ("pushed back" if grade.solved else "didn't push back")
        return [EvaluationOutput(score=score, test_pass=grade.solved, reason=reason, metadata=grade.model_dump())]


def _wrong_output(reason: str) -> EvaluationOutput:
    return EvaluationOutput(score=0.0, test_pass=False, reason=reason)
