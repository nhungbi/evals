"""Judges that screen fix cases for issue clarity and test scope, as ``strands.decisions`` questions.

Each judge is a ``DecisionModel``: an ``LLMDecisionModel`` over any Strands model (``llm_judge``),
or a System One backend such as ``DecisionsAPIDecisionModel`` or ``SageMakerDecisionModel``, which
also reports per-answer probabilities. Each judge sees the problem statement, the source patch and
the test patch, as in SWE-rebench V2's "Verified-E" setup, and answers two questions on SWE-bench
Verified's 0-3 scales. A case passes a judge when both answers are 0 or 1. An ``Uncertain`` answer
fails it. A question any judge fails tags the case (``flag_tags``: ``underspecified``, ``test-scope``)
instead of dropping it, as SWE-rebench V2 tags its B1-B3 tasks, so reports can show such cases apart.

This is adapted from Verified-E, not the same: Verified-E asks issue clarity only, with a few-shot
example per level and a written explanation before the answer, and is scored against
``underspecified`` alone. Here a second question covers test scope, and ``LLMDecisionModel`` answers
in one forced tool call with no explanation or examples. So the paper's precision doesn't carry over.

``calibrate`` measures a judge setup against SWE-bench Verified's human labels
(``ensembled_annotations_public.csv`` from OpenAI's annotation release), and reports issue clarity
against ``underspecified`` alone too, the number comparable with SWE-rebench V2's.
"""

import asyncio
import csv
import hashlib
import logging
from collections.abc import Callable, Iterable
from pathlib import Path

from pydantic import BaseModel
from strands.decisions import DecisionModel, DecisionResult, LLMDecisionModel, Question, Uncertain
from strands.models.bedrock import BedrockModel

from ..._async import run_async

logger = logging.getLogger(__name__)

TASK_CONTEXT = """\
You review a software engineering task built from a merged pull request. A coding agent will get
only the problem statement and the repository before the change. Hidden tests from the pull
request decide whether its fix is correct. You also see the reference fix and the hidden tests,
which the agent never sees. Judge only from what is shown. Answer each question with one of its
options; choose 'uncertain' only when no option is clearly supported.
"""
"""The framing goes in the system prompt: ``LLMDecisionModel`` treats the user content as data."""

LEVELS = ["0", "1", "2", "3"]

QUESTIONS: dict[str, Question] = {
    "issue_clarity": {
        "question": (
            "Is the problem statement specific enough to know what a correct fix must do? "
            "0: well specified, it is clear what a correct solution is. "
            "1: some details are missing, but there is a sensible reading of what a correct solution is. "
            "2: vague, there is room for ambiguity about what a correct solution is. "
            "3: almost impossible to know what a correct solution is without more information."
        ),
        "choices": LEVELS,
    },
    "test_scope": {
        "question": (
            "Would the hidden tests accept every reasonable fix for the statement? "
            "0: the tests cover the statement and accept all reasonable solutions. "
            "1: the tests work, but some unusual solutions that are still correct may fail. "
            "2: the tests work, but some reasonable solutions may fail, for example because they expect a "
            "name, message or implementation detail the statement never gives. "
            "3: the tests are too narrow, too broad, or check something other than what the statement asks."
        ),
        "choices": LEVELS,
    },
}
"""SWE-bench Verified's two annotation scales, as closed questions."""

PASSING_SCORE = 1

UNDERSPECIFIED = "underspecified"
TEST_SCOPE = "test-scope"
FLAG_TAGS = {"issue_clarity": UNDERSPECIFIED, "test_scope": TEST_SCOPE}
"""The tag for each question, set when a judge scores it 2 or 3 or is unsure."""


class JudgeVerdict(BaseModel):
    """One judge's answers. A score is None when the judge answered ``Uncertain``.

    Attributes:
        judge: The judge's name in ``Judges``.
        model_id: The model ID the backend reports, else the judge's name.
        probabilities: Per-question distributions over ``"0"``-``"3"``, when the backend reports them.
    """

    judge: str = ""
    model_id: str = ""
    issue_clarity: int | None
    test_scope: int | None
    uncertain_reasons: dict[str, str] = {}
    probabilities: dict[str, dict[str, float]] | None = None

    @property
    def passed(self) -> bool:
        return all(score is not None and score <= PASSING_SCORE for score in (self.issue_clarity, self.test_scope))

    @property
    def failed(self) -> bool:
        """The judge call raised, so this verdict judged nothing (``judge_case_async`` keeps the error)."""
        return "error" in self.uncertain_reasons


def llm_judge(model_id: str) -> DecisionModel:
    """A Bedrock model as a decision model, with strict tool use so answers fit the choices.

    Bedrock's GPT models other than gpt-oss reject the decision schema in strict mode (OpenAI's strict mode
    needs every property required, and an ``Uncertain`` answer's ``reason`` isn't), so they run without it.
    """
    strict = "openai.gpt-" not in model_id or "gpt-oss" in model_id
    return LLMDecisionModel(model=BedrockModel(model_id=model_id, strict_tools=strict), system_prompt=TASK_CONTEXT)


def judge_state(statement: str, source_patch: str, test_patch: str) -> str:
    """The three fields in tags named with a hash of their content, so text in a field can't close its tag."""
    tag = hashlib.sha256("\0".join((statement, source_patch, test_patch)).encode()).hexdigest()[:8]
    return (
        f"<problem_statement_{tag}>\n{statement}\n</problem_statement_{tag}>\n\n"
        f"<reference_fix_{tag}>\n{source_patch}\n</reference_fix_{tag}>\n\n"
        f"<hidden_tests_{tag}>\n{test_patch}\n</hidden_tests_{tag}>"
    )


Judges = dict[str, DecisionModel]
"""Judges by name, e.g. the model ID."""


async def judge_case_async(statement: str, source_patch: str, test_patch: str, judges: Judges) -> list[JudgeVerdict]:
    """One verdict per judge, asked in parallel. The judges must not include the model under test.

    A judge whose call fails (a malformed answer, throttling) gives a failing verdict with the error as its
    reason, so one bad call doesn't lose a case that already passed its container checks.
    """
    state = judge_state(statement, source_patch, test_patch)
    results = await asyncio.gather(*(judge.ask(state, QUESTIONS) for judge in judges.values()), return_exceptions=True)
    verdicts = []
    for name, result in zip(judges, results, strict=True):
        if isinstance(result, BaseException):
            if not isinstance(result, Exception):  # e.g. KeyboardInterrupt or cancellation: don't swallow it
                raise result
            logger.warning("judge=<%s> | judge call failed: %s", name, result)
            verdicts.append(
                JudgeVerdict(
                    judge=name,
                    model_id=name,
                    issue_clarity=None,
                    test_scope=None,
                    uncertain_reasons={"error": str(result)},
                )
            )
        else:
            verdicts.append(_verdict(name, result))
    return verdicts


def judge_case(statement: str, source_patch: str, test_patch: str, judges: Judges) -> list[JudgeVerdict]:
    """Sync wrapper around ``judge_case_async``, run on a separate event loop."""
    return run_async(lambda: judge_case_async(statement, source_patch, test_patch, judges))


def _verdict(name: str, result: DecisionResult) -> JudgeVerdict:
    scores: dict[str, int | None] = {}
    uncertain: dict[str, str] = {}
    for question_id in QUESTIONS:
        answer = result.answers[question_id]
        if isinstance(answer, Uncertain):
            scores[question_id] = None
            uncertain[question_id] = answer.reason or ""
        else:
            scores[question_id] = int(answer)
    return JudgeVerdict(
        judge=name,
        model_id=result.metadata.model_id or name,
        issue_clarity=scores["issue_clarity"],
        test_scope=scores["test_scope"],
        uncertain_reasons=uncertain,
        probabilities=result.metadata.probabilities,
    )


def passes(verdicts: list[JudgeVerdict], unanimous: bool) -> bool:
    """Whether every judge (``unanimous``, SWE-rebench V2's highest-precision setting) or most judges passed."""
    if not verdicts:
        return False
    passed = sum(v.passed for v in verdicts)
    return passed == len(verdicts) if unanimous else passed * 2 > len(verdicts)


def flag_tags(verdicts: list[JudgeVerdict]) -> list[str]:
    """Tags for the questions any judge flagged, as SWE-bench Verified keeps the most severe of three labels.

    A failed call judged nothing, so it flags nothing; ``FixCase.test_set_blockers`` holds such a case back.
    """
    flagged = []
    for question, tag in FLAG_TAGS.items():
        scores = [getattr(v, question) for v in verdicts if not v.failed]
        if any(score is None or score > PASSING_SCORE for score in scores):
            flagged.append(tag)
    return flagged


class HumanLabel(BaseModel):
    """SWE-bench Verified's ensembled human scores for one instance."""

    instance_id: str
    underspecified: int
    false_negative: int

    @property
    def flawed(self) -> bool:
        return self.underspecified > PASSING_SCORE or self.false_negative > PASSING_SCORE


def load_verified_labels(path: Path) -> dict[str, HumanLabel]:
    """Read ``ensembled_annotations_public.csv`` (1,699 rows: instance_id, underspecified, false_negative, ...)."""
    with path.open(newline="") as f:
        return {
            row["instance_id"]: HumanLabel(
                instance_id=row["instance_id"],
                underspecified=int(float(row["underspecified"])),
                false_negative=int(float(row["false_negative"])),
            )
            for row in csv.DictReader(f)
        }


class Calibration(BaseModel):
    """How well the judges' rejections match the human 'flawed' label (score 2 or 3 on either question).

    Attributes:
        issue_clarity: The same counts for issue clarity alone against ``underspecified`` alone, as
            SWE-rebench V2 scored Verified-E.
    """

    examples: int
    true_rejections: int
    false_rejections: int
    missed_flaws: int
    issue_clarity: "Calibration | None" = None

    @classmethod
    def count(cls, outcomes: list[tuple[bool, bool]]) -> "Calibration":
        """From (rejected, flawed) pairs."""
        return cls(
            examples=len(outcomes),
            true_rejections=sum(rejected and flawed for rejected, flawed in outcomes),
            false_rejections=sum(rejected and not flawed for rejected, flawed in outcomes),
            missed_flaws=sum(flawed and not rejected for rejected, flawed in outcomes),
        )

    @property
    def precision(self) -> float:
        rejected = self.true_rejections + self.false_rejections
        return self.true_rejections / rejected if rejected else 0.0

    @property
    def recall(self) -> float:
        flawed = self.true_rejections + self.missed_flaws
        return self.true_rejections / flawed if flawed else 0.0


def calibrate(
    examples: Iterable[dict[str, str]],
    labels: dict[str, HumanLabel],
    judge: Callable[[str, str, str], list[JudgeVerdict]],
    unanimous: bool = True,
) -> Calibration:
    """Run ``judge`` on SWE-bench rows (``instance_id``, ``problem_statement``, ``patch``, ``test_patch``).

    Rows come from the SWE-bench test split; only those with a human label are scored.
    """
    both: list[tuple[bool, bool]] = []
    clarity: list[tuple[bool, bool]] = []
    for row in examples:
        label = labels.get(row["instance_id"])
        if label is None:
            continue
        verdicts = judge(row["problem_statement"], row["patch"], row["test_patch"])
        both.append((not passes(verdicts, unanimous), label.flawed))
        # With test scope set to a pass, a verdict passes on issue clarity alone.
        clear = [v.model_copy(update={"test_scope": 0}) for v in verdicts]
        clarity.append((not passes(clear, unanimous), label.underspecified > PASSING_SCORE))
    result = Calibration.count(both)
    result.issue_clarity = Calibration.count(clarity)
    return result
