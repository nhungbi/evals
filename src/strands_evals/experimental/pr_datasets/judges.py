"""LLM judges that screen fix cases for issue clarity and test scope.

Each judge sees the problem statement, the source patch and the test patch (SWE-rebench V2's
"Verified-E" setup, which had the highest precision) and scores two questions on SWE-bench
Verified's 0-3 scales. A case passes a judge when both scores are 0 or 1. The held-out test set
needs every judge to pass the case; training cases need a majority.

``calibrate`` measures a judge setup against SWE-bench Verified's human labels
(``ensembled_annotations_public.csv`` from OpenAI's annotation release), as SWE-rebench V2 did.
"""

import csv
import logging
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import cast

from pydantic import BaseModel, Field
from strands import Agent
from strands.models.model import Model

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """\
You review a software engineering task built from a merged pull request. A coding agent will get
only the problem statement and the repository before the change. Hidden tests from the pull
request decide whether its fix is correct. You also see the reference fix and the hidden tests,
which the agent never sees.

Score two questions.

issue_clarity: is the problem statement specific enough to know what a correct fix must do?
  0 - well specified: it is clear what a correct solution is.
  1 - some details are missing, but there is a sensible reading of what a correct solution is.
  2 - vague: there is room for ambiguity about what a correct solution is.
  3 - almost impossible to know what a correct solution is without more information.

test_scope: would the hidden tests accept every reasonable fix for the statement?
  0 - the tests cover the statement and accept all reasonable solutions.
  1 - the tests work, but some unusual solutions that are still correct may fail.
  2 - the tests work, but some reasonable solutions may fail, for example because they expect a
      name, message or implementation detail the statement never gives.
  3 - the tests are too narrow, too broad, or check something other than what the statement asks.

Judge only from what is shown. In `reason`, name the line of the statement or the test that
decided each score.
"""

PASSING_SCORE = 1


class JudgeVerdict(BaseModel):
    model_id: str = ""
    issue_clarity: int = Field(ge=0, le=3)
    test_scope: int = Field(ge=0, le=3)
    reason: str

    @property
    def passed(self) -> bool:
        return self.issue_clarity <= PASSING_SCORE and self.test_scope <= PASSING_SCORE


def judge_prompt(statement: str, source_patch: str, test_patch: str) -> str:
    return (
        f"<problem_statement>\n{statement}\n</problem_statement>\n\n"
        f"<reference_fix>\n{source_patch}\n</reference_fix>\n\n"
        f"<hidden_tests>\n{test_patch}\n</hidden_tests>"
    )


def judge_case(statement: str, source_patch: str, test_patch: str, models: list[Model | str]) -> list[JudgeVerdict]:
    """One verdict per model. Pass distinct models; the judges must not include the model under test."""
    prompt = judge_prompt(statement, source_patch, test_patch)
    verdicts = []
    for model in models:
        agent = Agent(model=model, system_prompt=SYSTEM_PROMPT, callback_handler=None)
        verdict = cast(JudgeVerdict, agent(prompt, structured_output_model=JudgeVerdict).structured_output)
        verdict.model_id = model if isinstance(model, str) else str(model.get_config().get("model_id", ""))
        verdicts.append(verdict)
    return verdicts


def passes(verdicts: list[JudgeVerdict], unanimous: bool) -> bool:
    """Unanimous for the held-out test set (highest precision in SWE-rebench V2), majority for training."""
    if not verdicts:
        return False
    passed = sum(v.passed for v in verdicts)
    return passed == len(verdicts) if unanimous else passed * 2 > len(verdicts)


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
    """How well the judges' rejections match the human 'flawed' label (score 2 or 3 on either question)."""

    examples: int
    true_rejections: int
    false_rejections: int
    missed_flaws: int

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
    true_rej = false_rej = missed = total = 0
    for row in examples:
        label = labels.get(row["instance_id"])
        if label is None:
            continue
        total += 1
        rejected = not passes(judge(row["problem_statement"], row["patch"], row["test_patch"]), unanimous)
        if rejected and label.flawed:
            true_rej += 1
        elif rejected:
            false_rej += 1
        elif label.flawed:
            missed += 1
    return Calibration(examples=total, true_rejections=true_rej, false_rejections=false_rej, missed_flaws=missed)
