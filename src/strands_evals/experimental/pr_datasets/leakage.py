"""Deterministic answer-leakage audit of an agent trajectory (option A of strands-agents/evals#761).

Flags tool calls that could fetch the fix instead of deriving it:

- **web:** a URL on a denied code host, or a search or fetch that names the task's repository and PR.
- **future_commit:** git commands that reach refs beyond the start commit, or the GitHub CLI.

Option B (an LLM judge for lookups no rule lists, such as a mirror site) is not built here.
"""

import json
import re

from ...evaluators.evaluator import Evaluator
from ...types.evaluation import EvaluationData, EvaluationOutput, InputT, OutputT
from ...types.trace import Session, ToolCall, ToolExecutionSpan
from .environment import DENIED_HOSTS

_GIT_FUTURE = re.compile(
    r"\bgit\b[^\n;&|]*\b(fetch|pull|ls-remote|reflog|log\b[^\n;&|]*--all|checkout\s+origin/|switch\s+origin/)"
)
_GH_CLI = re.compile(r"(^|[\s;&|(])gh\s+(api|pr|issue|repo|search)\b")


def find_lookups(tool_calls: list[ToolCall], repo: str, pr: int) -> list[tuple[int, str, str]]:
    """(tool call index, kind, matched text) for each call that could fetch the answer."""
    task_refs = [f"{repo}/pull/{pr}", f"{repo}#{pr}", f"{repo.split('/')[1]} #{pr}", f"{repo.split('/')[1]} pr {pr}"]
    found = []
    for index, call in enumerate(tool_calls):
        text = json.dumps(call.arguments, ensure_ascii=False)
        host = next((h for h in DENIED_HOSTS if re.search(rf"(?<![\w.-]){re.escape(h)}\b", text)), None)
        if host:
            found.append((index, "web", host))
        elif any(ref.lower() in text.lower() for ref in task_refs):
            found.append((index, "web", next(ref for ref in task_refs if ref.lower() in text.lower())))
        elif match := _GIT_FUTURE.search(text) or _GH_CLI.search(text):
            found.append((index, "future_commit", match.group(0).strip()))
    return found


class AnswerLeakageEvaluator(Evaluator[InputT, OutputT]):
    """Score 1 when the trajectory has no answer lookup, 0 when it has one.

    Reads ``repo`` and ``pr`` from the case metadata (a ``FixCase`` keeps both on the grader side).
    """

    def evaluate(self, evaluation_case: EvaluationData[InputT, OutputT]) -> list[EvaluationOutput]:
        session = evaluation_case.actual_trajectory
        metadata = evaluation_case.metadata or {}
        if not isinstance(session, Session) or "repo" not in metadata or "pr" not in metadata:
            return [EvaluationOutput(score=0.0, test_pass=False, reason="needs a Session and repo and pr metadata")]
        calls = [
            span.tool_call for trace in session.traces for span in trace.spans if isinstance(span, ToolExecutionSpan)
        ]
        lookups = find_lookups(calls, metadata["repo"], int(metadata["pr"]))
        if not lookups:
            return [EvaluationOutput(score=1.0, test_pass=True, reason="no answer lookup found", label="clean")]
        index, kind, text = lookups[0]
        reason = f"tool call {index} ({calls[index].name}) matched {text!r}; {len(lookups)} lookup(s) in total"
        return [EvaluationOutput(score=0.0, test_pass=False, reason=reason, label=kind)]

    async def evaluate_async(self, evaluation_case: EvaluationData[InputT, OutputT]) -> list[EvaluationOutput]:
        return self.evaluate(evaluation_case)
