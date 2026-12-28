"""Deterministic answer-leakage audit of an agent trajectory (option A of strands-agents/evals#761).

Flags tool calls that could fetch the fix instead of deriving it:

- **web:** a URL on a denied code host or any of its subdomains, or a search or fetch that names the
  task's repository and PR.
- **future_commit:** git commands that reach refs beyond the start commit, or the GitHub CLI.
- **package:** installing or downloading the repo's own released package (a later release holds the fix,
  and PyPI isn't blocked), or overriding the date pin (``--exclude-newer``, ``UV_EXCLUDE_NEWER``).

Each command in each string argument is matched on its own, so one command can't run into the next.
Option B (an LLM judge for lookups no rule lists, such as a mirror site) is not built here.
"""

import re
from collections.abc import Iterator
from typing import Any

from ...evaluators.evaluator import Evaluator
from ...types.evaluation import COULD_NOT_EVALUATE, NOT_APPLICABLE, EvaluationData, EvaluationOutput, InputT, OutputT
from ...types.trace import Session, ToolCall, ToolExecutionSpan
from .environment import DENIED_HOSTS

PACKAGES = {"strands-agents/harness-sdk": ("strands-agents",), "strands-agents/evals": ("strands-agents-evals",)}
"""The PyPI distributions each pilot repo releases; case metadata ``packages`` overrides it."""

_GIT_FUTURE = re.compile(
    r"\bgit\b.*?\s(?:fetch|pull|ls-remote|reflog)\b|\bgit\b.*?\slog\b.*\s--all\b|\bgit\b.*?\s(?:checkout|switch)\s+origin/"
)
_GH_CLI = re.compile(r"(?:^|[\s(])gh\s+(?:api|pr|issue|repo|search)\b")
_PIN_OVERRIDE = re.compile(r"--exclude-newer\b|\bUV_EXCLUDE_NEWER\s*=")
_COMMAND_SPLIT = re.compile(r"\n|;|&&|\|\|?")


def find_lookups(
    tool_calls: list[ToolCall], repo: str, pr: int, packages: tuple[str, ...] | None = None
) -> list[tuple[int, str, str]]:
    """(tool call index, kind, matched text) for each call that could fetch the answer."""
    name = repo.split("/")[1]
    task_refs = [
        re.compile(rf"{re.escape(ref)}(?!\d)", re.IGNORECASE)
        for ref in (f"{repo}/pull/{pr}", f"{repo}#{pr}", f"{name} #{pr}", f"{name} pr {pr}")
    ]
    hosts = [re.compile(rf"(?<![\w-]){re.escape(h)}\b", re.IGNORECASE) for h in DENIED_HOSTS]
    dists = "|".join(re.escape(d) for d in (packages if packages is not None else PACKAGES.get(repo, ())))
    package = None
    if dists:
        name_here = rf"(?<![\w./-])(?:{dists})(?![\w./-])"
        install = rf"\b(?:pip3?|uv)\b(?:\s+pip)?\s+(?:install|download|add)\b.*?{name_here}"
        package = re.compile(rf"{install}|pypi\.org/(?:project|simple|pypi)/(?:{dists})(?![\w-])", re.IGNORECASE)
    found = []
    for index, call in enumerate(tool_calls):
        for command in (c for text in _strings(call.arguments) for c in _COMMAND_SPLIT.split(text)):
            hit = _first(
                [("web", rx) for rx in hosts]
                + [("web", rx) for rx in task_refs]
                + [("future_commit", _GIT_FUTURE), ("future_commit", _GH_CLI), ("package", _PIN_OVERRIDE)]
                + ([("package", package)] if package else []),
                command,
            )
            if hit:
                found.append((index, *hit))
                break
    return found


def _first(rules: list[tuple[str, re.Pattern[str]]], text: str) -> tuple[str, str] | None:
    for kind, rx in rules:
        if match := rx.search(text):
            return kind, match.group(0).strip()
    return None


def _strings(value: Any) -> Iterator[str]:
    """Every string in a tool call's arguments, nested values included."""
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for item in value.values():
            yield from _strings(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from _strings(item)


class AnswerLeakageEvaluator(Evaluator[InputT, OutputT]):
    """Score 1 when the trajectory has no answer lookup, 0 when it has one.

    Reads ``repo`` and ``pr`` from the case metadata (a ``FixCase`` keeps both on the grader side).
    """

    def evaluate(self, evaluation_case: EvaluationData[InputT, OutputT]) -> list[EvaluationOutput]:
        session = evaluation_case.actual_trajectory
        metadata = evaluation_case.metadata or {}
        if not isinstance(session, Session) or "repo" not in metadata or "pr" not in metadata:
            reason = "needs a Session and repo and pr metadata"
            return [
                EvaluationOutput(
                    score=0.0,
                    test_pass=False,
                    reason=reason,
                    label=NOT_APPLICABLE,
                    metadata={COULD_NOT_EVALUATE: reason},
                )
            ]
        calls = [
            span.tool_call for trace in session.traces for span in trace.spans if isinstance(span, ToolExecutionSpan)
        ]
        packages = metadata.get("packages")
        lookups = find_lookups(calls, metadata["repo"], int(metadata["pr"]), tuple(packages) if packages else None)
        if not lookups:
            return [EvaluationOutput(score=1.0, test_pass=True, reason="no answer lookup found", label="clean")]
        index, kind, text = lookups[0]
        reason = f"tool call {index} ({calls[index].name}) matched {text!r}; {len(lookups)} lookup(s) in total"
        return [EvaluationOutput(score=0.0, test_pass=False, reason=reason, label=kind)]

    async def evaluate_async(self, evaluation_case: EvaluationData[InputT, OutputT]) -> list[EvaluationOutput]:
        return self.evaluate(evaluation_case)
