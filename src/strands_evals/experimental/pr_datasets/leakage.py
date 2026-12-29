"""Deterministic answer-leakage audit of an agent trajectory (option A of strands-agents/evals#761).

Flags tool calls that could fetch the fix instead of deriving it:

- **web:** a URL on a denied code host or any of its subdomains, or a search or fetch that names the
  task's repository and PR.
- **future_commit:** git commands that reach refs beyond the start commit, or the GitHub CLI.
- **package:** installing or downloading the repo's own released package with pip, uv or uvx, or from
  pypi.org or files.pythonhosted.org, under any PEP 503 spelling of its name (a later release holds the
  fix, and PyPI isn't blocked), or overriding the date pin (``--exclude-newer``, ``UV_EXCLUDE_NEWER``).

Each command in each string argument is matched on its own, so one command can't run into the next.
Option B (an LLM judge for lookups no rule lists, such as a mirror site) is not built here.
"""

import re
import shlex
from collections.abc import Iterator
from typing import Any

from ...evaluators.evaluator import Evaluator
from ...types.evaluation import COULD_NOT_EVALUATE, NOT_APPLICABLE, EvaluationData, EvaluationOutput, InputT, OutputT
from ...types.trace import Session, ToolCall, ToolExecutionSpan
from .environment import DENIED_HOSTS

PACKAGES = {"strands-agents/harness-sdk": ("strands-agents",), "strands-agents/evals": ("strands-agents-evals",)}
"""The PyPI distributions each pilot repo releases; case metadata ``packages`` overrides it."""

_GIT_OPTION_WITH_VALUE = frozenset({"-C", "-c", "--git-dir", "--work-tree", "--namespace", "--exec-path"})
_GIT_REMOTE_READS = frozenset({"fetch", "pull", "ls-remote", "reflog"})
_CONTENT_ARGUMENTS = frozenset(
    {"content", "contents", "file_text", "new_str", "old_str", "new_string", "old_string", "insert_text", "new_content"}
)
"""Arguments that hold file text for write and edit tools: a GitHub link in edited code isn't a lookup."""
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
    # PEP 503: "-", "_" and "." runs are the same and case doesn't matter, so strands_agents is strands-agents.
    dists = "|".join(
        r"[-_.]+".join(map(re.escape, re.split(r"[-_.]+", d)))
        for d in (packages if packages is not None else PACKAGES.get(repo, ()))
    )
    package = None
    if dists:
        name_here = rf"(?<![\w./-])(?:{dists})(?![\w./-])"
        installer = (
            r"\bpip\d*(?:\.\d+)?\s+(?:install|download|wheel)\b|\buv\s+(?:add|tool\s+(?:install|run))\b"
            r"|\buv\s+run\b.*?--with\b|\buvx\b"
        )
        package = re.compile(
            rf"(?:{installer}).*?{name_here}|pypi\.org/(?:project|simple|pypi)/(?:{dists})(?![\w-])"
            rf"|files\.pythonhosted\.org/\S*?/(?:{dists})-\d",
            re.IGNORECASE,
        )
    found = []
    for index, call in enumerate(tool_calls):
        for command in (c for text in _strings(call.arguments) for c in _COMMAND_SPLIT.split(text)):
            hit = _first(
                [("web", rx) for rx in hosts]
                + [("web", rx) for rx in task_refs]
                + [("future_commit", _GH_CLI), ("package", _PIN_OVERRIDE)]
                + ([("package", package)] if package else []),
                command,
            ) or _git_future(command)
            if hit:
                found.append((index, *hit))
                break
    return found


def _git_future(command: str) -> tuple[str, str] | None:
    """A git command whose subcommand reads refs beyond the start commit: fetch, pull, ls-remote, reflog,
    ``log --all``, or checking out ``origin/...``. The subcommand is the first word after ``git`` and its
    options, so a commit message or a ``git grep`` pattern that says "fetch" doesn't count."""
    try:
        words = shlex.split(command)
    except ValueError:
        words = command.split()
    for start, word in enumerate(words):
        if word.rsplit("/", 1)[-1] != "git":
            continue
        index = start + 1
        while index < len(words) and words[index].startswith("-"):
            index += 2 if words[index] in _GIT_OPTION_WITH_VALUE else 1
        if index >= len(words):
            continue
        sub, rest, head = words[index], words[index + 1 :], " ".join(words[start : index + 1])
        if sub in _GIT_REMOTE_READS:
            return "future_commit", head
        if sub == "log" and "--all" in rest:
            return "future_commit", f"{head} --all"
        if sub in ("checkout", "switch") and (ref := next((w for w in rest if w.startswith("origin/")), None)):
            return "future_commit", f"{head} {ref}"
    return None


def _first(rules: list[tuple[str, re.Pattern[str]]], text: str) -> tuple[str, str] | None:
    for kind, rx in rules:
        if match := rx.search(text):
            return kind, match.group(0).strip()
    return None


def _strings(value: Any) -> Iterator[str]:
    """Every string in a tool call's arguments, nested values included, except file text for writes and edits."""
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for key, item in value.items():
            if key not in _CONTENT_ARGUMENTS:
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
