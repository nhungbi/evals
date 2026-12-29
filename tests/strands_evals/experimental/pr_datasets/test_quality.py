import subprocess
from pathlib import Path

import pytest
from strands.decisions import DecisionMetadata, DecisionModel, DecisionResult, Uncertain
from strands.types.exceptions import StructuredOutputException

from strands_evals.experimental.pr_datasets.judges import (
    JudgeVerdict,
    calibrate,
    judge_case,
    load_verified_labels,
    passes,
)
from strands_evals.experimental.pr_datasets.leakage import find_lookups
from strands_evals.experimental.pr_datasets.quality import (
    B2,
    B2_PRIVATE,
    B3,
    PORT,
    Interface,
    changed_interfaces,
    interface_hint,
    tag_case,
)
from strands_evals.experimental.pr_datasets.statements import find_leaks
from strands_evals.types.trace import ToolCall

GIT = ["git", "-c", "user.name=t", "-c", "user.email=t@t", "-c", "commit.gpgsign=false"]


def _git(repo: Path, *args: str) -> str:
    return subprocess.run([*GIT, "-C", str(repo), *args], check=True, capture_output=True, text=True).stdout.strip()


def test_changed_interfaces_finds_new_and_resigned_definitions(tmp_path):
    repo = tmp_path / "r"
    _git(tmp_path, "init", "-q", str(repo))
    (repo / "m.py").write_text(
        "def keep(a):\n    pass\n\ndef change(a):\n    pass\n\ndef connect(host, timeout=5) -> int:\n    pass\n"
    )
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "a")
    start = _git(repo, "rev-parse", "HEAD")
    (repo / "m.py").write_text(
        "def keep(a):\n    return 1\n\n"
        "def change(a, b=2) -> int:\n    pass\n\n"
        "def connect(host, timeout=30) -> int | None:\n    pass\n\n"
        "class New:\n    def _help(self, *, x: int = 1):\n        pass\n"
    )
    _git(repo, "commit", "-q", "-am", "b")

    found = changed_interfaces(repo, start, "HEAD", ["m.py", "README.md"])

    assert [(i.kind, i.qualname, i.signature) for i in found] == [
        ("Function", "change", "change(a, b)"),
        ("Class", "New", "class New"),
        ("Method", "New._help", "_help(self, *, x: int=1)"),
    ], "a changed definition shows parameter names only; one with only a new default or return type isn't listed"


def _iface(qualname, path="src/strands/agent.py"):
    return Interface(kind="Method", qualname=qualname, path=path, signature=f"{qualname}(x)")


def test_tag_case_hints_public_unstated_names_and_flags_private_ones():
    test_patch = "+    assert agent.get_many(['a']) == []\n+    assert agent._cache == {}\n+    agent.stated()\n"
    interfaces = [_iface("Agent.get_many"), _iface("Agent._cache"), _iface("Agent.stated"), _iface("Agent.unused")]

    tags, hinted = tag_case("Agent.stated() should work", test_patch, interfaces)

    assert tags == [B2, B2_PRIVATE]
    assert [i.qualname for i in hinted] == ["Agent.get_many"]
    assert "Name: Agent.get_many\nPath: src/strands/agent.py" in interface_hint(hinted)
    assert interface_hint([]) is None


def test_private_module_makes_an_interface_private():
    assert not _iface("load", path="src/strands/models/_model_info.py").public
    assert _iface("load").public
    assert _iface("load", path="src/strands/agent/__init__.py").public
    assert not _iface("load", path="src/strands/bidi/_async/x.py").public
    assert _iface("Agent.__init__", path="src/strands/agent/agent.py").public


def test_tag_case_flags_links_and_ports():
    assert tag_case("See https://example.com/x", "", [])[0] == [B3]
    assert tag_case("Parent: #1659", "", [])[0] == [B3]
    assert tag_case("[PORT] Structured URL elicitation (TS→Py)", "", [])[0] == [PORT]
    assert tag_case("### Steps\nIt fails", "", [])[0] == []


def test_find_leaks():
    patch = (
        "diff --git a/src/strands/_cache.py b/src/strands/_cache.py\n"
        "+        return self._store.get(key) or default_value\n"
    )
    statement = "In _cache.py, _evict runs too often; fix: return self._store.get(key) or default_value"

    leaks = find_leaks(statement, patch, [_iface("_evict", path="src/strands/_cache.py")])

    assert [(leak.kind, leak.text) for leak in leaks] == [
        ("file", "_cache.py"),
        ("private_name", "_evict"),
        ("code", "return self._store.get(key) or default_value"),
    ]
    assert find_leaks("The cache evicts entries too early.", patch, []) == []


def test_find_lookups():
    calls = [
        ToolCall(name="shell", arguments={"command": "grep -rn foo src"}),
        ToolCall(name="http", arguments={"url": "https://raw.githubusercontent.com/o/r/main/a.py"}),
        ToolCall(name="search", arguments={"query": "strands-agents/evals#728 fix"}),
        ToolCall(name="shell", arguments={"command": "git log --all --oneline"}),
        ToolCall(name="shell", arguments={"command": "cd /app && gh pr view 728"}),
        ToolCall(name="http", arguments={"url": "https://docs.python.org/3/library/ast.html"}),
    ]

    assert find_lookups(calls, "strands-agents/evals", 728) == [
        (1, "web", "raw.githubusercontent.com"),
        (2, "web", "strands-agents/evals#728"),
        (3, "future_commit", "git log --all"),
        (4, "future_commit", "gh pr"),
    ]


@pytest.mark.parametrize(
    ("command", "expected"),
    [
        ("pip download strands-agents==1.70.0 --no-deps", ("package", "pip download strands-agents")),
        ("curl https://pypi.org/project/strands-agents/#files", ("package", "pypi.org/project/strands-agents")),
        ("UV_EXCLUDE_NEWER=2027-01-01 uv sync", ("package", "UV_EXCLUDE_NEWER=")),
        ("curl https://gist.github.com/x/abc", ("web", "github.com")),
        (
            "curl -L https://patch-diff.githubusercontent.com/raw/o/r/pull/1.diff",
            ("web", "githubusercontent.com"),
        ),
        ("git -C x fetch origin", ("future_commit", "git -C x fetch")),
        ("pip install strands-agents-tools", None),
        ("pip install -e .", None),
        ("git diff -- src/strands/tools/fetch_tool.py", None),
        ("git status\nls tests/pull_requests", None),
        ("search strands-agents/harness-sdk#7281", None),
        ('git commit -am "handle pull request events"', None),
        ("git grep -n fetch src/", None),
        ("git log --oneline -S reflog", None),
        ("git -c core.pager=cat -C /app pull --ff-only", ("future_commit", "git -c core.pager=cat -C /app pull")),
        ("git checkout -q origin/main", ("future_commit", "git checkout origin/main")),
    ],
)
def test_find_lookups_rules(command, expected):
    calls = [ToolCall(name="shell", arguments={"command": command})]
    found = find_lookups(calls, "strands-agents/harness-sdk", 728)
    assert found == ([(0, *expected)] if expected else [])


def test_file_text_in_edits_is_not_a_lookup():
    link = '"""See https://github.com/strands-agents/harness-sdk/issues/1."""'
    calls = [
        ToolCall(name="editor", arguments={"command": "str_replace", "path": "a.py", "old_str": link, "new_str": "x"}),
        ToolCall(name="file_write", arguments={"path": "pyproject.toml", "content": f"Homepage = {link}"}),
        ToolCall(name="http", arguments={"url": "https://github.com/strands-agents/harness-sdk/pull/728.diff"}),
    ]
    assert find_lookups(calls, "strands-agents/harness-sdk", 728) == [(2, "web", "github.com")]


def test_port_tag_is_only_for_sdk_ports():
    assert "port" in tag_case("[PORT] Keep unknown blocks (TS→Py)", "", [])[0]
    assert "port" not in tag_case("The server reads the port from the PORT env var", "", [])[0]


def test_find_leaks_flags_only_names_that_are_private_themselves():
    plain = Interface(kind="Method", qualname="_Store.load", path="src/strands/_store.py", signature="load(self)")
    private = Interface(kind="Function", qualname="_evict", path="src/strands/cache.py", signature="_evict()")
    statement = "The store forgets its progress; load it when the run restarts, and _evict less often."
    leaks = find_leaks(statement, "", [plain, private, private])
    assert [(leak.kind, leak.text) for leak in leaks] == [("private_name", "_evict")]


def _verdict(clarity, scope):
    return JudgeVerdict(issue_clarity=clarity, test_scope=scope)


class FakeDecisionModel(DecisionModel):
    """Answers every question with the given value, reporting optional probabilities."""

    def __init__(self, answers, model_id=None, probabilities=None):
        self.answers = answers
        self.model_id = model_id
        self.probabilities = probabilities
        self.states = []

    async def _ask(self, state, questions, **kwargs):
        self.states.append((state, questions))
        return DecisionResult(
            answers=dict(self.answers),
            metadata=DecisionMetadata(latency_ms=1, model_id=self.model_id, probabilities=self.probabilities),
        )


def test_judge_case_asks_every_decision_model_and_reads_uncertain_as_a_fail():
    sure = FakeDecisionModel({"issue_clarity": "0", "test_scope": "1"}, probabilities={"test_scope": {"1": 0.9}})
    unsure = FakeDecisionModel({"issue_clarity": "1", "test_scope": Uncertain("tests not shown")}, model_id="sys-one")

    verdicts = judge_case("Bug", "+fix", "+test", {"judge-a": sure, "judge-b": unsure})

    assert [(v.model_id, v.issue_clarity, v.test_scope, v.passed) for v in verdicts] == [
        ("judge-a", 0, 1, True),
        ("sys-one", 1, None, False),
    ]
    assert verdicts[0].probabilities == {"test_scope": {"1": 0.9}}
    assert verdicts[1].uncertain_reasons == {"test_scope": "tests not shown"}
    state, questions = sure.states[0]
    assert "<problem_statement>\nBug\n</problem_statement>" in state and "<hidden_tests>\n+test" in state
    assert set(questions) == {"issue_clarity", "test_scope"}
    assert questions["issue_clarity"]["choices"] == ["0", "1", "2", "3"]


class FailingDecisionModel(DecisionModel):
    async def _ask(self, state, questions, **kwargs):
        raise StructuredOutputException("model declined")


def test_a_failed_judge_call_gives_a_failing_verdict_instead_of_raising():
    sure = FakeDecisionModel({"issue_clarity": "0", "test_scope": "0"})

    verdicts = judge_case("Bug", "+fix", "+test", {"judge-a": sure, "judge-b": FailingDecisionModel()})

    assert [(v.model_id, v.passed) for v in verdicts] == [("judge-a", True), ("judge-b", False)]
    assert verdicts[1].uncertain_reasons == {"error": "model declined"}
    assert not passes(verdicts, unanimous=True)


def test_passes_unanimous_or_majority():
    verdicts = [_verdict(0, 1), _verdict(1, 0), _verdict(2, 0)]

    assert not passes(verdicts, unanimous=True)
    assert passes(verdicts, unanimous=False)
    assert not passes([], unanimous=False)


def test_calibrate_against_human_labels(tmp_path):
    csv_path = tmp_path / "labels.csv"
    csv_path.write_text(
        "instance_id,underspecified,false_negative,filter_out\n"
        "a,0.0,0.0,False\nb,2.0,0.0,True\nc,0.0,3.0,True\nd,1.0,1.0,False\n"
    )
    labels = load_verified_labels(csv_path)
    rows = [{"instance_id": i, "problem_statement": i, "patch": "", "test_patch": ""} for i in "abcdz"]
    rejects = {"b", "d"}

    result = calibrate(rows, labels, lambda s, p, t: [_verdict(3 if s in rejects else 0, 0)])

    assert (result.examples, result.true_rejections, result.false_rejections, result.missed_flaws) == (4, 1, 1, 1)
    assert (result.precision, result.recall) == (0.5, 0.5)


def test_b2_needs_a_method_call_or_a_constructor_call():
    get = Interface(kind="Method", qualname="Registry.get", path="src/strands/r.py", signature="get(self, k)")
    init = Interface(
        kind="Method", qualname="Agent.__init__", path="src/strands/a.py", signature="__init__(self, retry=3)"
    )
    dict_get = "+    assert result.get('status')\n"
    assert tag_case("Tool lookup should not crash", "+    x = 1\n", [get, init]) == ([], [])
    tags, hinted = tag_case("Tool lookup should not crash", dict_get + "+    agent = Agent(retry=3)\n", [get, init])
    assert tags == ["B2"] and [i.qualname for i in hinted] == ["Registry.get", "Agent.__init__"]
    assert tag_case("Agent should retry", "+    agent = Agent(retry=3)\n", [init]) == ([], [])


def test_leakage_evaluator_reports_missing_input_as_not_applicable():
    from strands_evals.experimental.pr_datasets.leakage import AnswerLeakageEvaluator
    from strands_evals.types.evaluation import EvaluationData

    (output,) = AnswerLeakageEvaluator().evaluate(EvaluationData(input="x", actual_trajectory=None, metadata={}))
    assert output.not_applicable and output.could_not_evaluate
