"""Fix cases (task type 1): build a graded case from a merged PR, and grade an agent's patch.

A PR's diff, limited to the package directory, is split by path into a source patch (the
answer) and a test patch (the hidden grader). The tests the test patch touches are run in the
grading image with only the test patch, then three times with both patches: tests that fail
before and pass in all three runs become fail-to-pass, tests that pass throughout become
pass-to-pass, and a PR with no fail-to-pass test is dropped (Repo2RLEnv, SWE-bench-Live).

Grading applies only the agent's code changes, never its edits to tests or test config, adds
the test patch, and runs the tests as an unprivileged user in a fresh container.

When the images don't build or the tests don't run at the pre-merge commit, ``build_fix_case``
hands the PR to a fallback, normally ``change2task.build_change2task_case``.
"""

import hashlib
import hmac
import logging
import os
import re
import secrets
import shlex
import subprocess
import tempfile
import xml.etree.ElementTree as ET
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from ...case import Case
from ...types.evaluation import EvaluationData
from .environment import (
    REPO_DIR,
    RUNNER_USER,
    ContainerRuntime,
    EnvironmentSpec,
    ensure_clone,
    ensure_commit,
    export_tree,
    patch_paths,
    pr_start_sha,
    spec_for,
    write_contexts,
)
from .judges import FLAG_TAGS, Judges, JudgeVerdict, flag_tags, judge_case
from .quality import (
    B2_PRIVATE,
    LEFTOVER_HINT,
    PORT,
    Interface,
    LeftoverHint,
    changed_interfaces,
    interface_hint,
    tag_case,
)
from .records import AuthorType, PullRequestRecord
from .statements import find_leaks

logger = logging.getLogger(__name__)

TEST_PATH = re.compile(r"(?i)(^|/)(tests?|testing|tests_integ|e2e)/|(^|/)(test_[^/]*|[^/]*_test\.py|conftest\.py)$")
"""Test code: under a tests/testing/e2e directory, or a test module or conftest.

Tighter than SWE-rebench V2's ``(?i)(test(?:ing|s)?|e2e)`` substring rule, which would also
match source files such as ``latest.py`` or ``pytest_plugin.py``."""

TEST_CONFIG_FILES = frozenset(
    {
        "conftest.py",
        "pytest.ini",
        ".pytest.ini",
        "pytest.toml",
        ".pytest.toml",
        "tox.ini",
        "setup.cfg",
        "pyproject.toml",
        "hatch.toml",
    }
)
"""Files the agent may not change for grading, besides test paths: they decide how tests run.

pytest 9 reads ``.pytest.ini``, ``pytest.toml`` and ``.pytest.toml`` before ``pyproject.toml``, and both
pilot repos keep their pytest options and hatch test script in ``pyproject.toml``, so all of them are kept.
A fix that needs a ``pyproject.toml`` change (a new dependency) therefore fails ``check_case``."""

STARTUP_FILES = frozenset({"sitecustomize.py", "usercustomize.py"})
"""Files Python runs at startup from any directory on ``sys.path``, which the editable install puts the
source tree on; like ``.pth`` files, they could load a pytest plugin that reports failing tests as passed."""

CASE_ID_KEY_ENV = "PR_DATASETS_CASE_KEY"
CASE_ID_KEY_FILE = Path.home() / ".config" / "pr-datasets" / "case-id.key"
"""Where the case-ID key is kept when ``PR_DATASETS_CASE_KEY`` isn't set; made on first use."""

RERUNS = 3
GRADING_DIR = Path.home() / ".cache" / "pr-datasets" / "grading"

_JUNIT_MARKER = "=====PR-DATASETS-JUNIT====="
_APPLY_FAILED = 97
_IMPORT_ERROR = re.compile(r"\s*(?:E\s+)?(?:ImportError|ModuleNotFoundError)\b")

Construction = Literal["pre-merge", "patch-reversal", "code-mapping", "agent-reconstruction"]
"""How the start state was made: the PR's own pre-merge commit, or a Change2Task level (L1, L2, L3)."""

FLAW_TAGS = frozenset({*FLAG_TAGS.values(), B2_PRIVATE})
"""Tags for a case whose statement or tests may fail a correct fix. They don't move a case off the test
side; reports show these cases apart, as SWE-rebench V2 compares its clean and B-tagged tasks. B3 isn't
one, since ours flags any link, not only an essential one."""


class FixCase(BaseModel):
    """One fix-from-issue case. The agent sees only ``agent_view()``: the case ID, statement and any interface hint.

    Attributes:
        start_sha: The pre-merge commit, or for a Change2Task case the modern base the task state is built on.
        test_files: Repo-relative test modules the test patch touches; run for grading.
        task_patch: Change2Task only: the patch that turns ``start_sha`` into the task state (before
            the test files are removed). ``source_patch`` is its inverse.
        fidelity: Change2Task only: profile fidelity of ``source_patch`` against the PR's own source change.
    """

    case_id: str
    repo: str
    pr: int
    start_sha: str
    problem_statement: str
    linked_issues: list[int]
    environment: EnvironmentSpec
    source_patch: str
    test_patch: str
    test_files: list[str]
    fail_to_pass: list[str]
    pass_to_pass: list[str]
    pr_author_type: AuthorType | None = None
    merged_at: str
    statement_source: Literal["issue", "generated"] = "issue"
    tags: list[str] = Field(default_factory=list)
    hinted_interfaces: list[Interface] = Field(default_factory=list)
    judge_verdicts: list[JudgeVerdict] = Field(default_factory=list)
    construction: Construction = "pre-merge"
    task_patch: str = ""
    fidelity: float | None = None
    leftover_hints: list[LeftoverHint] = Field(default_factory=list)

    @property
    def hidden_paths(self) -> list[str]:
        """Test files that exist at the start commit; removed from the agent image."""
        return self.environment.hidden_paths

    @property
    def interface_hint(self) -> str | None:
        return interface_hint(self.hinted_interfaces)

    @property
    def task(self) -> Literal["fix", "port"]:
        """A ``port`` case is its own task type: the issue asks to port another SDK's change, which the agent's
        checkout of the whole repo already holds, so reports score ports apart from fixes."""
        return "port" if PORT in self.tags else "fix"

    @property
    def test_set_eligible(self) -> bool:
        """Held-out test set: an issue statement, every judge answered, no leftover hints, not by Strandly.
        A ``FLAW_TAGS`` tag doesn't keep a case out, and neither does being a port; reports show both apart.
        """
        return not self.test_set_blockers

    @property
    def test_set_blockers(self) -> list[str]:
        """Why the case is training only; empty when it is eligible for the held-out test set."""
        blocked = {
            "generated statement": self.statement_source != "issue",
            "not judged": not self.judge_verdicts,
            "a judge call failed": any(v.failed for v in self.judge_verdicts),
            "a leftover hint": LEFTOVER_HINT in self.tags,
            "written by Strandly": self.pr_author_type == AuthorType.STRANDLY,
        }
        return [reason for reason, applies in blocked.items() if applies]

    def agent_view(self) -> dict[str, str]:
        """The metadata allowlist: everything else (repo, PR number, SHAs, patches, tests) stays with the grader."""
        view = {"case_id": self.case_id, "problem_statement": self.problem_statement}
        if hint := self.interface_hint:
            view["interfaces"] = hint
        return view

    def to_case(self) -> Case[dict[str, str], str]:
        """A ``strands_evals.Case``: the agent view as input, the reference fix as expected output, and the whole case
        in ``metadata`` for the grader (``FixTestsEvaluator``). The optimizer's proposers see only the input."""
        return Case(
            name=self.case_id,
            input=self.agent_view(),
            expected_output=self.source_patch,
            metadata=self.model_dump(mode="json"),
        )

    @classmethod
    def from_case(cls, case: Case[Any, Any] | EvaluationData[Any, Any]) -> "FixCase":
        """The fix case back from its ``to_case()``, or from the ``EvaluationData`` an evaluator gets."""
        return cls.model_validate(case.metadata or {})


class FixGrade(BaseModel):
    passed: bool
    score: float
    fail_to_pass_passed: int
    pass_to_pass_passed: int
    applied: bool = True


def case_id(repo: str, pr: int) -> str:
    return "task_" + keyed_hash(f"{repo}#{pr}")


def keyed_hash(text: str) -> str:
    """12 hex characters of an HMAC under the grader's key: the agent knows the repo, so an unkeyed hash of
    ``repo#pr`` would give the PR number back after trying a few thousand numbers."""
    return hmac.new(case_id_key(), text.encode(), hashlib.sha256).hexdigest()[:12]


def case_id_key() -> bytes:
    """The key from ``PR_DATASETS_CASE_KEY``, else from ``CASE_ID_KEY_FILE`` (made, readable by its owner only,
    on first use). It stays with the grader; the same key gives the same IDs on every run."""
    if value := os.environ.get(CASE_ID_KEY_ENV):
        return value.encode()
    if not CASE_ID_KEY_FILE.exists():
        CASE_ID_KEY_FILE.parent.mkdir(parents=True, exist_ok=True)
        CASE_ID_KEY_FILE.touch(mode=0o600)
        CASE_ID_KEY_FILE.write_text(secrets.token_hex(32))
    return CASE_ID_KEY_FILE.read_text().strip().encode()


def is_test_path(path: str) -> bool:
    return bool(TEST_PATH.search(path))


def is_test_module(path: str) -> bool:
    name = path.rsplit("/", 1)[-1]
    return name.endswith(".py") and (name.startswith("test_") or name.endswith("_test.py"))


def problem_statement(record: PullRequestRecord) -> str | None:
    """Title and body of each linked issue in the same repo, or None if the PR links none."""
    issues = [i for i in record.linked_issues if i.repo == record.repo]
    if not issues:
        return None
    return "\n\n".join(f"{i.title}\n\n{i.body}".strip() for i in issues)


def split_diff(clone: Path, start_sha: str, end_sha: str, package_dir: str) -> tuple[str, str, list[str]]:
    """Split the diff inside ``package_dir`` into (source patch, test patch, changed test paths)."""
    scope = [] if package_dir == "." else [package_dir]
    changed = [
        p
        for p in _git(
            clone, "--literal-pathspecs", "diff", "--name-only", "-z", "--no-renames", start_sha, end_sha, "--", *scope
        ).split("\0")
        if p
    ]
    tests = [p for p in changed if is_test_path(p)]
    sources = [p for p in changed if not is_test_path(p)]

    def diff(paths: list[str]) -> str:
        # Literal pathspecs: a name such as ``src/[t]ests/x.py`` would otherwise also match ``src/tests/x.py``.
        args = ("--literal-pathspecs", "diff", "--binary", "--no-renames", start_sha, end_sha, "--", *paths)
        return _git(clone, *args) if paths else ""

    return diff(sources), diff(tests), tests


def parse_junit(xml: str) -> dict[str, str]:
    """Map ``classname::name`` to ``passed``, ``failed`` (an assertion), ``error`` or ``skipped``.

    A failure raised by an import (``ImportError``, ``ModuleNotFoundError``) is an ``error``, as in
    Change2Task's lifecycle: it shows something is missing, not that the behavior is wrong.
    """
    outcomes: dict[str, str] = {}
    for case in ET.fromstring(xml).iter("testcase"):
        test_id = f"{case.get('classname', '')}::{case.get('name', '')}"
        failure = case.find("failure")
        import_failure = failure is not None and _IMPORT_ERROR.match(failure.get("message", ""))
        if case.find("error") is not None or import_failure:
            outcomes[test_id] = "error"
        elif failure is not None:
            outcomes[test_id] = "failed"
        elif case.find("skipped") is not None:
            outcomes[test_id] = "skipped"
        else:
            outcomes[test_id] = "passed"
    return outcomes


Patch = tuple[str, Sequence[str]]
"""A patch file name under /task, and the paths to leave out when applying it."""


def test_command(spec: EnvironmentSpec, test_files: list[str], patches: list[Patch]) -> str:
    """Apply ``patches`` in order, run ``test_files``, then print the JUnit XML after a marker line."""
    applies = [
        " ".join(["git apply --whitespace=nowarn", *(f"--exclude={shlex.quote(p)}" for p in exclude), f"/task/{name}"])
        for name, exclude in patches
    ]
    prefix = "" if spec.package_dir == "." else f"{spec.package_dir}/"
    files = " ".join(shlex.quote(f.removeprefix(prefix)) for f in test_files)
    run = f"hatch test -py {spec.python} -- -p no:cacheprovider --junit-xml=/tmp/results.xml {files}"
    steps = [f"cd {REPO_DIR}"]
    if applies:
        steps.append(f"{{ {' && '.join(applies)} || exit {_APPLY_FAILED}; }}")
    steps += [f"cd {shlex.quote(spec.workdir)}", f"{{ {run}; echo {_JUNIT_MARKER}; cat /tmp/results.xml; }}"]
    return " && ".join(steps)


def run_tests(
    runtime: ContainerRuntime,
    spec: EnvironmentSpec,
    task_dir: Path,
    test_files: list[str],
    patches: list[Patch],
    timeout: float = 3600,
) -> dict[str, str] | None:
    """Outcomes per test in a fresh grading container, or None if a patch didn't apply or no report came back."""
    # A frozen image is run by its ID, so a later rebuild of the same tag can't change what a saved case grades on.
    result = runtime.run(
        spec.image_ids.get(spec.base_tag, spec.base_tag),
        test_command(spec, test_files, patches),
        mounts={task_dir: "/task"},
        timeout=timeout,
        user=RUNNER_USER,
    )
    if result.returncode == _APPLY_FAILED or _JUNIT_MARKER not in result.stdout:
        logger.warning("tag=<%s>, exit=<%d> | no test report", spec.base_tag, result.returncode)
        return None
    # The last marker is the one echoed after pytest exits; a test may print the marker too.
    report = result.stdout.rsplit(_JUNIT_MARKER, 1)[1].strip()
    try:
        return parse_junit(report)
    except ET.ParseError:
        logger.warning("tag=<%s> | test report is not valid junit xml", spec.base_tag)
        return None


def classify_tests(before: dict[str, str], after_runs: list[dict[str, str]]) -> tuple[list[str], list[str]]:
    """(fail-to-pass, pass-to-pass); a test must pass in every run after the fix, so flaky tests drop out."""
    stable = set.intersection(*(set(t for t, o in run.items() if o == "passed") for run in after_runs))
    # A module skipped as a whole (importorskip, pytestmark) reports one ``::<module>`` entry and no tests.
    skipped = [t.removeprefix("::") for t, o in before.items() if t.startswith("::") and o == "skipped"]

    def missing_before(test: str) -> bool:
        classname = test.split("::", 1)[0]
        return test not in before and not any(classname == m or classname.startswith(f"{m}.") for m in skipped)

    # Missing before counts as failing: a test module that doesn't import before the fix reports nothing.
    fail_to_pass = sorted(t for t in stable if before.get(t) in ("failed", "error") or missing_before(t))
    pass_to_pass = sorted(t for t in stable if before.get(t) == "passed")
    return fail_to_pass, pass_to_pass


Outcomes = dict[str, str]


def run_states(
    runtime: ContainerRuntime,
    spec: EnvironmentSpec,
    out: Path,
    test_patch: str,
    source_patch: str,
    test_files: list[str],
    before_runs: int = 1,
    after_runs: int = RERUNS,
) -> tuple[list[Outcomes], list[Outcomes]] | str:
    """Build both images, then run the tests before and after the source patch: (before runs, after runs).

    Returns why it failed instead if an image didn't build or a run gave no report.
    ``out/base/repo`` must hold the start tree.
    """
    base, agent = write_contexts(spec, out)
    try:
        runtime.build(base, spec.base_tag)
        runtime.build(agent, spec.agent_tag)
    except subprocess.CalledProcessError:
        return "image build failed"
    task_dir = _task_dir(out / "task", {"test.patch": test_patch, "source.patch": source_patch})
    before = [run_tests(runtime, spec, task_dir, test_files, [("test.patch", ())]) for _ in range(before_runs)]
    after = [
        run_tests(runtime, spec, task_dir, test_files, [("test.patch", ()), ("source.patch", ())])
        for _ in range(after_runs)
    ]
    if any(run is None for run in before + after):
        return "tests did not run"
    return [r for r in before if r is not None], [r for r in after if r is not None]


StatementGenerator = Callable[[PullRequestRecord, str], str]
"""Writes a problem statement from a PR and its source patch, e.g. wrapping ``statements.generate_statement``."""

Fallback = Callable[[PullRequestRecord, str, Literal["issue", "generated"]], "FixCase | None"]
"""Builds a case another way when the pre-merge commit doesn't build or run its tests; gets the
PR, its problem statement and where the statement came from."""


class FixInputs(BaseModel):
    """What ``build_fix_case`` takes from a PR before it needs a container, and how far the build got.

    Attributes:
        skipped: Why the PR gives no case, at whichever step it stopped.
        interfaces: Functions, methods and classes the source patch adds or changes (``changed_interfaces``).
        tests_run: True once the build reached the container; ``fix-cases --inputs-only`` stops before it.
    """

    repo: str
    pr: int
    skipped: str | None = None
    problem_statement: str = ""
    statement_source: Literal["issue", "generated"] | None = None
    environment: EnvironmentSpec | None = None
    source_patch: str = ""
    test_patch: str = ""
    test_files: list[str] = Field(default_factory=list)
    interfaces: list[Interface] = Field(default_factory=list)
    tags: list[str] = Field(default_factory=list)
    hinted_interfaces: list[Interface] = Field(default_factory=list)
    tests_run: bool = False


def prepare_fix_case(
    record: PullRequestRecord, clones: Path, work: Path, generate: StatementGenerator | None = None
) -> FixInputs:
    """The start commit, environment, patches, test modules, statement and tags: everything before the container.

    A PR with no linked issue gets a generated statement when ``generate`` is given, and stops if that statement
    leaks the fix.
    """
    inputs = FixInputs(repo=record.repo, pr=record.number)

    def stop(reason: str) -> FixInputs:
        inputs.skipped = reason
        return inputs

    statement = problem_statement(record)
    if statement is None and generate is None:
        return stop("no linked issue in the same repo")
    merge = record.merge_commit_sha
    if merge is None:
        return stop("no merge commit")
    clone = ensure_clone(record.repo, clones)
    ensure_commit(clone, merge)
    start = pr_start_sha(clone, record)
    if start is None:
        return stop("the merge commit's diff misses files the PR changed (a rebase merge)")
    tree = _work_dir(work, record) / "base" / "repo"
    if not tree.exists():
        export_tree(clone, start, tree)
    spec = inputs.environment = spec_for(clone, record.repo, start, tree)
    source_patch, test_patch, changed_tests = split_diff(clone, start, merge, spec.package_dir)
    inputs.source_patch, inputs.test_patch = source_patch, test_patch
    if not source_patch or not test_patch:
        # Changes outside the package (harness-sdk's shared/model-info.json, copied in at env create) are out of scope.
        outside = spec.package_dir != "." and any(not p.startswith(f"{spec.package_dir}/") for p in record.files)
        note = f" in {spec.package_dir}/ (it also changes files outside it)" if outside else ""
        return stop(f"needs both a source change and a test change{note}")
    inputs.test_files = [p for p in changed_tests if is_test_module(p) and _exists_after(clone, merge, p)]
    if not inputs.test_files:
        return stop("test patch touches no test module")
    inputs.interfaces = changed_interfaces(clone, start, merge, patch_paths(source_patch))
    if statement is not None:
        inputs.problem_statement, inputs.statement_source = statement, "issue"
    else:
        assert generate is not None
        inputs.problem_statement, inputs.statement_source = generate(record, source_patch), "generated"
        if leaks := find_leaks(inputs.problem_statement, source_patch, inputs.interfaces):
            return stop(f"generated statement leaks the fix: {[leak.text for leak in leaks]}")
    inputs.tags, inputs.hinted_interfaces = tag_case(inputs.problem_statement, test_patch, inputs.interfaces)
    spec.hidden_paths = [p for p in changed_tests if (tree / p).exists()]
    return inputs


def build_fix_case(
    record: PullRequestRecord,
    clones: Path,
    work: Path,
    runtime: ContainerRuntime,
    reruns: int = RERUNS,
    generate: StatementGenerator | None = None,
    fallback: Fallback | None = None,
    inputs: FixInputs | None = None,
) -> FixCase | None:
    """Build and validate one case, or None with a logged reason when the PR doesn't qualify.

    ``inputs`` is ``prepare_fix_case``'s result when the caller already has it (made here otherwise); it is
    updated with how far the build got. A case with a generated statement is never eligible for the test set.
    When the images don't build or the tests don't run, the PR goes to ``fallback`` if one is given.
    """
    inputs = inputs or prepare_fix_case(record, clones, work, generate)
    if inputs.skipped:
        return _skip(record, inputs.skipped)
    spec, source = inputs.environment, inputs.statement_source or "issue"
    assert spec is not None, "prepare_fix_case sets the environment of every PR it doesn't skip"
    inputs.tests_run = True
    out = _work_dir(work, record)
    runs = run_states(runtime, spec, out, inputs.test_patch, inputs.source_patch, inputs.test_files, after_runs=reruns)
    if isinstance(runs, str):
        if fallback is not None:
            logger.info("repo=<%s>, pr=<%d>, reason=<%s> | trying the fallback", record.repo, record.number, runs)
            return fallback(record, inputs.problem_statement, source)
        inputs.skipped = runs
        return _skip(record, runs)
    fail_to_pass, pass_to_pass = classify_tests(runs[0][0], runs[1])
    if fallback is not None and not any(o == "passed" for run in runs[1] for o in run.values()):
        # Everything errors even with the fix (dependency drift, a collection error): the start commit is broken.
        logger.info("repo=<%s>, pr=<%d> | no test passes with the fix; trying the fallback", record.repo, record.number)
        return fallback(record, inputs.problem_statement, source)
    if not fail_to_pass:
        inputs.skipped = "no test fails before the fix and passes after it"
        return _skip(record, inputs.skipped)

    return FixCase(
        case_id=case_id(record.repo, record.number),
        repo=record.repo,
        pr=record.number,
        start_sha=spec.start_sha,
        problem_statement=inputs.problem_statement,
        linked_issues=[i.number for i in record.linked_issues],
        environment=spec,
        source_patch=inputs.source_patch,
        test_patch=inputs.test_patch,
        test_files=inputs.test_files,
        fail_to_pass=fail_to_pass,
        pass_to_pass=pass_to_pass,
        pr_author_type=record.author.type,
        merged_at=record.merged_at.isoformat(),
        statement_source=source,
        tags=inputs.tags,
        hinted_interfaces=inputs.hinted_interfaces,
    )


def _work_dir(work: Path, record: PullRequestRecord) -> Path:
    return work / record.repo.replace("/", "__") / f"pr-{record.number}"


def judge_fix_case(case: FixCase, judges: Judges) -> FixCase:
    """Add one verdict per judge to ``case`` (in place), tag what they flagged, and return it."""
    case.judge_verdicts = judge_case(case.problem_statement, case.source_patch, case.test_patch, judges)
    case.tags = [t for t in case.tags if t not in FLAG_TAGS.values()] + flag_tags(case.judge_verdicts)
    return case


def grade_fix(case: FixCase, agent_patch: str, runtime: ContainerRuntime, timeout: float = 3600) -> FixGrade:
    """Grade a patch made in the agent image; ``passed`` is the test-set score, ``score`` the training one.

    The agent's edits to test paths, test config and startup hooks (``sitecustomize.py``,
    ``usercustomize.py``, ``.pth`` files) are dropped. Source code the tests import can still change how
    pytest reports; only a mutant check (plan.md Phase 3) would catch that. ``score`` is the share of
    fail-to-pass tests now passing times the share of pass-to-pass tests still passing (Repo2RLEnv).
    """
    patches: list[Patch] = [("test.patch", ())]
    if agent_patch.strip():
        patches.insert(0, ("agent.patch", _protected_paths(agent_patch)))
    # Under the home directory, which Finch's VM shares on macOS; the system temp directory isn't shared.
    GRADING_DIR.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=GRADING_DIR) as tmp:
        task_dir = _task_dir(Path(tmp) / "task", {"agent.patch": agent_patch, "test.patch": case.test_patch})
        outcomes = run_tests(runtime, case.environment, task_dir, case.test_files, patches, timeout=timeout)
    if outcomes is None:
        return FixGrade(passed=False, score=0.0, fail_to_pass_passed=0, pass_to_pass_passed=0, applied=False)
    f2p = sum(outcomes.get(t) == "passed" for t in case.fail_to_pass)
    p2p = sum(outcomes.get(t) == "passed" for t in case.pass_to_pass)
    score = (f2p / len(case.fail_to_pass)) * (p2p / len(case.pass_to_pass) if case.pass_to_pass else 1.0)
    return FixGrade(
        passed=f2p == len(case.fail_to_pass) and p2p == len(case.pass_to_pass),
        score=score,
        fail_to_pass_passed=f2p,
        pass_to_pass_passed=p2p,
    )


def check_case(case: FixCase, runtime: ContainerRuntime) -> bool:
    """The reference fix must score 1.0 and an empty patch 0 (Repo2RLEnv's check)."""
    reference, empty = grade_fix(case, case.source_patch, runtime), grade_fix(case, "", runtime)
    ok = reference.applied and empty.applied and reference.score == 1.0 and empty.score == 0.0
    if not ok:
        logger.warning(
            "case=<%s>, reference=<%s>, empty=<%s> | case failed its check", case.case_id, reference.score, empty.score
        )
    return ok


def _task_dir(path: Path, files: dict[str, str]) -> Path:
    """Write the patches the container mounts at /task, readable by the container's unprivileged user."""
    path.mkdir(parents=True, exist_ok=True)
    path.chmod(0o755)
    for name, text in files.items():
        (path / name).write_text(text)
        (path / name).chmod(0o644)
    return path


def _protected_paths(patch: str) -> list[str]:
    """Paths in ``patch`` that the agent may not change: test paths, test config files and startup hooks."""
    protected = []
    for path in patch_paths(patch):
        name = path.rsplit("/", 1)[-1]
        if is_test_path(path) or name in TEST_CONFIG_FILES or name in STARTUP_FILES or name.endswith(".pth"):
            protected.append(path)
    return protected


def _exists_after(clone: Path, sha: str, path: str) -> bool:
    found = subprocess.run(["git", "-C", str(clone), "cat-file", "-e", f"{sha}:{path}"], capture_output=True)
    return found.returncode == 0


def _skip(record: PullRequestRecord, reason: str) -> FixCase | None:
    """Log why a PR is not a case; returns None so callers can ``return _skip(...)``."""
    logger.info("repo=<%s>, pr=<%d>, reason=<%s> | skipped", record.repo, record.number, reason)
    return None


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True, text=True).stdout
