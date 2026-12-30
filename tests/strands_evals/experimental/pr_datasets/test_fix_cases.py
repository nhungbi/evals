import hashlib
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import pytest

from strands_evals.experimental.pr_datasets import Author, AuthorType, LinkedIssue, PullRequestRecord
from strands_evals.experimental.pr_datasets import fix_cases as fc
from strands_evals.experimental.pr_datasets.environment import EnvironmentSpec
from strands_evals.experimental.pr_datasets.judges import JudgeVerdict
from strands_evals.experimental.pr_datasets.quality import Interface

NOW = datetime(2026, 12, 1, tzinfo=timezone.utc)
GIT = ["git", "-c", "user.name=t", "-c", "user.email=t@t", "-c", "commit.gpgsign=false"]


def _git(repo: Path, *args: str) -> str:
    return subprocess.run([*GIT, "-C", str(repo), *args], check=True, capture_output=True, text=True).stdout.strip()


def _junit(**outcomes: str) -> str:
    cases = []
    for name, outcome in outcomes.items():
        inner = {"failed": "<failure/>", "skipped": "<skipped/>", "error": "<error/>"}.get(outcome, "")
        cases.append(f'<testcase classname="tests.test_a" name="{name}">{inner}</testcase>')
    return f"<testsuites><testsuite>{''.join(cases)}</testsuite></testsuites>"


def _record(issues=((1, "Bug", "It breaks"),), repo="strands-agents/evals", merge_sha="m"):
    return PullRequestRecord(
        repo=repo,
        number=5,
        url="u",
        title="fix",
        body="",
        author=Author(login="a"),
        created_at=NOW,
        merged_at=NOW,
        base_ref="main",
        base_sha="b",
        head_sha="h",
        merge_commit_sha=merge_sha,
        linked_issues=[
            LinkedIssue(repo=r, number=n, title=t, body=b, url="u", created_at=NOW)
            for n, t, b, *rest in issues
            for r in [rest[0] if rest else repo]
        ],
    )


def _spec(package_dir="strands-py"):
    return EnvironmentSpec(repo="o/r", start_sha="abc", start_date=NOW, package_dir=package_dir)


@pytest.mark.parametrize(
    ("path", "expected"),
    [
        ("tests/strands/test_agent.py", True),
        ("strands-py/tests/x/helpers.py", True),
        ("strands-py/tests_integ/test_x.py", True),
        ("src/conftest.py", True),
        ("src/strands/agent_test.py", True),
        ("src/strands/models/latest.py", False),
        ("src/strands/pytest_plugin.py", False),
        ("src/strands/contest.py", False),
    ],
)
def test_is_test_path(path, expected):
    assert fc.is_test_path(path) is expected


def test_is_test_module():
    assert fc.is_test_module("tests/test_a.py")
    assert fc.is_test_module("tests/a_test.py")
    assert not fc.is_test_module("tests/conftest.py")
    assert not fc.is_test_module("tests/fixtures/data.json")


def test_problem_statement_joins_same_repo_issues_only():
    record = _record(issues=((1, "Bug", "It breaks"), (2, "Other", "x", "other/repo"), (3, "Also", "")))

    assert fc.problem_statement(record) == "Bug\n\nIt breaks\n\nAlso"
    assert fc.problem_statement(_record(issues=())) is None


def test_split_diff_scopes_to_package_and_splits_tests(tmp_path):
    repo = tmp_path / "r"
    (repo / "strands-py" / "src").mkdir(parents=True)
    (repo / "strands-py" / "tests").mkdir()
    (repo / "strands-ts").mkdir()
    _git(tmp_path, "init", "-q", str(repo))
    (repo / "strands-py" / "src" / "a.py").write_text("1\n")
    (repo / "strands-py" / "tests" / "test_a.py").write_text("1\n")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "start")
    start = _git(repo, "rev-parse", "HEAD")
    (repo / "strands-py" / "src" / "a.py").write_text("2\n")
    (repo / "strands-py" / "tests" / "test_a.py").write_text("2\n")
    (repo / "strands-ts" / "b.ts").write_text("2\n")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "fix")

    source, tests, test_paths = fc.split_diff(repo, start, "HEAD", "strands-py")

    assert "strands-py/src/a.py" in source and "test_a.py" not in source and "b.ts" not in source
    assert "strands-py/tests/test_a.py" in tests and "src/a.py" not in tests
    assert test_paths == ["strands-py/tests/test_a.py"]


def test_parse_junit():
    assert fc.parse_junit(_junit(a="passed", b="failed", c="skipped", d="error")) == {
        "tests.test_a::a": "passed",
        "tests.test_a::b": "failed",
        "tests.test_a::c": "skipped",
        "tests.test_a::d": "error",
    }


def test_classify_tests_needs_every_run_after_to_pass():
    before = {"new_fail": "failed", "keep": "passed", "flaky": "failed"}
    after = [
        {"new_fail": "passed", "keep": "passed", "flaky": "passed", "added": "passed"},
        {"new_fail": "passed", "keep": "passed", "flaky": "failed", "added": "passed"},
    ]

    assert fc.classify_tests(before, after) == (["added", "new_fail"], ["keep"])


def test_test_command_applies_in_order_with_excludes_and_strips_the_package_prefix():
    command = fc.test_command(
        _spec(), ["strands-py/tests/test a.py"], [("agent.patch", ["tests/x.py"]), ("test.patch", ())]
    )

    assert command.startswith("cd /app && { git apply --whitespace=nowarn --exclude=tests/x.py /task/agent.patch")
    assert "&& git apply --whitespace=nowarn /task/test.patch || exit 97; }" in command
    assert "cd /app/strands-py && { hatch test -py 3.12 -- -p no:cacheprovider" in command
    assert "--junit-xml=/tmp/results.xml 'tests/test a.py'; echo =====PR-DATASETS-JUNIT=====" in command


def test_protected_paths_cover_test_config_renames_and_odd_names(tmp_path):
    """A real git patch: config files pytest 9 reads, a rename into tests/, a space and a non-ASCII name."""
    repo = tmp_path / "r"
    (repo / "src").mkdir(parents=True)
    (repo / "tests").mkdir()
    (repo / "src" / "helper.py").write_text("h\n")
    (repo / "tests" / "test x.py").write_text("x\n")
    (repo / "tests" / "tést.py").write_text("y\n")
    _git(tmp_path, "init", "-q", str(repo))
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "a")
    _git(repo, "mv", "src/helper.py", "tests/conftest.py")
    for name in ("src/a.py", "strands-py/.pytest.ini", "strands-py/pytest.toml", "pyproject.toml", "hatch.toml"):
        (repo / name).parent.mkdir(parents=True, exist_ok=True)
        (repo / name).write_text("z\n")
    (repo / "tests" / "test x.py").write_text("x2\n")
    (repo / "tests" / "tést.py").write_text("y2\n")
    _git(repo, "add", "-A")
    patch = subprocess.run(
        ["git", "-C", str(repo), "diff", "--cached", "-M"], check=True, capture_output=True, text=True
    ).stdout

    assert fc._protected_paths(patch) == [
        "hatch.toml",
        "pyproject.toml",
        "strands-py/.pytest.ini",
        "strands-py/pytest.toml",
        "tests/conftest.py",
        "tests/test x.py",
        "tests/tést.py",
    ]


class FakeRuntime:
    """Returns JUnit reports in order, one per run; ``None`` means the run printed no report."""

    def __init__(self, reports, returncode=1):
        self.reports = list(reports)
        self.returncode = returncode
        self.runs = []
        self.built = []

    def build(self, context, tag):
        self.built.append(tag)

    def run(self, tag, command, mounts=None, timeout=None, user=None, **kwargs):
        task = next(iter(mounts))
        self.runs.append(
            {"tag": tag, "command": command, "user": user, "files": sorted(p.name for p in task.iterdir())}
        )
        report = self.reports.pop(0)
        stdout = "" if report is None else f"log\n{fc._JUNIT_MARKER}\n{report}"
        return subprocess.CompletedProcess([], self.returncode, stdout=stdout, stderr="")


def _case(**overrides):
    values = {
        "case_id": "task_x",
        "repo": "o/r",
        "pr": 5,
        "start_sha": "abc",
        "problem_statement": "Bug",
        "linked_issues": [1],
        "environment": _spec("."),
        "source_patch": "diff --git a/src/a.py b/src/a.py\n",
        "test_patch": "diff --git a/tests/test_a.py b/tests/test_a.py\n",
        "test_files": ["tests/test_a.py"],
        "fail_to_pass": ["tests.test_a::f1", "tests.test_a::f2"],
        "pass_to_pass": ["tests.test_a::p1", "tests.test_a::p2"],
        "merged_at": NOW.isoformat(),
    }
    values.update(overrides)
    return fc.FixCase(**values)


def test_grade_fix_scores_pass_fail_and_partial_credit():
    runtime = FakeRuntime([_junit(f1="passed", f2="failed", p1="passed", p2="passed")])

    agent_patch = "".join(
        f"diff --git a/{p} b/{p}\n--- a/{p}\n+++ b/{p}\n@@ -1 +1 @@\n-old\n+new\n"
        for p in ("src/a.py", "tests/test_a.py")
    )
    grade = fc.grade_fix(_case(), agent_patch, runtime)

    assert (grade.passed, grade.score, grade.fail_to_pass_passed, grade.pass_to_pass_passed) == (False, 0.5, 1, 2)
    run = runtime.runs[0]
    assert run["user"] == "runner" and run["files"] == ["agent.patch", "test.patch"]
    assert "--exclude=tests/test_a.py /task/agent.patch" in run["command"]


def test_grade_fix_with_an_empty_patch_applies_only_the_tests():
    runtime = FakeRuntime([_junit(f1="failed", f2="failed", p1="passed", p2="passed")])

    grade = fc.grade_fix(_case(), "", runtime)

    assert grade.score == 0.0
    assert "/task/agent.patch" not in runtime.runs[0]["command"]


def test_grade_fix_without_a_report_is_not_applied():
    grade = fc.grade_fix(_case(), "x", FakeRuntime([None]))

    assert (grade.applied, grade.score) == (False, 0.0)


def test_check_case_needs_reference_one_and_empty_zero():
    full = _junit(f1="passed", f2="passed", p1="passed", p2="passed")
    empty = _junit(f1="failed", f2="failed", p1="passed", p2="passed")

    assert fc.check_case(_case(), FakeRuntime([full, empty]))
    assert not fc.check_case(_case(), FakeRuntime([full, full]))
    assert not fc.check_case(_case(), FakeRuntime([full, None])), "an empty run with no report is not a 0"
    assert not fc.check_case(_case(), FakeRuntime([None, empty]))


def test_agent_view_is_the_allowlist():
    assert _case().agent_view() == {"case_id": "task_x", "problem_statement": "Bug"}
    hinted = _case(
        hinted_interfaces=[Interface(kind="Function", qualname="mget", path="src/db.py", signature="mget(k)")]
    )
    assert hinted.agent_view()["interfaces"] == "Type: Function\nName: mget\nPath: src/db.py\nSignature: mget(k)"


def test_test_set_eligibility():
    ok = [JudgeVerdict(issue_clarity=0, test_scope=1)] * 3
    flagged = [JudgeVerdict(issue_clarity=2, test_scope=0), *ok[:2]]
    failed = [JudgeVerdict(issue_clarity=None, test_scope=None, uncertain_reasons={"error": "throttled"}), *ok[:2]]

    assert _case(judge_verdicts=ok).test_set_eligible
    assert _case().test_set_blockers == ["not judged"]
    assert _case(judge_verdicts=failed).test_set_blockers == ["a judge call failed"]
    assert _case(judge_verdicts=flagged, tags=["underspecified"]).test_set_eligible, "a flag is a tag, not a drop"
    assert _case(judge_verdicts=ok, tags=["B2", "B2-private"]).test_set_eligible
    assert not _case(judge_verdicts=ok, statement_source="generated").test_set_eligible
    port = _case(judge_verdicts=ok, tags=["port"])
    assert port.test_set_eligible and port.task == "port" and _case().task == "fix", "a port is its own task type"
    assert not _case(judge_verdicts=ok, pr_author_type=AuthorType.STRANDLY).test_set_eligible
    assert not _case(judge_verdicts=ok, tags=["leftover-hint"]).test_set_eligible
    assert _case(judge_verdicts=ok, tags=["B2", "B3"]).test_set_eligible
    assert fc.case_id("o/r", 5) == fc.case_id("o/r", 5) != fc.case_id("o/r", 6)
    assert fc.case_id("o/r", 5).startswith("task_")


def test_judging_tags_what_any_judge_flagged(monkeypatch):
    verdicts = [JudgeVerdict(issue_clarity=0, test_scope=3), JudgeVerdict(issue_clarity=1, test_scope=0)]
    monkeypatch.setattr(fc, "judge_case", lambda statement, source, tests, judges: verdicts)
    case = _case(tags=["B3", "underspecified"])

    fc.judge_fix_case(case, {})

    assert case.tags == ["B3", "test-scope"], "judging again replaces the old flags"
    assert case.test_set_eligible


@pytest.fixture
def pr_clone(tmp_path):
    """Start commit, then a PR that fixes src/a.py and adds a test, merged with a merge commit."""
    repo = tmp_path / "clone"
    (repo / "src").mkdir(parents=True)
    (repo / "tests").mkdir()
    _git(tmp_path, "init", "-q", "-b", "main", str(repo))
    (repo / "pyproject.toml").write_text("[project]\nname='x'\n")
    (repo / "src" / "a.py").write_text("bug\n")
    (repo / "tests" / "test_a.py").write_text("old\n")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "start")
    _git(repo, "checkout", "-q", "-b", "pr")
    (repo / "src" / "a.py").write_text("fixed\n")
    (repo / "tests" / "test_a.py").write_text("new\n")
    _git(repo, "commit", "-q", "-am", "fix")
    _git(repo, "checkout", "-q", "main")
    _git(repo, "merge", "-q", "--no-ff", "-m", "merge", "pr")
    return repo


def test_build_fix_case_validates_and_hides_changed_tests(pr_clone, tmp_path, monkeypatch):
    monkeypatch.setattr(fc, "ensure_clone", lambda repo, clones: pr_clone)
    record = _record(merge_sha=_git(pr_clone, "rev-parse", "HEAD"))
    record.files = ["src/a.py", "tests/test_a.py"]
    before = _junit(old="passed", new="failed")
    after = _junit(old="passed", new="passed")
    runtime = FakeRuntime([before, after, after, after])

    case = fc.build_fix_case(record, tmp_path / "clones", tmp_path / "work", runtime)

    assert case is not None
    assert (case.fail_to_pass, case.pass_to_pass) == (["tests.test_a::new"], ["tests.test_a::old"])
    assert case.test_files == ["tests/test_a.py"] and case.hidden_paths == ["tests/test_a.py"]
    assert "src/a.py" in case.source_patch and "tests/test_a.py" in case.test_patch
    assert case.start_sha == _git(pr_clone, "rev-parse", "HEAD^1")
    assert len(runtime.built) == 2 and len(runtime.runs) == 4
    assert (
        "rm -rf -- tests/test_a.py"
        in (tmp_path / "work" / "strands-agents__evals" / "pr-5" / "agent" / "Dockerfile").read_text()
    )


def test_build_fix_case_drops_a_pr_with_no_fail_to_pass(pr_clone, tmp_path, monkeypatch):
    monkeypatch.setattr(fc, "ensure_clone", lambda repo, clones: pr_clone)
    record = _record(merge_sha=_git(pr_clone, "rev-parse", "HEAD"))
    same = _junit(old="passed", new="passed")

    assert fc.build_fix_case(record, tmp_path / "c", tmp_path / "w", FakeRuntime([same] * 4)) is None


def test_build_fix_case_generates_a_statement_without_an_issue_and_drops_leaks(pr_clone, tmp_path, monkeypatch):
    monkeypatch.setattr(fc, "ensure_clone", lambda repo, clones: pr_clone)
    record = _record(issues=(), merge_sha=_git(pr_clone, "rev-parse", "HEAD"))
    before, after = _junit(old="passed", new="failed"), _junit(old="passed", new="passed")

    case = fc.build_fix_case(
        record, tmp_path / "c", tmp_path / "w", FakeRuntime([before] + [after] * 3), generate=lambda r, p: "It breaks"
    )
    leaked = fc.build_fix_case(record, tmp_path / "c", tmp_path / "w2", FakeRuntime([]), generate=lambda r, p: "a.py")

    assert case is not None and case.statement_source == "generated" and not case.test_set_eligible
    assert leaked is None


def test_prepare_fix_case_needs_no_container_and_the_build_records_how_far_it_got(pr_clone, tmp_path, monkeypatch):
    monkeypatch.setattr(fc, "ensure_clone", lambda repo, clones: pr_clone)
    record = _record(merge_sha=_git(pr_clone, "rev-parse", "HEAD"))

    inputs = fc.prepare_fix_case(record, tmp_path / "c", tmp_path / "w")

    assert (inputs.skipped, inputs.tests_run, inputs.statement_source) == (None, False, "issue")
    assert inputs.environment is not None and inputs.environment.start_sha == _git(pr_clone, "rev-parse", "HEAD^1")
    assert "src/a.py" in inputs.source_patch and inputs.test_files == ["tests/test_a.py"]
    same = _junit(old="passed", new="passed")
    assert fc.build_fix_case(record, tmp_path / "c", tmp_path / "w", FakeRuntime([same] * 4), inputs=inputs) is None
    assert inputs.tests_run and inputs.skipped == "no test fails before the fix and passes after it"


def test_build_fix_case_skips_without_issue_or_merge_commit(tmp_path):
    runtime = FakeRuntime([])

    assert fc.build_fix_case(_record(issues=()), tmp_path, tmp_path, runtime) is None
    assert fc.build_fix_case(_record(merge_sha=None), tmp_path, tmp_path, runtime) is None
    assert runtime.runs == []


def test_classify_tests_does_not_count_a_skipped_test_as_failing_before():
    after = [{"t::a": "passed", "t::b": "passed", "t::c": "passed", "t::d": "passed"}] * 3
    before = {"t::a": "skipped", "t::b": "failed", "t::c": "error"}
    assert fc.classify_tests(before, after) == (["t::b", "t::c", "t::d"], [])


def test_parse_junit_counts_an_import_failure_as_an_error():
    xml = (
        '<testsuites><testsuite><testcase classname="t" name="a">'
        "<failure message=\"ImportError: cannot import name 'x'\"/></testcase>"
        '<testcase classname="t" name="b"><failure message="assert 1 == 2"/></testcase></testsuite></testsuites>'
    )
    assert fc.parse_junit(xml) == {"t::a": "error", "t::b": "failed"}


def test_hidden_paths_come_from_the_environment():
    case = _case()
    case.environment.hidden_paths = ["tests/test_a.py"]
    assert case.hidden_paths == ["tests/test_a.py"] and "hidden_paths" not in case.model_dump()


def test_split_diff_keeps_renames_and_odd_paths(tmp_path):
    repo = tmp_path / "r"
    (repo / "src").mkdir(parents=True)
    (repo / "tests").mkdir()
    (repo / "src" / "old.py").write_text("x = 1\n")
    (repo / "tests" / "test b.py").write_text("t\n")
    _git(tmp_path, "init", "-q", str(repo))
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "a")
    start = _git(repo, "rev-parse", "HEAD")
    _git(repo, "mv", "src/old.py", "src/new.py")
    (repo / "tests" / "test b.py").write_text("t2\n")
    _git(repo, "commit", "-q", "-am", "b")

    source, tests, test_paths = fc.split_diff(repo, start, _git(repo, "rev-parse", "HEAD"), ".")

    assert "deleted file mode" in source and "new file mode" in source
    assert test_paths == ["tests/test b.py"] and "t2" in tests


def test_case_ids_are_keyed_so_the_pr_cannot_be_recovered(monkeypatch):
    first = fc.case_id("strands-agents/harness-sdk", 7309)
    assert first == fc.case_id("strands-agents/harness-sdk", 7309), "the same key gives the same ID"
    unkeyed = "task_" + hashlib.sha256(b"strands-agents/harness-sdk#7309").hexdigest()[:12]
    assert first != unkeyed, "trying PR numbers against an unkeyed hash finds nothing"
    monkeypatch.setenv(fc.CASE_ID_KEY_ENV, "another-key")
    assert fc.case_id("strands-agents/harness-sdk", 7309) != first


def test_case_id_key_file_is_made_once_and_kept_private(monkeypatch, tmp_path):
    monkeypatch.delenv(fc.CASE_ID_KEY_ENV)
    monkeypatch.setattr(fc, "CASE_ID_KEY_FILE", tmp_path / "k" / "case-id.key")
    first = fc.case_id("o/r", 1)
    assert fc.case_id("o/r", 1) == first
    assert (tmp_path / "k" / "case-id.key").stat().st_mode & 0o077 == 0


def test_startup_hooks_are_protected_from_the_agent_patch():
    names = ("src/sitecustomize.py", "src/usercustomize.py", "src/fake.pth", "src/fakepass.py", "src/a.py")
    patch = "".join(
        f"diff --git a/{p} b/{p}\nnew file mode 100644\n--- /dev/null\n+++ b/{p}\n@@ -0,0 +1 @@\n+x\n" for p in names
    )
    assert fc._protected_paths(patch) == ["src/fake.pth", "src/sitecustomize.py", "src/usercustomize.py"]


def test_classify_tests_does_not_count_tests_in_a_module_skipped_before():
    """A module-level ``importorskip`` or ``pytestmark`` skip reports one ``::<module>`` entry and no tests."""
    before = {"::tests.test_skip": "skipped", "tests.test_other::old": "failed"}
    after = [
        {
            "tests.test_skip::new": "passed",
            "tests.test_skip.TestX::new": "passed",
            "tests.test_skip2::new": "passed",
            "tests.test_other::old": "passed",
        }
    ] * 3

    assert fc.classify_tests(before, after) == (["tests.test_other::old", "tests.test_skip2::new"], [])


def test_run_tests_reads_the_last_marker_and_gives_none_without_a_usable_report(tmp_path):
    def run(runtime):
        return fc.run_tests(runtime, _spec("."), tmp_path, ["tests/test_a.py"], [])

    report = _junit(a="passed")
    printed = f"a test printed {fc._JUNIT_MARKER}\n{fc._JUNIT_MARKER}\n{report}"
    assert run(FakeRuntime([printed])) == {"tests.test_a::a": "passed"}
    assert run(FakeRuntime([report], returncode=97)) is None, "a patch didn't apply, even with a report"
    assert run(FakeRuntime(["<testsuites><testsuite>"])) is None, "not valid junit xml"


def test_split_diff_keeps_binary_files_and_reads_paths_literally(tmp_path):
    repo = tmp_path / "r"
    (repo / "src" / "[t]ests").mkdir(parents=True)
    (repo / "src" / "tests").mkdir()
    _git(tmp_path, "init", "-q", str(repo))
    for name, text in (("src/[t]ests/x.py", "1\n"), ("src/tests/x.py", "1\n")):
        (repo / name).write_text(text)
    (repo / "src" / "logo.png").write_bytes(b"\x89PNG\0\1")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "a")
    start = _git(repo, "rev-parse", "HEAD")
    for name in ("src/[t]ests/x.py", "src/tests/x.py"):
        (repo / name).write_text("2\n")
    (repo / "src" / "logo.png").write_bytes(b"\x89PNG\0\2")
    _git(repo, "commit", "-q", "-am", "b")

    source, tests, test_paths = fc.split_diff(repo, start, "HEAD", ".")

    assert test_paths == ["src/tests/x.py"]
    assert "b/src/[t]ests/x.py" in source and "b/src/tests/x.py" not in source, "a glob name matches only itself"
    assert "GIT binary patch" in source and "logo.png" not in tests


def test_build_fix_case_skips_when_the_merge_commit_misses_pr_files(pr_clone, tmp_path, monkeypatch):
    """After a rebase merge the merge commit is only the PR's last commit, so its diff misses earlier files."""
    monkeypatch.setattr(fc, "ensure_clone", lambda repo, clones: pr_clone)
    record = _record(merge_sha=_git(pr_clone, "rev-parse", "HEAD"))
    record.files = ["src/a.py", "tests/test_a.py", "src/b.py"]
    runtime = FakeRuntime([])

    assert fc.build_fix_case(record, tmp_path / "c", tmp_path / "w", runtime) is None
    assert runtime.built == []


def test_build_fix_case_says_when_the_source_change_is_outside_the_package(tmp_path, monkeypatch, caplog):
    repo = tmp_path / "clone"
    (repo / "strands-py" / "tests").mkdir(parents=True)
    (repo / "shared").mkdir()
    _git(tmp_path, "init", "-q", "-b", "main", str(repo))
    (repo / "strands-py" / "pyproject.toml").write_text("[project]\nname='x'\n")
    (repo / "strands-py" / "tests" / "test_m.py").write_text("old\n")
    (repo / "shared" / "model-info.json").write_text("{}\n")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "start")
    (repo / "strands-py" / "tests" / "test_m.py").write_text("new\n")
    (repo / "shared" / "model-info.json").write_text('{"m": 1}\n')
    _git(repo, "commit", "-q", "-am", "fix")
    monkeypatch.setattr(fc, "ensure_clone", lambda r, clones: repo)
    record = _record(repo="strands-agents/harness-sdk", merge_sha=_git(repo, "rev-parse", "HEAD"))
    record.files = ["shared/model-info.json", "strands-py/tests/test_m.py"]

    with caplog.at_level("INFO", logger=fc.__name__):
        assert fc.build_fix_case(record, tmp_path / "c", tmp_path / "w", FakeRuntime([])) is None

    assert "in strands-py/ (it also changes files outside it)" in caplog.text
