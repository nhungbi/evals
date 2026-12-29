"""Change2Task fallback tests.

Tests marked "Ported from Change2Task" restate tests from ``microsoft/RepoLaunch`` (branch
``change2task``, ``tests/test_change2task_workflow.py``, v0.3.0, MIT) against this module's API.
"""

import subprocess
from datetime import datetime, timezone
from pathlib import Path

import pytest

from strands_evals.experimental.pr_datasets import Author, LinkedIssue, PullRequestRecord
from strands_evals.experimental.pr_datasets import change2task as c2t
from strands_evals.experimental.pr_datasets import fix_cases as fc
from strands_evals.experimental.pr_datasets.quality import Interface, find_leftover_hints, leftover_terms

NOW = datetime(2026, 12, 1, tzinfo=timezone.utc)
GIT = ["git", "-c", "user.name=t", "-c", "user.email=t@t", "-c", "commit.gpgsign=false"]

# The released tests' fixture patch.
PATCH = """\
diff --git a/app.py b/app.py
index 1111111..2222222 100644
--- a/app.py
+++ b/app.py
@@ -1 +1 @@
-STATE = "bug"
+STATE = "fixed"
"""

START = 'def greet(name):\n    return "hi " + name\n'
MERGED = 'def greet(name, loud=False):\n    if loud:\n        return "HI " + name.upper()\n    return "hi " + name\n'
MODERN = (
    "class Greeter:\n    @staticmethod\n    def greet(name, loud=False):\n        if loud:\n"
    '            return "HI " + name.upper()\n        return "hi " + name\n'
)
TESTS = "def test_loud():\n    pass\n\n\ndef test_plain():\n    pass\n"


def _git(repo: Path, *args: str) -> str:
    return subprocess.run([*GIT, "-C", str(repo), *args], check=True, capture_output=True, text=True).stdout.strip()


def _junit(**outcomes: str) -> str:
    inner = {"failed": "<failure/>", "error": "<error/>"}
    cases = "".join(
        f'<testcase classname="tests.test_a" name="{n}">{inner.get(o, "")}</testcase>' for n, o in outcomes.items()
    )
    return f"<testsuites><testsuite>{cases}</testsuite></testsuites>"


def _record(merge_sha: str) -> PullRequestRecord:
    issue = LinkedIssue(repo="strands-agents/evals", number=1, title="Loud", body="Add loud", url="u", created_at=NOW)
    return PullRequestRecord(
        repo="strands-agents/evals",
        number=5,
        url="u",
        title="feat",
        body="",
        author=Author(login="a"),
        created_at=NOW,
        merged_at=NOW,
        base_ref="main",
        base_sha="b",
        head_sha="h",
        merge_commit_sha=merge_sha,
        linked_issues=[issue],
    )


class FakeRuntime:
    def __init__(self, reports):
        self.reports = list(reports)
        self.built = []
        self.runs = 0

    def build(self, context, tag):
        self.built.append(tag)

    def run(self, tag, command, mounts=None, timeout=None, user=None, **kwargs):
        if "uv pip freeze" in command:
            return subprocess.CompletedProcess([], 0, stdout="strands-agents==1.71.0\n-e file:///app\n", stderr="")
        self.runs += 1
        report = self.reports.pop(0)
        stdout = "" if report is None else f"log\n{fc._JUNIT_MARKER}\n{report}"
        return subprocess.CompletedProcess([], 1, stdout=stdout, stderr="")

    def image_id(self, tag):
        return f"sha256:{len(tag)}"


# --- Ported from Change2Task -----------------------------------------------------------------


def test_fidelity_uses_paper_weights_and_forward_restoration():
    """Ported from Change2Task."""
    report = c2t.compare_profiles(c2t.patch_profile(PATCH, 1, 2), c2t.patch_profile(PATCH, 1, 2))
    assert report.weighted_score == pytest.approx(1.0)
    assert report.passed
    assert c2t.FIDELITY_WEIGHTS == {
        "files": 0.18,
        "hunks": 0.20,
        "changed_lines": 0.28,
        "symbols": 0.10,
        "target_checks": 0.12,
        "regression_checks": 0.12,
    }


def test_fidelity_gate_uses_directional_scope_ratios():
    """Ported from Change2Task."""
    source = c2t.ChangeProfile(files=1, hunks=1, changed_lines=10, symbols=1, target_checks=1, regression_checks=4)
    expanded_but_allowed = source.model_copy(update={"files": 3, "changed_lines": 24})
    allowed = c2t.compare_profiles(source, expanded_but_allowed)
    assert allowed.components["changed_lines"] < 0.5
    assert allowed.directional_ratios["changed_lines"] == 2.4
    assert allowed.passed

    overexpanded = c2t.compare_profiles(source, expanded_but_allowed.model_copy(update={"changed_lines": 26}))
    assert not overexpanded.passed
    assert "line_scale_above_2.50" in overexpanded.failure_tags


def test_scope_is_source_only():
    """Ported from Change2Task (the construction half of test_scope_contracts_are_family_specific)."""
    assert c2t.forbidden_paths(["app.py"], ["app.py"]) == []
    assert c2t.forbidden_paths(["tests/test_app.py"], ["**"]) == ["tests/test_app.py"]


def test_scope_preserves_dot_prefixes_and_rejects_non_local_paths():
    """Ported from Change2Task."""
    for path in [".github/workflows/job.yml", "./.git/config", "../app.py", "/app.py"]:
        assert c2t.forbidden_paths([path], ["**"]), path
    assert c2t.forbidden_paths(["./src/.config.py"], ["**"]) == []


def test_mapping_only_selects_local_regular_files(tmp_path):
    """Ported from Change2Task."""
    root = tmp_path / "checkout"
    root.mkdir()
    outside = tmp_path / "outside.py"
    outside.write_text("x = 1\n")
    (root / "linked.py").symlink_to(outside)
    for path in ["../outside.py", str(outside), "linked.py"]:
        assert c2t.resolve_path(root, path) is None
    moved = root / "src/lib"
    moved.mkdir(parents=True)
    (moved / "linked.py").symlink_to(outside)
    assert c2t.resolve_path(root, "lib/linked.py") is None
    (moved / "[id].py").touch()
    assert c2t.resolve_path(root.resolve(), "lib/[id].py") == (moved / "[id].py").resolve()


def test_challenge_requires_every_target_check_to_fail():
    """Ported from Change2Task: a test that still passes on the task state is not a target check."""
    healthy = [{"t::behavior": "passed", "t::still_passing": "passed"}] * 4
    challenge = [{"t::behavior": "failed", "t::still_passing": "passed"}] * 2
    assert c2t.lifecycle_checks(challenge, healthy) == (["t::behavior"], ["t::still_passing"])
    assert c2t.lifecycle_checks([{"t::still_passing": "passed"}] * 2, healthy[:1])[0] == []


def test_untracked_source_files_are_included_in_candidate_diff(tmp_path):
    """Ported from Change2Task: new files, including under .github, appear in the candidate's diff."""
    tree = tmp_path / "tree"
    tree.mkdir()
    (tree / "existing.py").write_text("VALUE = 1\n")

    def make(repo: Path) -> None:
        (repo / "new_module.py").write_text("VALUE = 2\n")
        (repo / ".github").mkdir()
        (repo / ".github" / "测试.yml").touch()

    candidate = c2t._make_candidate(tree, "agent-reconstruction", make)
    assert not isinstance(candidate, str)
    assert "new_module.py" in candidate.changed_files
    assert any(p.startswith(".github/") for p in candidate.changed_files)
    assert "new file mode" in candidate.task_patch and "deleted file mode" in candidate.restore_patch
    assert c2t.forbidden_paths(candidate.changed_files, ["**"]) == [".github/测试.yml"]


# --- Behaviour checked against the released code on its public task pairs ----------------------


def test_l2_groups_follow_the_released_rules():
    hunk = "diff --git a/a.py b/a.py\n--- a/a.py\n+++ b/a.py\n@@ -1,3 +1,3 @@ def f():\n"
    groups, error = c2t.eligible_groups(hunk + " ctx\n-old\n+new\n ctx\n")
    assert error == "" and groups == [c2t.EditGroup("a.py", "new\n", "old\n", "def f():")]
    assert c2t.eligible_groups(hunk + " ctx\n+added\n ctx\n")[1] == "pure additions/deletions are outside Level 2"
    assert c2t.eligible_groups(hunk + "-import os\n+import sys\n ctx\n")[1].startswith("import-only")
    added_file = "diff --git a/b.py b/b.py\nnew file mode 100644\n--- /dev/null\n+++ b/b.py\n@@ -0,0 +1 @@\n+x\n"
    assert c2t.eligible_groups(added_file)[1].startswith("pure file additions")
    test_file = "diff --git a/tests/test_a.py b/tests/test_a.py\n--- a/tests/test_a.py\n+++ b/tests/test_a.py\n"
    assert c2t.eligible_groups(test_file + "@@ -1 +1 @@\n-a\n+b\n") == ([], "")


def test_replace_unique_exact_then_indentation_normalized():
    before, after = "def f(x=1):\n    pass\n", "def f():\n"
    assert c2t.replace_unique("head\n" + before + "tail\n", before, after) == "head\ndef f():\ntail\n"
    moved = "class A:\n    def f(x=1):\n        pass\n"
    assert c2t.replace_unique(moved, before, after) == "class A:\n    def f():\n"
    assert c2t.replace_unique(moved + moved, before, after) is None
    assert c2t.replace_unique("nothing\n", before, after) is None


def test_patch_profile_counts_names_from_headers_and_changed_lines():
    patch = (
        "diff --git a/a.py b/a.py\n--- a/a.py\n+++ b/a.py\n@@ -1,2 +1,3 @@ class A:\n-    x = 1\n+    x = 2\n"
        "+    def run(self):\n"
    )
    profile = c2t.patch_profile(patch, target_checks=2)
    assert (profile.files, profile.hunks, profile.changed_lines, profile.symbol_names) == (1, 1, 3, ["A", "run"])


# --- Kiro's additions -----------------------------------------------------------------------


def test_lifecycle_does_not_count_errors_as_failures():
    healthy = [{"t::a": "passed", "t::b": "passed"}] * 2
    challenge = [{"t::a": "error", "t::b": "failed"}, {"t::a": "error", "t::b": "failed"}]
    assert c2t.lifecycle_checks(challenge, healthy) == (["t::b"], [])


def test_leftover_hints_find_added_names_and_pr_references(tmp_path):
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "guide.md").write_text("Use make_loud() for shouting.\n")
    (tmp_path / "CHANGELOG.md").write_text("- Loud mode (#5)\n- Other (#50)\n")
    (tmp_path / "image.png").write_bytes(b"make_loud")
    added = [Interface(kind="Function", qualname="make_loud", path="src/a.py", signature="make_loud()")]
    hints = find_leftover_hints(tmp_path, leftover_terms(added, 5))
    assert [(h.path, h.line, h.term) for h in hints] == [("CHANGELOG.md", 1, "#5"), ("docs/guide.md", 1, "make_loud")]


@pytest.fixture
def moved_clone(tmp_path):
    """A PR adds ``loud`` to greet(); later, main moves greet() into a class, so L1 can't apply."""
    repo = tmp_path / "clone"
    (repo / "src").mkdir(parents=True)
    (repo / "tests").mkdir()
    _git(tmp_path, "init", "-q", "-b", "main", str(repo))
    (repo / "pyproject.toml").write_text("[project]\nname='x'\n")
    (repo / "src" / "a.py").write_text(START)
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "start")
    _git(repo, "checkout", "-q", "-b", "pr")
    (repo / "src" / "a.py").write_text(MERGED)
    (repo / "tests" / "test_a.py").write_text(TESTS)
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "feat")
    _git(repo, "checkout", "-q", "main")
    _git(repo, "merge", "-q", "--no-ff", "-m", "merge", "pr")
    merge = _git(repo, "rev-parse", "HEAD")
    (repo / "src" / "a.py").write_text(MODERN)
    (repo / "CHANGELOG.md").write_text("- Add loud greetings (#5)\n")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "move into a class")
    return repo, merge


def test_build_change2task_case_falls_back_to_code_mapping(moved_clone, tmp_path, monkeypatch):
    clone, merge = moved_clone
    monkeypatch.setattr(c2t, "ensure_clone", lambda repo, clones: clone)
    task, healthy = _junit(test_loud="failed", test_plain="passed"), _junit(test_loud="passed", test_plain="passed")
    runtime = FakeRuntime([task, task, healthy, healthy, healthy, healthy])
    modern = _git(clone, "rev-parse", "HEAD")

    case = c2t.build_change2task_case(
        _record(merge), "Loud\n\nAdd loud", "issue", tmp_path / "c", tmp_path / "w", runtime, modern_sha=modern
    )

    assert case is not None
    assert case.construction == "code-mapping" and case.start_sha == modern
    assert runtime.runs == 6, "two runs on the task state, two each for healthy and restored"
    assert (case.fail_to_pass, case.pass_to_pass) == (["tests.test_a::test_loud"], ["tests.test_a::test_plain"])
    assert case.fidelity is not None and case.fidelity >= c2t.MIN_FIDELITY
    tree = tmp_path / "w" / "strands-agents__evals" / "pr-5-c2t" / "code-mapping" / "base" / "repo"
    assert (tree / "src" / "a.py").read_text() == (
        'class Greeter:\n    @staticmethod\n    def greet(name):\n        return "hi " + name\n'
    )
    assert not (tree / "tests" / "test_a.py").exists() and case.hidden_paths == []
    assert "+def test_loud" in case.test_patch and "loud=False" in case.source_patch
    assert "leftover-hint" in case.tags and case.leftover_hints[0].path == "CHANGELOG.md"
    assert not case.test_set_eligible
    assert case.environment.installed["strands-agents"] == "1.71.0"
    assert set(case.environment.image_ids) == {case.environment.base_tag, case.environment.agent_tag}
    assert "pr5-code-mapping" in case.environment.base_tag

    # The reference fix restores the modern base exactly.
    _git(tree, "init", "-q")
    subprocess.run(["git", "-C", str(tree), "apply"], input=case.source_patch, text=True, check=True)
    assert (tree / "src" / "a.py").read_text() == MODERN


def test_build_change2task_case_rejects_an_import_error_as_the_only_failure(moved_clone, tmp_path, monkeypatch):
    clone, merge = moved_clone
    monkeypatch.setattr(c2t, "ensure_clone", lambda repo, clones: clone)
    task, healthy = _junit(test_loud="error", test_plain="passed"), _junit(test_loud="passed", test_plain="passed")
    runtime = FakeRuntime([task, task, healthy, healthy, healthy, healthy])

    case = c2t.build_change2task_case(
        _record(merge),
        "s",
        "issue",
        tmp_path / "c",
        tmp_path / "w",
        runtime,
        modern_sha=_git(clone, "rev-parse", "HEAD"),
    )

    assert case is None


def test_build_change2task_case_l1_then_identical_l2_is_judged_once(moved_clone, tmp_path, monkeypatch):
    clone, merge = moved_clone
    monkeypatch.setattr(c2t, "ensure_clone", lambda repo, clones: clone)
    same = _junit(test_loud="passed", test_plain="passed")
    runtime = FakeRuntime([same] * 6)

    case = c2t.build_change2task_case(
        _record(merge), "s", "issue", tmp_path / "c", tmp_path / "w", runtime, modern_sha=merge
    )

    assert case is None and runtime.runs == 6


def test_build_change2task_case_gives_l3_all_earlier_feedback(moved_clone, tmp_path, monkeypatch):
    clone, merge = moved_clone
    monkeypatch.setattr(c2t, "ensure_clone", lambda repo, clones: clone)
    monkeypatch.setattr(c2t, "code_mapping", lambda repo, patch: "no unique match")
    requests = []

    def reconstruct(request):
        requests.append(request)
        (request.worktree / "src" / "a.py").write_text("class Greeter:\n" + "    x = 1\n" * 20)

    runtime = FakeRuntime([])
    case = c2t.build_change2task_case(
        _record(merge),
        "s",
        "issue",
        tmp_path / "c",
        tmp_path / "w",
        runtime,
        modern_sha=_git(clone, "rev-parse", "HEAD"),
        reconstruct=reconstruct,
        max_l3_attempts=2,
    )

    # The edit is too large next to the PR's 4 changed lines, so no image is built.
    assert case is None and [r.attempt for r in requests] == [1, 2] and runtime.built == []
    assert requests[0].feedback[0].startswith("L1: ") and requests[0].feedback[1].startswith("L2: ")
    assert requests[1].feedback[-1].startswith("L3 attempt 1: ") and "line_scale_above_2.50" in requests[1].feedback[-1]
    assert requests[0].target_test_files == ["tests/test_a.py"] and requests[0].max_attempts == 2


def test_build_fix_case_uses_the_fallback_when_tests_do_not_run(moved_clone, tmp_path, monkeypatch):
    clone, merge = moved_clone
    monkeypatch.setattr(fc, "ensure_clone", lambda repo, clones: clone)
    calls = []

    def fallback(record, statement, source):
        calls.append((record.number, statement, source))
        return None

    runtime = FakeRuntime([None] * 4)
    assert fc.build_fix_case(_record(merge), tmp_path / "c", tmp_path / "w", runtime, fallback=fallback) is None
    assert calls == [(5, "Loud\n\nAdd loud", "issue")]


def test_new_or_deleted_files_without_hunks_put_a_pr_outside_l2():
    edit = "diff --git a/a.py b/a.py\n--- a/a.py\n+++ b/a.py\n@@ -1 +1 @@\n-x\n+y\n"
    new_empty = "diff --git a/pkg/__init__.py b/pkg/__init__.py\nnew file mode 100644\nindex 0000000..e69de29\n"
    deleted_empty = "diff --git a/old.py b/old.py\ndeleted file mode 100644\nindex e69de29..0000000\n"
    new_binary = (
        "diff --git a/i.png b/i.png\nnew file mode 100644\nindex 0000000..1\n"
        "Binary files /dev/null and b/i.png differ\n"
    )
    for extra in (new_empty, deleted_empty, new_binary):
        assert c2t.eligible_groups(edit + extra)[1] == "pure file additions/deletions are outside Level 2"


def test_package_dir_at(moved_clone):
    clone, merge = moved_clone
    assert c2t.package_dir_at(clone, merge) == "."


def test_a_pre_move_pr_maps_only_the_moved_paths_with_git_written_headers(tmp_path, monkeypatch):
    """Quoted (non-ASCII) paths, a removed line that looks like a header, a deleted file, and a root file
    the move left in place."""
    clone, merge = _pr_clone(
        tmp_path,
        {
            "src/a.py": MERGED,
            "src/é.sql": "x = 2\n",
            "tests/test_a.py": TESTS,
            "Makefile": "loud:\n\ttrue\n",
        },
        start={"src/é.sql": "-- a/b note\nx = 1\n", "src/old.py": "OLD = 1\n", "Makefile": "all:\n\ttrue\n"},
        delete=["src/old.py"],
    )
    (clone / "strands-py").mkdir()
    for name in ("src", "tests", "pyproject.toml"):
        _git(clone, "mv", name, f"strands-py/{name}")
    _git(clone, "commit", "-q", "-m", "monorepo")
    monkeypatch.setattr(c2t, "ensure_clone", lambda repo, clones: clone)
    seen = []
    monkeypatch.setattr(c2t, "_check", lambda inputs, candidate, repeats: seen.append(candidate) or "rejected")

    c2t.build_change2task_case(
        _record(merge), "s", "issue", tmp_path / "c", tmp_path / "w", None, modern_sha=_git(clone, "rev-parse", "HEAD")
    )

    assert seen and seen[0].level == "patch-reversal", "L1 reverse-applies every mapped file"
    assert sorted(seen[0].changed_files) == ["strands-py/src/a.py", "strands-py/src/old.py", "strands-py/src/é.sql"]
    assert "+-- a/b note" in seen[0].task_patch, "the hunk line is content, not a header"


def test_rename_detection_does_not_hide_a_deleted_protected_file(tmp_path):
    tree = tmp_path / "tree"
    tree.mkdir()
    (tree / "app.py").write_text("VALUE = 1\n")
    (tree / "uv.lock").write_text("".join(f"package-{i} = 1\n" for i in range(20)))

    def make(repo: Path) -> None:
        (repo / "uv.lock").rename(repo / "notes.txt")
        (repo / "app.py").write_text("VALUE = 2\n")

    candidate = c2t._make_candidate(tree, "agent-reconstruction", make)
    assert not isinstance(candidate, str)
    assert c2t.forbidden_paths(candidate.changed_files, ["**"]) == ["uv.lock"]
    assert "rename from" not in candidate.task_patch


def test_a_modern_base_without_the_pr_is_skipped(tmp_path, monkeypatch):
    clone, merge = _pr_clone(tmp_path, {"src/a.py": MERGED, "tests/test_a.py": TESTS})
    monkeypatch.setattr(c2t, "ensure_clone", lambda repo, clones: clone)
    monkeypatch.setattr(c2t, "_check", lambda inputs, candidate, repeats: pytest.fail("no level should run"))
    # A side branch with the same code but not the PR's commits, so L1 alone would still reverse-apply.
    _git(clone, "checkout", "-q", "-b", "side", f"{merge}^1")
    (clone / "src" / "a.py").write_text(MERGED)
    (clone / "tests" / "test_a.py").write_text(TESTS)
    _git(clone, "commit", "-q", "-am", "same change, other history")
    side = _git(clone, "rev-parse", "HEAD")

    assert (
        c2t.build_change2task_case(_record(merge), "s", "issue", tmp_path / "c", tmp_path / "w", None, modern_sha=side)
        is None
    )


def test_a_pr_whose_test_change_adds_no_test_function_is_skipped(tmp_path, monkeypatch):
    helper_only = "def test_plain():\n    pass\n\n\ndef helper():\n    pass\n"
    clone, merge = _pr_clone(tmp_path, {"src/a.py": MERGED, "tests/test_a.py": helper_only})
    monkeypatch.setattr(c2t, "ensure_clone", lambda repo, clones: clone)
    monkeypatch.setattr(c2t, "_check", lambda inputs, candidate, repeats: pytest.fail("no level should run"))

    assert (
        c2t.build_change2task_case(_record(merge), "s", "issue", tmp_path / "c", tmp_path / "w", None, modern_sha=merge)
        is None
    )


def test_a_source_path_that_looks_like_a_test_is_skipped_up_front(tmp_path, monkeypatch):
    changes = {"src/a.py": MERGED, "src/stores/test_store/store.py": "X = 1\n", "tests/test_a.py": TESTS}
    clone, merge = _pr_clone(tmp_path, changes)
    monkeypatch.setattr(c2t, "ensure_clone", lambda repo, clones: clone)
    monkeypatch.setattr(c2t, "_check", lambda inputs, candidate, repeats: pytest.fail("no level should run"))

    assert (
        c2t.build_change2task_case(_record(merge), "s", "issue", tmp_path / "c", tmp_path / "w", None, modern_sha=merge)
        is None
    )


def test_a_pr_from_before_the_package_moved_maps_into_the_package(moved_clone, tmp_path, monkeypatch):
    """After the PR, main moves the whole package into strands-py/, as harness-sdk did."""
    clone, merge = moved_clone
    (clone / "strands-py").mkdir()
    for name in ("src", "tests", "pyproject.toml"):
        _git(clone, "mv", name, f"strands-py/{name}")
    _git(clone, "commit", "-q", "-m", "monorepo")
    monkeypatch.setattr(c2t, "ensure_clone", lambda repo, clones: clone)
    task, healthy = _junit(test_loud="failed", test_plain="passed"), _junit(test_loud="passed", test_plain="passed")
    runtime = FakeRuntime([task, task, healthy, healthy, healthy, healthy])

    case = c2t.build_change2task_case(
        _record(merge),
        "Loud",
        "issue",
        tmp_path / "c",
        tmp_path / "w",
        runtime,
        modern_sha=_git(clone, "rev-parse", "HEAD"),
    )

    assert case is not None and case.construction == "code-mapping"
    assert case.test_files == ["strands-py/tests/test_a.py"] and "strands-py/src/a.py" in case.source_patch


def test_hints_come_from_the_modern_tree(tmp_path):
    before, after = tmp_path / "c", tmp_path / "h"
    for tree, sig in ((before, "name"), (after, "name, loud=False")):
        (tree / "src").mkdir(parents=True)
        (tree / "src" / "a.py").write_text(f"class Greeter:\n    def greet({sig}):\n        pass\n")
    (found,) = c2t.tree_interfaces(before, after, ["src/a.py"])
    assert (found.qualname, found.signature) == ("Greeter.greet", "greet(name, loud)"), "names only, no default"


def test_leftover_terms_skip_names_the_repo_had_before_the_pr(moved_clone):
    clone, merge = moved_clone
    pre = _git(clone, "rev-parse", f"{merge}^1")
    assert c2t._defined_at(clone, pre, "greet") and not c2t._defined_at(clone, pre, "loud")


def test_build_fix_case_uses_the_fallback_when_no_test_passes_with_the_fix(moved_clone, tmp_path, monkeypatch):
    clone, merge = moved_clone
    monkeypatch.setattr(fc, "ensure_clone", lambda repo, clones: clone)
    calls = []
    broken = _junit(test_loud="error", test_plain="error")
    runtime = FakeRuntime([broken] * 4)

    fc.build_fix_case(_record(merge), tmp_path / "c", tmp_path / "w", runtime, fallback=lambda *a: calls.append(a))

    assert len(calls) == 1


def test_the_prs_other_test_files_are_hidden_and_restored(tmp_path, monkeypatch):
    repo = tmp_path / "clone"
    (repo / "src").mkdir(parents=True)
    (repo / "tests").mkdir()
    _git(tmp_path, "init", "-q", "-b", "main", str(repo))
    (repo / "pyproject.toml").write_text("[project]\nname='x'\n")
    (repo / "src" / "a.py").write_text(START)
    (repo / "tests" / "conftest.py").write_text("LOUD = False\n")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "start")
    _git(repo, "checkout", "-q", "-b", "pr")
    (repo / "src" / "a.py").write_text(MERGED)
    (repo / "tests" / "test_a.py").write_text(TESTS)
    (repo / "tests" / "conftest.py").write_text("LOUD = True\n")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "feat")
    _git(repo, "checkout", "-q", "main")
    _git(repo, "merge", "-q", "--no-ff", "-m", "merge", "pr")
    merge = _git(repo, "rev-parse", "HEAD")
    monkeypatch.setattr(c2t, "ensure_clone", lambda name, clones: repo)
    task, healthy = _junit(test_loud="failed", test_plain="passed"), _junit(test_loud="passed", test_plain="passed")
    runtime = FakeRuntime([task, task, healthy, healthy, healthy, healthy])

    case = c2t.build_change2task_case(
        _record(merge), "Loud", "issue", tmp_path / "c", tmp_path / "w", runtime, modern_sha=merge
    )

    assert case is not None
    tree = tmp_path / "w" / "strands-agents__evals" / "pr-5-c2t" / case.construction / "base" / "repo"
    assert not (tree / "tests" / "conftest.py").exists() and "+LOUD = True" in case.test_patch


def test_an_l3_failure_reason_becomes_the_next_attempts_feedback(moved_clone, tmp_path, monkeypatch):
    clone, merge = moved_clone
    monkeypatch.setattr(c2t, "ensure_clone", lambda repo, clones: clone)
    monkeypatch.setattr(c2t, "code_mapping", lambda repo, patch: "no unique match")
    requests = []

    def reconstruct(request):
        requests.append(request)
        return "agent timed out"

    c2t.build_change2task_case(
        _record(merge),
        "s",
        "issue",
        tmp_path / "c",
        tmp_path / "w",
        FakeRuntime([]),
        modern_sha=_git(clone, "rev-parse", "HEAD"),
        reconstruct=reconstruct,
        max_l3_attempts=2,
    )

    assert requests[1].feedback[-1] == "L3 attempt 1: agent timed out"


def test_grading_runs_a_frozen_image_by_its_id():
    spec = fc.EnvironmentSpec(repo="o/r", start_sha="abc", start_date=datetime(2026, 1, 1, tzinfo=timezone.utc))
    spec.image_ids = {spec.base_tag: "sha256:frozen"}
    runtime = FakeRuntime([_junit(t="passed")])
    tags = []
    runtime.run = lambda tag, command, **kw: (tags.append(tag), subprocess.CompletedProcess([], 0, "", ""))[1]
    fc.run_tests(runtime, spec, Path("/tmp"), ["tests/test_a.py"], [])
    assert tags == ["sha256:frozen"]


def test_a_newer_modern_base_gets_its_own_tree(moved_clone, tmp_path, monkeypatch):
    clone, merge = moved_clone
    monkeypatch.setattr(c2t, "ensure_clone", lambda repo, clones: clone)
    monkeypatch.setattr(c2t, "_check", lambda inputs, candidate, repeats: "rejected")
    head = _git(clone, "rev-parse", "HEAD")

    for modern in (merge, head):
        c2t.build_change2task_case(
            _record(merge), "s", "issue", tmp_path / "c", tmp_path / "w", None, modern_sha=modern
        )

    out = tmp_path / "w" / "strands-agents__evals" / "pr-5-c2t"
    assert (out / f"modern-{merge[:12]}" / "src" / "a.py").read_text() == MERGED
    assert (out / f"modern-{head[:12]}" / "src" / "a.py").read_text() == MODERN, "not the first run's tree"


def _pr_clone(tmp_path, files_at_pr, start=None, delete=()):
    repo = tmp_path / "clone"
    repo.mkdir(parents=True)
    _git(tmp_path, "init", "-q", "-b", "main", str(repo))
    base = {
        "pyproject.toml": "[project]\nname='x'\n",
        "src/a.py": START,
        "tests/test_a.py": "def test_plain():\n    pass\n",
    }
    for path, text in {**base, **(start or {})}.items():
        (repo / path).parent.mkdir(parents=True, exist_ok=True)
        (repo / path).write_text(text)
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "start")
    _git(repo, "checkout", "-q", "-b", "pr")
    for path, text in files_at_pr.items():
        (repo / path).parent.mkdir(parents=True, exist_ok=True)
        (repo / path).write_text(text)
    for path in delete:
        (repo / path).unlink()
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "feat")
    _git(repo, "checkout", "-q", "main")
    _git(repo, "merge", "-q", "--no-ff", "-m", "merge", "pr")
    return repo, _git(repo, "rev-parse", "HEAD")


def test_docs_are_left_out_of_the_change_to_undo_and_a_manifest_change_is_skipped(tmp_path, monkeypatch):
    changes = {"src/a.py": MERGED, "docs/guide.md": "loud\n", "tests/test_a.py": TESTS}
    clone, merge = _pr_clone(tmp_path / "one", changes)
    monkeypatch.setattr(c2t, "ensure_clone", lambda repo, clones: clone)
    seen = []
    monkeypatch.setattr(c2t, "_check", lambda inputs, candidate, repeats: seen.append(candidate) or "rejected")

    c2t.build_change2task_case(_record(merge), "s", "issue", tmp_path / "c", tmp_path / "w", None, modern_sha=merge)

    assert seen and all(candidate.changed_files == ["src/a.py"] for candidate in seen), "the .md change isn't undone"

    clone, merge = _pr_clone(tmp_path / "two", {**changes, "pyproject.toml": "[project]\nname='x'\nversion='2'\n"})
    seen.clear()
    assert (
        c2t.build_change2task_case(
            _record(merge), "s", "issue", tmp_path / "c", tmp_path / "w2", None, modern_sha=merge
        )
        is None
    )
    assert seen == [], "a source change that touches pyproject.toml is skipped before any level runs"


def test_target_count_compares_test_functions_with_ast(tmp_path):
    before = (
        "def test_a():\n    assert 1\n\n\ndef test_b():\n    assert 2\n\n\n"
        "class TestX:\n    def test_m(self):\n        pass\n\n\nclass TestY:\n    def test_m(self):\n        pass\n"
    )
    after = (
        "def test_a():\n    assert 1\n\n\ndef test_b():\n    assert 3\n\n\ndef helper():\n    pass\n\n\n"
        "def test_new():\n    pass\n\n\n"
        "class TestX:\n    def test_m(self):\n        pass  # same body\n\n\nclass TestY:\n    def test_m(self):\n"
        "        assert False\n"
    )
    clone, merge = _pr_clone(tmp_path, {"tests/test_a.py": before})
    _git(clone, "checkout", "-q", "pr")
    (clone / "tests" / "test_a.py").write_text(after)
    _git(clone, "commit", "-q", "-am", "change tests")
    changed = _git(clone, "rev-parse", "HEAD")

    count = c2t._tests_touched(clone, merge, changed, ["tests/test_a.py"])

    assert count == 3, "test_b changed, test_new is new, TestY.test_m changed; a helper and a comment don't count"


def test_a_rebase_merged_pr_is_skipped(moved_clone, tmp_path, monkeypatch):
    clone, merge = moved_clone
    monkeypatch.setattr(c2t, "ensure_clone", lambda repo, clones: clone)
    record = _record(merge)
    record.files = [*record.files, "src/elsewhere.py"]  # the merge's first-parent diff misses a file the PR changed

    assert (
        c2t.build_change2task_case(record, "s", "issue", tmp_path / "c", tmp_path / "w", None, modern_sha=merge) is None
    )


def test_tags_also_read_the_graded_modern_test_modules(moved_clone, tmp_path, monkeypatch):
    clone, merge = moved_clone
    monkeypatch.setattr(c2t, "ensure_clone", lambda repo, clones: clone)
    task, healthy = _junit(test_loud="failed", test_plain="passed"), _junit(test_loud="passed", test_plain="passed")
    seen = []
    real = c2t.tag_case
    monkeypatch.setattr(
        c2t, "tag_case", lambda statement, tests, interfaces: seen.append(tests) or real(statement, tests, interfaces)
    )

    case = c2t.build_change2task_case(
        _record(merge), "Loud", "issue", tmp_path / "c", tmp_path / "w",
        FakeRuntime([task, task, healthy, healthy, healthy, healthy]), modern_sha=_git(clone, "rev-parse", "HEAD"),
    )  # fmt: skip

    assert case is not None and case.test_patch in seen[0], "today's names are matched against today's tests too"
