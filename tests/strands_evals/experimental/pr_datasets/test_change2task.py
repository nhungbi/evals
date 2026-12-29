"""Change2Task fallback tests."""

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


# --- Fidelity ---------------------------------------------------------------------------------


def _profile(files=4, hunks=6, lines=20, symbols=2, targets=2, regressions=8):
    return c2t.ChangeProfile(
        files=files,
        hunks=hunks,
        changed_lines=lines,
        symbols=symbols,
        target_checks=targets,
        regression_checks=regressions,
    )


def test_fidelity_weights_put_76_percent_on_the_implementation():
    weights = c2t.FIDELITY_WEIGHTS
    assert sum(weights.values()) == pytest.approx(1.0)
    assert sum(weights[k] for k in ("files", "hunks", "changed_lines", "symbols")) == pytest.approx(0.76)
    assert weights["target_checks"] == weights["regression_checks"] == pytest.approx(0.12)


def test_fidelity_worked_example():
    """Hunks 4 against 6, lines 30 against 20, symbols 1 against 2; the rest equal."""
    report = c2t.compare_profiles(_profile(), _profile(hunks=4, lines=30, symbols=1))
    assert report.components == pytest.approx(
        {"files": 1.0, "hunks": 2 / 3, "changed_lines": 2 / 3, "symbols": 0.5, "target_checks": 1.0,
         "regression_checks": 1.0}
    )  # fmt: skip
    expected = 0.18 * 1 + 0.20 * (2 / 3) + 0.28 * (2 / 3) + 0.10 * 0.5 + 0.12 * 1 + 0.12 * 1
    assert report.weighted_score == pytest.approx(expected) and expected == pytest.approx(0.79)
    assert report.directional_ratios["hunks"] == pytest.approx(2 / 3)
    assert report.directional_ratios["changed_lines"] == 1.5
    assert report.passed


def test_fidelity_scores_one_when_both_counts_are_zero_and_skips_gates_on_a_zero_source():
    report = c2t.compare_profiles(_profile(symbols=0, targets=0), _profile(symbols=0, targets=3))
    assert report.components["symbols"] == 1.0 and report.components["target_checks"] == 0.0
    assert report.directional_ratios["symbols"] is None and report.directional_ratios["target_checks"] is None


@pytest.mark.parametrize(
    "restoration, tag",
    [
        (_profile(files=2, hunks=3, lines=10, symbols=1, targets=1), "fidelity_below_0.65"),
        (_profile(files=1), "file_scope_below_0.50"),
        (_profile(hunks=2), "hunk_scope_below_0.50"),
        (_profile(lines=9), "line_scope_below_0.50"),
        (_profile(lines=51), "line_scale_above_2.50"),
        (_profile(regressions=1), "regression_ratio_below_0.25"),
    ],
)
def test_each_fidelity_gate(restoration, tag):
    report = c2t.compare_profiles(_profile(), restoration)
    assert tag in report.failure_tags and not report.passed


def test_fidelity_gates_hold_at_their_bounds():
    """Half the files, hunks and lines, a quarter of the regressions and 2.5 times the lines all pass the gates."""
    for restoration in (_profile(files=2, hunks=3, lines=10), _profile(lines=50), _profile(regressions=2)):
        tags = c2t.compare_profiles(_profile(), restoration).failure_tags
        assert not [t for t in tags if not t.startswith("fidelity")], restoration


def test_a_close_match_in_one_dimension_does_not_hide_a_large_gap_in_another():
    """Lines grow 2.6 times while everything else matches, so the score passes but the line gate doesn't."""
    report = c2t.compare_profiles(_profile(lines=10), _profile(lines=26))
    assert report.weighted_score >= c2t.MIN_FIDELITY and report.failure_tags == ["line_scale_above_2.50"]


def test_size_problems_leave_out_fidelity_and_regressions():
    restoration = _profile(lines=60, symbols=0, targets=0, regressions=0)
    assert c2t.size_problems(_profile(), restoration) == ["line_scale_above_2.50"]


def test_patch_profile_counts_and_finds_symbols_across_languages():
    patch = (
        "diff --git a/svc/run.py b/svc/run.py\n--- a/svc/run.py\n+++ b/svc/run.py\n"
        "@@ -10,3 +10,4 @@ class Runner:\n     ctx\n-    limit = 3\n+    limit = 5\n"
        "+    async def stop(self):\n     ctx\n"
        "@@ -40 +41 @@ def helper():\n-    return 1\n+    return 2\n"
        "diff --git a/web/a.ts b/web/a.ts\n--- a/web/a.ts\n+++ b/web/a.ts\n"
        "@@ -1 +1 @@\n-export function oldName(x: number) {\n+export default function newName(x: number) {\n"
        "diff --git a/srv/s.go b/srv/s.go\n--- a/srv/s.go\n+++ b/srv/s.go\n"
        "@@ -5 +5,2 @@ type Server struct {\n-\tport int\n+\tport int\n+func (s *Server) Close() error {\n"
        "diff --git a/core/lib.rs b/core/lib.rs\n--- a/core/lib.rs\n+++ b/core/lib.rs\n"
        "@@ -1 +1 @@\n-pub(crate) fn parse() {}\n+impl<T> Parser<T> {}\n"
        "diff --git a/App.java b/App.java\n--- a/App.java\n+++ b/App.java\n"
        "@@ -3 +3 @@ public class App {\n-    public static void main(String[] args) {\n+    private int count;\n"
        "diff --git a/logo.png b/logo.png\nnew file mode 100644\nBinary files /dev/null and b/logo.png differ\n"
    )
    profile = c2t.patch_profile(patch, target_checks=1, regression_checks=6)
    assert (profile.files, profile.hunks, profile.changed_lines) == (6, 6, 14)
    assert profile.symbol_names == [
        "App", "Close", "Parser", "Runner", "Server", "helper", "main", "newName", "oldName", "parse", "stop"
    ]  # fmt: skip
    assert profile.symbols == 11 and (profile.target_checks, profile.regression_checks) == (1, 6)


def test_patch_profile_does_not_read_prose_or_calls_as_definitions():
    patch = (
        "diff --git a/a.py b/a.py\n--- a/a.py\n+++ b/a.py\n@@ -1,2 +1,2 @@\n"
        "-    Build the class name from the type of x.\n-    return type(x)\n"
        "+    function_name = implement_it()\n+    # def not_this()\n"
    )
    assert c2t.patch_profile(patch).symbol_names == []


# --- Scope ------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "path",
    [
        "tests/test_app.py",
        "pkg/test/helpers.py",
        "src/stores/test_store/store.py",
        "app/tests_integ/run.py",
        "web/__tests__/a.js",
        "spec/models/user_spec.rb",
        "src/foo_test.go",
        "src/foo_test.py",
        "web/src/button.test.tsx",
        "web/src/api.spec.js",
        "src/main/java/AppTest.java",
        "src/main/java/TestApp.java",
        "conftest.py",
        "test_root.py",
    ],
)
def test_change2task_test_files(path):
    assert c2t.is_change2task_test_file(path)


@pytest.mark.parametrize(
    "path", ["", "src/app.py", "src/latest.py", "src/attest/check.py", "src/contest.py", "docs/testing.md", "Test.java"]
)
def test_change2task_non_test_files(path):
    assert not c2t.is_change2task_test_file(path)


@pytest.mark.parametrize(
    "path",
    [
        "",
        "/etc/app.py",
        "../app.py",
        "src/../../app.py",
        ".git/config",
        "./.git/HEAD",
        "vendor/lib/.git/config",
        ".github/workflows/ci.yml",
        ".DS_Store",
        "src/.DS_Store",
        "src/__pycache__/a.cpython-312.pyc",
        "uv.lock",
        "web/package-lock.json",
        "pyproject.toml",
        "svc/go.mod",
        "tests/test_app.py",
        "src/foo_test.go",
        "web/__tests__/a.js",
    ],
)
def test_forbidden_paths(path):
    assert c2t.forbidden_paths([path], ["**"]) != []


def test_allowed_paths_keep_dot_files_and_normalize():
    assert c2t.forbidden_paths(["src/app.py", "./src/.hidden.py", "src/x/../y.py", "src/attest/a.py"], ["**"]) == []


def test_forbidden_paths_are_normalized_sorted_and_unique():
    changed = ["./web/yarn.lock", "src/tests/a.py", "web/yarn.lock", "src/ok.py"]
    assert c2t.forbidden_paths(changed, ["**"]) == ["src/tests/a.py", "web/yarn.lock"]


def test_paths_outside_the_allowed_globs_are_forbidden():
    changed = ["pkg/a.py", "pkg/deep/b.py", "other/c.py", "setup_tools.py"]
    assert c2t.forbidden_paths(changed, ["pkg/*"]) == ["other/c.py", "setup_tools.py"]
    assert c2t.forbidden_paths(["svc/run.py"], ["svc/run.py"]) == []


# --- Lifecycle and candidates -----------------------------------------------------------------


def test_a_target_check_fails_in_every_task_state_run():
    healthy = [{"m::gone": "passed", "m::flaky": "passed", "m::kept": "passed", "m::broken": "failed"}] * 4
    challenge = [
        {"m::gone": "failed", "m::flaky": "failed", "m::kept": "passed", "m::broken": "failed"},
        {"m::gone": "failed", "m::flaky": "passed", "m::kept": "passed", "m::broken": "failed"},
    ]
    assert c2t.lifecycle_checks(challenge, healthy) == (["m::gone"], ["m::kept"])


def test_a_candidate_lists_new_files_including_protected_ones(tmp_path):
    tree = tmp_path / "tree"
    tree.mkdir()
    (tree / "core.py").write_text("LIMIT = 3\n")

    def make(repo: Path) -> None:
        (repo / "extra").mkdir()
        (repo / "extra" / "plugin.py").write_text("ENABLED = True\n")
        (repo / ".github").mkdir()
        (repo / ".github" / "ci-é.yml").write_text("on: push\n")

    candidate = c2t._make_candidate(tree, "agent-reconstruction", make)
    assert not isinstance(candidate, str)
    assert sorted(candidate.changed_files) == [".github/ci-é.yml", "extra/plugin.py"]
    assert "new file mode" in candidate.task_patch and "deleted file mode" in candidate.restore_patch
    assert c2t.forbidden_paths(candidate.changed_files, ["**"]) == [".github/ci-é.yml"]


# --- L1 and L2 --------------------------------------------------------------------------------


def _repo(root: Path, files: dict[str, str]) -> Path:
    """A committed git repo with ``files``."""
    root.mkdir(parents=True)
    _git(root, "init", "-q")
    for path, text in files.items():
        (root / path).parent.mkdir(parents=True, exist_ok=True)
        (root / path).write_text(text)
    _git(root, "add", "-A")
    _git(root, "commit", "-q", "-m", "base")
    return root


def _diff(root: Path, before: dict[str, str], after: dict[str, str | None]) -> str:
    """The git diff that turns ``before`` into ``after`` (None deletes a file)."""
    repo = _repo(root, before)
    for path, text in after.items():
        target = repo / path
        if text is None:
            target.unlink()
        else:
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(text)
    _git(repo, "add", "-A")
    return subprocess.run(
        ["git", "-C", str(repo), "diff", "--cached", "--binary"], check=True, capture_output=True, text=True
    ).stdout


def test_patch_reversal_undoes_the_pr_and_fails_cleanly_when_it_cannot(tmp_path):
    before = {"calc.py": "def total(xs):\n    return sum(xs)\n", "util.py": "A = 1\n"}
    after = {"calc.py": "def total(xs, start=0):\n    return sum(xs, start)\n", "util.py": "A = 2\n"}
    patch = _diff(tmp_path / "pr", before, after)
    repo = _repo(tmp_path / "modern", after)

    assert c2t.patch_reversal(repo, patch) is None
    assert (repo / "calc.py").read_text() == before["calc.py"] and (repo / "util.py").read_text() == "A = 1\n"

    (repo / "calc.py").write_text(after["calc.py"])
    reason = c2t.patch_reversal(repo, patch)
    assert reason and reason.startswith("the source patch doesn't apply in reverse")
    assert (repo / "calc.py").read_text() == after["calc.py"], "nothing is applied when one file fails"


PR_BEFORE = "def area(w, h):\n    return w * h\n"
PR_AFTER = "def area(w, h, scale=1):\n    size = w * h\n    return size * scale\n"


def test_code_mapping_puts_the_removed_block_back_at_an_exact_match(tmp_path):
    patch = _diff(tmp_path / "pr", {"geo.py": PR_BEFORE}, {"geo.py": PR_AFTER})
    modern = "import math\n\n\n" + PR_AFTER + "\n\ndef perimeter(w, h):\n    return 2 * (w + h)\n"
    repo = _repo(tmp_path / "modern", {"geo.py": modern})

    assert c2t.code_mapping(repo, patch) is None
    assert (repo / "geo.py").read_text() == modern.replace(PR_AFTER, PR_BEFORE)


def test_code_mapping_normalizes_indentation_and_reindents_the_removed_block(tmp_path):
    before = "def area(w, h):\n    if w < 0:\n        raise ValueError\n    return w * h\n"
    after = "def area(w, h):\n    check(w)\n    return w * h\n"
    patch = _diff(tmp_path / "pr", {"geo.py": before}, {"geo.py": after})
    modern = "class Shape:\n    def area(w, h):\n        check(w)\n        return w * h\n"
    repo = _repo(tmp_path / "modern", {"geo.py": modern})

    assert c2t.code_mapping(repo, patch) is None
    assert (repo / "geo.py").read_text() == (
        "class Shape:\n    def area(w, h):\n        if w < 0:\n            raise ValueError\n        return w * h\n"
    )


def test_code_mapping_maps_every_pair_in_a_hunk(tmp_path):
    before = "a = 1\nb = 2\nc = 3\nd = 4\n"
    after = "a = 10\nb = 2\nc = 30\nd = 4\n"
    patch = _diff(tmp_path / "pr", {"v.py": before}, {"v.py": after})
    assert len(c2t.parse_patch(patch)[0].hunks) == 1
    repo = _repo(tmp_path / "modern", {"v.py": "x = 0\n" + after})

    assert c2t.code_mapping(repo, patch) is None
    assert (repo / "v.py").read_text() == "x = 0\n" + before


def test_code_mapping_refuses_a_block_that_occurs_twice_or_not_at_all(tmp_path):
    patch = _diff(tmp_path / "pr", {"geo.py": PR_BEFORE}, {"geo.py": PR_AFTER})
    twice = "class A:\n" + "".join("    " + line for line in PR_AFTER.splitlines(True))
    twice += "\n\nclass B:\n" + "".join("        " + line for line in PR_AFTER.splitlines(True))
    repo = _repo(tmp_path / "twice", {"geo.py": twice})
    reason = c2t.code_mapping(repo, patch)
    assert reason == "geo.py, hunk 1: the added lines occur 2 times in the file"
    assert (repo / "geo.py").read_text() == twice

    gone = _repo(tmp_path / "gone", {"geo.py": "def area(w, h):\n    return w * h * 2\n"})
    assert "aren't in the file" in (c2t.code_mapping(gone, patch) or "")


def test_code_mapping_writes_nothing_unless_every_pair_maps(tmp_path):
    before = {"a.py": "X = 1\n", "b.py": "Y = 1\n"}
    after = {"a.py": "X = 2\n", "b.py": "Y = 2\n"}
    patch = _diff(tmp_path / "pr", before, after)
    repo = _repo(tmp_path / "modern", {"a.py": "X = 2\n", "b.py": "Y = 3\n"})

    assert (c2t.code_mapping(repo, patch) or "").startswith("b.py, hunk 1:")
    assert (repo / "a.py").read_text() == "X = 2\n"


@pytest.mark.parametrize(
    "before, after, reason",
    [
        ("a = 1\nb = 2\n", "a = 1\nnew = 0\nb = 2\n", "pure additions or deletions are outside L2 (m.py, hunk 1)"),
        ("a = 1\nold = 0\nb = 2\n", "a = 1\nb = 2\n", "pure additions or deletions are outside L2 (m.py, hunk 1)"),
        ("import os\n\nX = 1\n", "import sys\n\nX = 1\n", "import-only changes are outside L2 (m.py, hunk 1)"),
        (
            "from pkg import (\n    alpha,\n    beta,\n)\nX = 1\n",
            "from pkg import (\n    alpha,\n    gamma,\n)\nX = 1\n",
            "import-only changes are outside L2 (m.py, hunk 1)",
        ),
    ],
)
def test_code_mapping_leaves_unpaired_and_import_only_changes_to_l3(tmp_path, before, after, reason):
    patch = _diff(tmp_path / "pr", {"m.py": before}, {"m.py": after})
    repo = _repo(tmp_path / "modern", {"m.py": after})
    assert c2t.code_mapping(repo, patch) == reason


def test_code_mapping_treats_go_and_rust_imports_as_imports(tmp_path):
    go = 'diff --git a/m.go b/m.go\n--- a/m.go\n+++ b/m.go\n@@ -1,4 +1,4 @@\n import (\n-\t"fmt"\n+\t"log"\n )\n \n'
    rust = (
        "diff --git a/m.rs b/m.rs\n--- a/m.rs\n+++ b/m.rs\n@@ -1 +1 @@\n-use std::io;\n+use std::fmt::{self, Write};\n"
    )
    repo = _repo(tmp_path / "modern", {"m.go": 'import (\n\t"log"\n)\n\n', "m.rs": "use std::fmt::{self, Write};\n"})
    assert c2t.code_mapping(repo, go) == "import-only changes are outside L2 (m.go, hunk 1)"
    assert c2t.code_mapping(repo, rust) == "import-only changes are outside L2 (m.rs, hunk 1)"


@pytest.mark.parametrize(
    "extra",
    [
        "diff --git a/new.py b/new.py\nnew file mode 100644\n--- /dev/null\n+++ b/new.py\n@@ -0,0 +1 @@\n+N = 1\n",
        "diff --git a/old.py b/old.py\ndeleted file mode 100644\n--- a/old.py\n+++ /dev/null\n@@ -1 +0,0 @@\n-O = 1\n",
        "diff --git a/pkg/__init__.py b/pkg/__init__.py\nnew file mode 100644\nindex 0000000..e69de29\n",
        "diff --git a/gone.py b/gone.py\ndeleted file mode 100644\nindex e69de29..0000000\n",
        "diff --git a/logo.png b/logo.png\nnew file mode 100644\nBinary files /dev/null and b/logo.png differ\n",
    ],
)
def test_code_mapping_leaves_file_additions_and_deletions_to_l3(tmp_path, extra):
    edit = "diff --git a/m.py b/m.py\n--- a/m.py\n+++ b/m.py\n@@ -1 +1 @@\n-X = 1\n+X = 2\n"
    repo = _repo(tmp_path / "modern", {"m.py": "X = 2\n"})
    reason = c2t.code_mapping(repo, edit + extra)
    assert reason and reason.startswith("file additions or deletions are outside L2 (")
    assert (repo / "m.py").read_text() == "X = 2\n"


def test_code_mapping_skips_test_files(tmp_path):
    before = {"src/m.py": "X = 1\n", "tests/test_m.py": "def test_x():\n    pass\n"}
    after = {"src/m.py": "X = 2\n", "tests/test_m.py": "def test_x():\n    assert True\n"}
    patch = _diff(tmp_path / "pr", before, after)
    repo = _repo(tmp_path / "modern", {"src/m.py": "X = 2\n", "tests/test_m.py": "changed since\n"})

    assert c2t.code_mapping(repo, patch) is None
    assert (repo / "src/m.py").read_text() == "X = 1\n" and (repo / "tests/test_m.py").read_text() == "changed since\n"

    tests_only = _diff(tmp_path / "pr2", {"tests/test_m.py": "a\n"}, {"tests/test_m.py": "b\n"})
    assert c2t.code_mapping(repo, tests_only) == "no source change to map"


def test_code_mapping_finds_a_moved_file_by_name_under_a_same_named_parent(tmp_path):
    patch = _diff(tmp_path / "pr", {"src/shapes/geo.py": PR_BEFORE}, {"src/shapes/geo.py": PR_AFTER})
    repo = _repo(tmp_path / "modern", {"lib/v2/shapes/geo.py": PR_AFTER, "lib/other/geo.py": PR_AFTER})

    assert c2t.code_mapping(repo, patch) is None
    assert (repo / "lib/v2/shapes/geo.py").read_text() == PR_BEFORE
    assert (repo / "lib/other/geo.py").read_text() == PR_AFTER


def test_code_mapping_fails_when_a_moved_file_is_ambiguous_or_cannot_be_found(tmp_path):
    patch = _diff(tmp_path / "pr", {"src/shapes/geo.py": PR_BEFORE}, {"src/shapes/geo.py": PR_AFTER})
    two = _repo(tmp_path / "two", {"a/shapes/geo.py": PR_AFTER, "b/shapes/geo.py": PR_AFTER})
    assert c2t.code_mapping(two, patch) == "can't resolve src/shapes/geo.py on the modern base"

    root_patch = _diff(tmp_path / "pr2", {"geo.py": PR_BEFORE}, {"geo.py": PR_AFTER})
    moved_root = _repo(tmp_path / "root", {"pkg/geo.py": PR_AFTER})
    assert c2t.code_mapping(moved_root, root_patch) == "can't resolve geo.py on the modern base"


PR_DIFF_BODY = (
    "@@ -1,2 +1,3 @@\n-def area(w, h):\n-    return w * h\n+def area(w, h, scale=1):\n+    size = w * h\n"
    "+    return size * scale\n"
)


def test_code_mapping_only_edits_regular_files_inside_the_repo(tmp_path):
    outside = tmp_path / "outside.py"
    outside.write_text(PR_AFTER)
    repo = _repo(tmp_path / "modern", {"README": "x\n"})
    (repo / "geo.py").symlink_to(outside)
    (repo / "lib" / "shapes").mkdir(parents=True)
    (repo / "lib" / "shapes" / "geo.py").symlink_to(outside)
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "links")
    for path in ("geo.py", "src/shapes/geo.py", "../outside.py", "/etc/shapes/geo.py"):
        patch = f"diff --git a/{path} b/{path}\n--- a/{path}\n+++ b/{path}\n" + PR_DIFF_BODY
        assert c2t.code_mapping(repo, patch) == f"can't resolve {path} on the modern base", path
    assert outside.read_text() == PR_AFTER


def test_code_mapping_finds_a_file_whose_name_has_glob_characters(tmp_path):
    path = "routes/[id]/page.ts"
    patch = f"diff --git a/app/{path} b/app/{path}\n--- a/app/{path}\n+++ b/app/{path}\n@@ -1 +1 @@\n-old()\n+fresh()\n"
    repo = _repo(tmp_path / "modern", {f"web/{path}": "fresh()\n"})
    assert c2t.code_mapping(repo, patch) is None
    assert (repo / "web" / path).read_text() == "old()\n"


def test_code_mapping_keeps_crlf_endings_and_a_missing_final_newline(tmp_path):
    repo = _repo(tmp_path / "modern", {"README": "x\n"})
    (repo / "crlf.py").write_bytes(b"A = 2\r\nB = 0\r\n")
    (repo / "eof.py").write_bytes(b"B = 0\nA = 2")
    crlf = "diff --git a/crlf.py b/crlf.py\n--- a/crlf.py\n+++ b/crlf.py\n@@ -1 +1 @@\n-A = 1\n+A = 2\n"
    eof = (
        "diff --git a/eof.py b/eof.py\n--- a/eof.py\n+++ b/eof.py\n@@ -2 +2 @@\n-A = 1\n"
        "\\ No newline at end of file\n+A = 2\n\\ No newline at end of file\n"
    )
    assert c2t.code_mapping(repo, crlf + eof) is None
    assert (repo / "crlf.py").read_bytes() == b"A = 1\r\nB = 0\r\n"
    assert (repo / "eof.py").read_bytes() == b"B = 0\nA = 1"


# --- Building cases -------------------------------------------------------------------------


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
