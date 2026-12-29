"""Change2Task fallback: undo a merged PR on a modern base instead of starting at its pre-merge commit.

Used when the pre-merge commit no longer builds or runs its tests. The method and its published
parameters follow Change2Task (Qi et al., arXiv 2607.28591); this implementation is written from the
paper. A modern base ``H`` (frozen once per run, by default the default branch head) gets a task
patch ``D`` that removes the PR's behavior, giving the task state ``C``. The restoration patch ``G``
is the inverse of ``D`` and is the case's reference fix. ``D`` comes from the first level that
yields an accepted candidate:

- **L1, patch reversal:** apply the PR's source patch in reverse on ``H``.
- **L2, code mapping:** for each pair of removed and added blocks in a hunk, find the added block
  in the file on ``H`` (exactly, then with indentation normalized); if it occurs exactly once, put
  the removed block back, reindented. File additions or deletions, pure additions or deletions,
  and import-only changes put the PR outside L2.
- **L3, agent reconstruction:** a pluggable ``Reconstructor`` edits a copy of ``H``, given all
  earlier feedback (up to four attempts).

The checks each candidate must pass, and where this differs from the paper, are in plan.md
Phase 5.
"""

import ast
import hashlib
import json
import logging
import os
import posixpath
import re
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Callable
from dataclasses import dataclass, field
from fnmatch import fnmatch
from pathlib import Path, PurePosixPath
from typing import Literal

from pydantic import BaseModel, Field

from .environment import (
    PACKAGE_DIRS,
    ContainerRuntime,
    ensure_clone,
    ensure_commit,
    export_tree,
    freeze,
    patch_paths,
    pr_start_sha,
    spec_for,
)
from .fix_cases import (
    Construction,
    FixCase,
    case_id,
    is_test_module,
    is_test_path,
    run_states,
    split_diff,
)
from .quality import (
    LEFTOVER_HINT,
    find_leftover_hints,
    leftover_terms,
    tag_case,
    tree_interfaces,
)
from .records import PullRequestRecord

if sys.version_info >= (3, 11):
    import tomllib
else:  # pragma: no cover
    import tomli as tomllib

logger = logging.getLogger(__name__)

FIDELITY_WEIGHTS = {
    "files": 0.18,
    "hunks": 0.20,
    "changed_lines": 0.28,
    "symbols": 0.10,
    "target_checks": 0.12,
    "regression_checks": 0.12,
}
MIN_FIDELITY = 0.65
MIN_SCOPE = 0.50
MAX_LINE_SCALE = 2.50
MIN_REGRESSION_RATIO = 0.25
MAX_L3_ATTEMPTS = 4
LIFECYCLE_REPEATS = 2
"""Runs per lifecycle state. Change2Task repeats the checks to catch unstable outcomes; 2 follows its default."""

PROTECTED_PATTERNS = (".git/**", ".github/**", "**/.DS_Store", "**/__pycache__/**")
"""Repository metadata and build debris, after Change2Task's protected paths (its own repo's layout, such as
``paper/`` and ``evaluation*/``, is left out)."""
DEPENDENCY_MANIFESTS = frozenset(
    {"Cargo.toml", "go.mod", "package.json", "pom.xml", "pyproject.toml", "requirements.txt", "setup.cfg", "setup.py"}
)
DOC_SUFFIXES = (".md", ".rst", ".adoc")
"""Docs left out of the source change, after Change2Task, which leaves them out of the change to undo."""
LOCKFILE_NAMES = frozenset(
    {"Cargo.lock", "Pipfile.lock", "package-lock.json", "pnpm-lock.yaml", "poetry.lock", "uv.lock", "yarn.lock"}
)


_HUNK_HEADER = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@[ ]?(.*)")
_GIT_IDENTITY = ["-c", "user.name=pr-datasets", "-c", "user.email=pr-datasets@localhost", "-c", "commit.gpgsign=false"]


# --- Unified diff parsing ----------------------------------------------------------------------


@dataclass
class DiffLine:
    kind: Literal["+", "-", " ", "\\"]
    value: str
    """The line without its prefix, with its newline."""


@dataclass
class Hunk:
    source_start: int
    source_length: int
    target_start: int
    target_length: int
    section: str
    lines: list[DiffLine] = field(default_factory=list)


@dataclass
class FilePatch:
    source: str
    target: str
    hunks: list[Hunk] = field(default_factory=list)
    is_rename: bool = False

    @property
    def path(self) -> str:
        """The source path without its ``a/`` prefix; the target for a new or renamed file."""
        path = (
            self.target
            if self.source == "/dev/null" or (self.is_rename and self.target != "/dev/null")
            else self.source
        )
        return path[2:] if re.match(r"^[ab]/", path) else path

    @property
    def is_added_file(self) -> bool:
        if self.source == "/dev/null":
            return True
        return len(self.hunks) == 1 and self.hunks[0].source_start == 0 and self.hunks[0].source_length == 0

    @property
    def is_removed_file(self) -> bool:
        if self.target == "/dev/null":
            return True
        return len(self.hunks) == 1 and self.hunks[0].target_start == 0 and self.hunks[0].target_length == 0

    @property
    def added(self) -> int:
        return sum(1 for h in self.hunks for line in h.lines if line.kind == "+")

    @property
    def removed(self) -> int:
        return sum(1 for h in self.hunks for line in h.lines if line.kind == "-")


def parse_patch(text: str) -> list[FilePatch]:
    """Parse a git unified diff. Binary and mode-only entries come back with no hunks."""
    files: list[FilePatch] = []
    current: FilePatch | None = None
    lines = text.splitlines(keepends=True)
    i = 0
    while i < len(lines):
        line = lines[i]
        if line.startswith("diff --git "):
            a, _, b = line.rstrip("\r\n").removeprefix("diff --git ").partition(" b/")
            current = FilePatch(source=a, target="b/" + b)
            files.append(current)
        elif current is not None and line.startswith("rename from "):
            current.is_rename = True
        elif current is not None and line.startswith("new file mode"):
            current.source = "/dev/null"
        elif current is not None and line.startswith("deleted file mode"):
            current.target = "/dev/null"
        elif current is not None and line.startswith("--- "):
            current.source = line[4:].rstrip("\r\n").split("\t")[0]
        elif current is not None and line.startswith("+++ "):
            current.target = line[4:].rstrip("\r\n").split("\t")[0]
        elif current is not None and (header := _HUNK_HEADER.match(line)):
            hunk = Hunk(
                int(header.group(1)),
                int(header.group(2) or 1),
                int(header.group(3)),
                int(header.group(4) or 1),
                header.group(5).rstrip("\r\n"),
            )
            current.hunks.append(hunk)
            old = new = 0
            while (old < hunk.source_length or new < hunk.target_length) and i + 1 < len(lines):
                i += 1
                body = lines[i]
                kind = body[0] if body[:1] in ("+", "-", " ", "\\") else " "
                value = body[1:] if body[:1] in ("+", "-", " ", "\\") else body
                hunk.lines.append(DiffLine(kind, value))  # type: ignore[arg-type]
                old += kind in ("-", " ")
                new += kind in ("+", " ")
            if i + 1 < len(lines) and lines[i + 1].startswith("\\"):
                i += 1
                hunk.lines.append(DiffLine("\\", lines[i][1:]))
        i += 1
    return files


_TEST_DIR = re.compile(r"(?i)^(?:tests?|specs?|testing|__tests__|e2e)$|^tests?_|_tests?$")
_TEST_NAME = re.compile(
    r"^(?:test_.+|.+_tests?\.\w+|.+\.(?:test|spec)\.\w+|conftest\.py|[A-Z]\w*Tests?\.(?:java|kt)|Test[A-Z]\w*\.(?:java|kt))$"
)


def is_change2task_test_file(path: str) -> bool:
    """Whether ``path`` is test code the scope check must protect (the evaluator's tests).

    True under a test directory (``tests/``, ``test/``, ``spec/``, ``__tests__/``, ``e2e/``, ``test_*/``, ``*_test/``)
    or for a test file name in Python, Go, Rust, TypeScript/JavaScript or Java (``test_*.py``, ``*_test.go``,
    ``*.test.ts``, ``*.spec.js``, ``FooTest.java``, ``conftest.py``).
    """
    parts = PurePosixPath(path).parts
    if not parts:
        return False
    return any(_TEST_DIR.search(part) for part in parts[:-1]) or bool(_TEST_NAME.match(parts[-1]))


# --- Fidelity ---------------------------------------------------------------------------------


class ChangeProfile(BaseModel):
    """Change2Task's source change profile."""

    files: int
    hunks: int
    changed_lines: int
    symbols: int
    target_checks: int = 0
    regression_checks: int = 0
    symbol_names: list[str] = Field(default_factory=list)


class FidelityReport(BaseModel):
    weighted_score: float
    components: dict[str, float]
    directional_ratios: dict[str, float | None]
    failure_tags: list[str]

    @property
    def passed(self) -> bool:
        return not self.failure_tags


def patch_profile(patch: str, target_checks: int = 0, regression_checks: int = 0) -> ChangeProfile:
    """The paper's source change profile of ``patch``: the files, hunks, changed lines and symbols it touches,
    plus the given check counts. ``symbol_names`` lists the symbols found.

    A symbol is a name defined on a changed line or named by a hunk header (the enclosing definition git
    finds), for the definition keywords of Python, TypeScript, Java, Go and Rust.
    """
    files = parse_patch(patch)
    names: set[str] = set()
    for file in files:
        for hunk in file.hunks:
            texts = [hunk.section] + [line.value for line in hunk.lines if line.kind in "+-"]
            names.update(name for text in texts if (name := _defined_name(text)))
    return ChangeProfile(
        files=len(files),
        hunks=sum(len(f.hunks) for f in files),
        changed_lines=sum(f.added + f.removed for f in files),
        symbols=len(names),
        target_checks=target_checks,
        regression_checks=regression_checks,
        symbol_names=sorted(names),
    )


_MODIFIERS = (
    r"(?:(?:public|private|protected|internal|static|final|abstract|async|export|default|declare|override|"
    r"sealed|open|inline|unsafe|extern|synchronized|pub(?:\([^)]*\))?)\s+)"
)
_KEYWORD_DEFINITION = re.compile(
    rf"^\s*{_MODIFIERS}*(?:func\s+(?:\([^)]*\)\s*)?|impl\b\s*(?:<[^>]*>)?\s*|function\b\*?\s*|"
    r"(?:def|class|interface|enum|struct|trait|fn|type|mod)\s+)([A-Za-z_]\w*)"
)
_METHOD_DEFINITION = re.compile(rf"^\s*{_MODIFIERS}+(?:[\w<>\[\],.?]+\s+)?([A-Za-z_]\w*)\s*\(")


def _defined_name(text: str) -> str | None:
    """The name ``text`` defines: after a definition keyword, or a method declared with modifiers (Java, TS)."""
    found = _KEYWORD_DEFINITION.match(text) or _METHOD_DEFINITION.match(text)
    return found.group(1) if found else None


def compare_profiles(source: ChangeProfile, restoration: ChangeProfile) -> FidelityReport:
    """The paper's profile fidelity and gates (Methodology, "Lifecycle and Scope Validation"), comparing the
    PR's source patch with the restoration patch.

    Each component scores the smaller count over the larger (1 when both are 0), and the weighted sum must be
    at least ``MIN_FIDELITY``. The restoration must keep ``MIN_SCOPE`` of the source's files, hunks and lines
    and ``MIN_REGRESSION_RATIO`` of its regression checks, and have at most ``MAX_LINE_SCALE`` times its lines.
    ``directional_ratios`` is restoration over source (None when the source count is 0, which no gate checks).
    """
    components: dict[str, float] = {}
    ratios: dict[str, float | None] = {}
    for name in FIDELITY_WEIGHTS:
        old, new = getattr(source, name), getattr(restoration, name)
        components[name] = 1.0 if old == new == 0 else min(old, new) / max(old, new)
        ratios[name] = new / old if old else None
    score = sum(weight * components[name] for name, weight in FIDELITY_WEIGHTS.items())
    tags = []
    if round(score, 9) < MIN_FIDELITY:
        tags.append(f"fidelity_below_{MIN_FIDELITY:.2f}")
    for name, tag in (("files", "file_scope"), ("hunks", "hunk_scope"), ("changed_lines", "line_scope")):
        ratio = ratios[name]
        if ratio is not None and ratio < MIN_SCOPE:
            tags.append(f"{tag}_below_{MIN_SCOPE:.2f}")
    lines, regressions = ratios["changed_lines"], ratios["regression_checks"]
    if lines is not None and lines > MAX_LINE_SCALE:
        tags.append(f"line_scale_above_{MAX_LINE_SCALE:.2f}")
    if regressions is not None and regressions < MIN_REGRESSION_RATIO:
        tags.append(f"regression_ratio_below_{MIN_REGRESSION_RATIO:.2f}")
    return FidelityReport(weighted_score=score, components=components, directional_ratios=ratios, failure_tags=tags)


def size_problems(source: ChangeProfile, restoration: ChangeProfile) -> list[str]:
    """The gates that don't need test runs, checked before building images."""
    checks = ("file_scope", "hunk_scope", "line_scope", "line_scale")
    report = compare_profiles(source, restoration.model_copy(update={"regression_checks": source.regression_checks}))
    return [tag for tag in report.failure_tags if tag.startswith(checks)]


# --- Scope ------------------------------------------------------------------------------------


def forbidden_paths(changed: list[str], allowed: list[str]) -> list[str]:
    """Changed paths a task patch may not touch, or that fall outside ``allowed`` globs (sorted, normalized).

    Forbidden: empty, absolute or ``..`` paths, anything in ``.git``, ``PROTECTED_PATTERNS``, lock files,
    dependency manifests and test files.
    """
    bad = set()
    for path in changed:
        normal = posixpath.normpath(path) if path else ""
        parts = normal.split("/")
        if (
            normal in ("", ".")
            or normal.startswith("/")
            or ".." in parts
            or ".git" in parts
            or any(fnmatch(normal, p) or (p.startswith("**/") and fnmatch(normal, p[3:])) for p in PROTECTED_PATTERNS)
            or parts[-1] in LOCKFILE_NAMES
            or parts[-1] in DEPENDENCY_MANIFESTS
            or is_change2task_test_file(normal)
            or is_test_path(normal)
            or not any(fnmatch(normal, glob) for glob in allowed)
        ):
            bad.add(normal)
    return sorted(bad)


# --- L1 and L2 --------------------------------------------------------------------------------


def patch_reversal(repo: Path, source_patch: str) -> str | None:
    """L1 on the working tree of git repo ``repo``; returns why it failed, or None.

    ``git apply`` changes nothing unless every hunk applies, so a failure leaves the tree as it was.
    """
    applied = subprocess.run(
        ["git", "-C", str(repo), "apply", "--reverse", "-"], input=source_patch, capture_output=True, text=True
    )
    if applied.returncode:
        return "the source patch doesn't apply in reverse: " + applied.stderr.strip()[-1000:]
    return None


_IMPORT = re.compile(
    r"^\s*(?:import\b|from\s+\S+\s+import\b|(?:pub\s+)?use\s+[^;]+;\s*$|export\s+(?:\*|\{[^}]*\})\s+from\b|#include\b)"
)


def code_mapping(repo: Path, source_patch: str) -> str | None:
    """L2 on the working tree of git repo ``repo``; returns why it failed, or None.

    Each pair of removed and added blocks in a hunk is mapped once: the added block is looked up in the file
    on the modern base, exactly and then with indentation normalized, and if it occurs exactly once the removed
    block takes its place, reindented to match. A PR with a file addition or deletion, a pure addition or
    deletion, or an import-only change is outside L2. Test files aren't mapped. Nothing is written unless
    every pair maps.
    """
    pairs: dict[str, list[tuple[int, list[str], list[str]]]] = {}
    for file in parse_patch(source_patch):
        if is_change2task_test_file(file.path) or is_test_path(file.path):
            continue
        if file.is_added_file or file.is_removed_file:
            return f"file additions or deletions are outside L2 ({file.path})"
        if not file.hunks:
            return f"{file.path} has no text hunks to map"
        for number, hunk in enumerate(file.hunks, 1):
            for removed, added, import_only in _change_blocks(hunk):
                if not removed or not added:
                    return f"pure additions or deletions are outside L2 ({file.path}, hunk {number})"
                if import_only:
                    return f"import-only changes are outside L2 ({file.path}, hunk {number})"
                pairs.setdefault(file.path, []).append((number, removed, added))
    if not pairs:
        return "no source change to map"
    texts: dict[Path, list[str]] = {}
    for path, edits in pairs.items():
        target = _resolve(repo, path)
        if target is None:
            return f"can't resolve {path} on the modern base"
        if target not in texts:
            # Split on "\n" only, as diffs do (``splitlines`` also splits on form feeds and other breaks).
            texts[target] = re.findall(r"[^\n]*\n|[^\n]+$", target.read_bytes().decode("utf-8", "surrogateescape"))
        lines = texts[target]
        for number, removed, added in edits:
            mapped = _put_back(lines, removed, added)
            if isinstance(mapped, str):
                return f"{path}, hunk {number}: {mapped}"
            lines = mapped
        texts[target] = lines
    for target, lines in texts.items():
        target.write_bytes("".join(lines).encode("utf-8", "surrogateescape"))
    return None


def _change_blocks(hunk: Hunk) -> list[tuple[list[str], list[str], bool]]:
    """Each run of changed lines in ``hunk`` as (removed, added, import-only), lines without their endings.

    A run is import-only when every non-blank line is an import, counting the lines inside a parenthesized
    import (Python ``from x import (``, Go ``import (``).
    """
    blocks = []
    removed: list[str] = []
    added: list[str] = []
    imports, other, in_import = 0, 0, False
    for line in [*hunk.lines, DiffLine(" ", "")]:
        if line.kind == "\\":
            continue
        text = line.value.rstrip("\r\n")
        starts_import = bool(_IMPORT.match(text))
        is_import = in_import or starts_import
        if starts_import and text.rstrip().endswith("("):
            in_import = True
        elif in_import and ")" in text:
            in_import = False
        if line.kind == " ":
            if removed or added:
                blocks.append((removed, added, imports > 0 and other == 0))
            removed, added, imports, other = [], [], 0, 0
            continue
        (removed if line.kind == "-" else added).append(text)
        if is_import:
            imports += 1
        elif text.strip():
            other += 1
    return blocks


def _resolve(repo: Path, path: str) -> Path | None:
    """The regular file inside ``repo`` at ``path``; if there is none, the one tracked file with the same name
    under a parent directory of the same name (the file moved); None if neither."""
    pure = PurePosixPath(path)
    if pure.is_absolute() or ".." in pure.parts:
        return None
    root = repo.resolve()

    def regular(candidate: Path) -> bool:
        return candidate.is_file() and not candidate.is_symlink() and candidate.resolve().is_relative_to(root)

    if regular(repo / pure):
        return repo / pure
    if len(pure.parts) < 2:
        return None
    tracked = [PurePosixPath(p) for p in _git(repo, "ls-files", "-z").split("\0") if p]
    found = [repo / p for p in tracked if p.name == pure.name and p.parent.name == pure.parent.name]
    found = [p for p in found if regular(p)]
    return found[0] if len(found) == 1 else None


def _put_back(lines: list[str], removed: list[str], added: list[str]) -> list[str] | str:
    """``lines`` with the one occurrence of ``added`` replaced by ``removed``, or why it can't be done."""
    bare = [line.rstrip("\r\n") for line in lines]
    size = len(added)
    starts = range(len(bare) - size + 1)
    found = [i for i in starts if bare[i : i + size] == added]
    if not found:
        wanted = _dedent(added)[1]
        found = [i for i in starts if _dedent(bare[i : i + size])[1] == wanted]
    if not found:
        return "the added lines aren't in the file, even with indentation normalized"
    if len(found) > 1:
        return f"the added lines occur {len(found)} times in the file"
    start = found[0]
    old_indent, new_indent = _dedent(added)[0], _dedent(bare[start : start + size])[0]
    ending = "\r\n" if lines[start].endswith("\r\n") else "\n"
    restored = [_reindent(line, old_indent, new_indent) + ending for line in removed]
    if not lines[start + size - 1].endswith("\n"):
        restored[-1] = restored[-1].rstrip("\r\n")
    return lines[:start] + restored + lines[start + size :]


def _dedent(block: list[str]) -> tuple[str, list[str]]:
    """The common leading whitespace of ``block``'s non-blank lines, and the lines without it (blank ones empty)."""
    indents = [line[: len(line) - len(line.lstrip())] for line in block if line.strip()]
    common = os.path.commonprefix(indents) if indents else ""
    return common, [line[len(common) :] if line.strip() else "" for line in block]


def _reindent(line: str, old: str, new: str) -> str:
    """``line`` moved from indentation ``old`` to ``new``."""
    if not line.strip() or old == new:
        return line
    if line.startswith(old):
        return new + line[len(old) :]
    shift = len(new) - len(old)
    if shift > 0:
        return new[:shift] + line
    lead = len(line) - len(line.lstrip())
    return line[min(lead, -shift) :]


# --- L3 hook ----------------------------------------------------------------------------------


class ReconstructionRequest(BaseModel):
    """What an L3 construction agent gets. It edits ``worktree`` (a git repo of the modern base) in place.

    Attributes:
        feedback: Why each earlier level and attempt failed, oldest first (``"L1: ..."``, ``"L2: ..."``).
    """

    statement: str
    source_patch: str
    worktree: Path
    target_test_files: list[str]
    attempt: int
    max_attempts: int
    feedback: list[str] = Field(default_factory=list)


Reconstructor = Callable[[ReconstructionRequest], str | None]
"""L3 hook: edits ``request.worktree`` so the PR's behavior is gone and the rest still works.

Returns why the attempt failed (an agent timeout or error), or None; the reason becomes the attempt's feedback."""


# --- Building a case --------------------------------------------------------------------------


def modern_base(clone: Path, ref: str = "origin/HEAD") -> str:
    """The commit to freeze as the modern base: the default branch head unless a ref is given."""
    return _git(clone, "rev-parse", f"{ref}^{{commit}}").strip()


class _Candidate(BaseModel):
    level: Construction
    task_patch: str
    restore_patch: str
    changed_files: list[str]


@dataclass
class _Inputs:
    """What every candidate of one PR is checked against."""

    runtime: ContainerRuntime
    record: PullRequestRecord
    clone: Path
    modern: str
    modern_tree: Path
    out: Path
    test_files: list[str]
    test_support: list[str]
    source_profile: ChangeProfile
    source_targets: int
    allowed: list[str]
    history_tests: str
    pre: str


def build_change2task_case(
    record: PullRequestRecord,
    statement: str,
    statement_source: Literal["issue", "generated"],
    clones: Path,
    work: Path,
    runtime: ContainerRuntime,
    modern_sha: str | None = None,
    reconstruct: Reconstructor | None = None,
    max_l3_attempts: int = MAX_L3_ATTEMPTS,
    repeats: int = LIFECYCLE_REPEATS,
) -> FixCase | None:
    """Build a case on the modern base: L1 once, L2 once, then up to ``max_l3_attempts`` L3 attempts.

    ``modern_sha`` should be resolved once per run (``modern_base``) so tasks share a base.
    """
    if not 0 <= max_l3_attempts <= MAX_L3_ATTEMPTS:
        raise ValueError(f"max_l3_attempts must be between 0 and {MAX_L3_ATTEMPTS}")
    if repeats < LIFECYCLE_REPEATS:
        raise ValueError(f"lifecycle validation needs at least {LIFECYCLE_REPEATS} runs per state")
    if record.merge_commit_sha is None:
        return _skip(record, "no merge commit")
    clone = ensure_clone(record.repo, clones)
    ensure_commit(clone, record.merge_commit_sha)
    modern = modern_sha or modern_base(clone)
    ensure_commit(clone, modern)
    if subprocess.run(
        ["git", "-C", str(clone), "merge-base", "--is-ancestor", record.merge_commit_sha, modern]
    ).returncode:
        # As in Change2Task: there is nothing to undo on a base without the PR.
        return _skip(record, f"the modern base {modern[:12]} doesn't contain the PR's merge commit")
    pre = pr_start_sha(clone, record)
    if pre is None:
        return _skip(record, "the merge commit's first parent isn't main before the PR (a rebase merge?)")
    out = work / record.repo.replace("/", "__") / f"pr-{record.number}-c2t"
    modern_tree = out / f"modern-{modern[:12]}"  # by SHA, so a run on a newer base doesn't reuse an old tree
    if not modern_tree.exists():
        export_tree(clone, modern, modern_tree)
    package_dir = spec_for(clone, record.repo, modern, modern_tree).package_dir
    old_dir = package_dir_at(clone, pre)
    if old_dir not in (package_dir, "."):
        return _skip(
            record, f"the package moved from {old_dir}/ to {package_dir}/; only a move from the root is mapped"
        )
    source_patch, history_tests, changed_tests = split_diff(clone, pre, record.merge_commit_sha, old_dir)
    # As in Change2Task, docs are left out of the change to undo.
    source_patch = _without_paths(source_patch, lambda path: path.lower().endswith(DOC_SUFFIXES))
    where = "" if old_dir == package_dir else f"{package_dir}/"
    if where:
        # The repo became a monorepo after the PR (harness-sdk's strands-py/): diff again under the package,
        # with only the paths the move put there, and let git write the (quoted) headers.
        moves = _moves_into(clone, pre, modern, package_dir)
        if moves is None:
            return _skip(record, f"no commit between the PR and the modern base adds {package_dir}/pyproject.toml")

        def moved(patch: str, merge: str = record.merge_commit_sha) -> str:
            paths = [p for p in patch_paths(patch) if moves(p)]
            prefixes = (f"--src-prefix=a/{where}", f"--dst-prefix=b/{where}")
            args = ("diff", "--binary", "--no-renames", *prefixes, pre, merge, "--", *paths)
            return _git(clone, "--literal-pathspecs", *args) if paths else ""

        source_patch, history_tests = moved(source_patch), moved(history_tests)
        changed_tests = [p for p in changed_tests if moves(p)]
    source_targets = _tests_touched(
        clone, pre, record.merge_commit_sha, [p for p in changed_tests if is_test_module(p)]
    )
    changed_tests = [where + p for p in changed_tests]
    if not source_patch or not history_tests:
        return _skip(record, "needs both a source change and a test change")
    if not source_targets:
        return _skip(record, "the PR's test change adds or changes no test function")
    allowed = ["**"] if package_dir == "." else [f"{package_dir}/*"]
    if bad := forbidden_paths(patch_paths(source_patch), allowed):  # git reads quoted (non-ASCII) names
        # As in Change2Task: a change that touches these can never be undone within scope.
        return _skip(record, f"the PR's source change touches paths a task patch may not change: {bad}")
    test_files = [p for p in changed_tests if is_test_module(p) and (modern_tree / p).is_file()]
    if not test_files:
        return _skip(record, "the PR's test modules are not on the modern base")
    # The PR's other test files (conftest, fixtures, helpers) are hidden too, as fix cases hide every changed test path.
    test_support = [p for p in changed_tests if not is_test_module(p) and (modern_tree / p).is_file()]
    inputs = _Inputs(
        runtime=runtime,
        record=record,
        clone=clone,
        modern=modern,
        modern_tree=modern_tree,
        out=out,
        test_files=test_files,
        test_support=test_support,
        source_profile=patch_profile(source_patch),
        source_targets=source_targets,
        allowed=allowed,
        history_tests=history_tests,
        pre=pre,
    )

    def reconstruction(attempt: int, feedback: list[str]) -> Callable[[Path], str | None]:
        def run(repo: Path) -> str | None:
            assert reconstruct is not None
            request = ReconstructionRequest(
                statement=statement,
                source_patch=source_patch,
                worktree=repo,
                target_test_files=test_files,
                attempt=attempt,
                max_attempts=max_l3_attempts,
                feedback=list(feedback),
            )
            return reconstruct(request)

        return run

    levels: list[tuple[str, Construction, Callable[[Path], str | None]]] = [
        ("L1", "patch-reversal", lambda repo: patch_reversal(repo, source_patch)),
        ("L2", "code-mapping", lambda repo: code_mapping(repo, source_patch)),
    ]
    feedback: list[str] = []
    results: dict[str, FixCase | str] = {}
    for index in range(len(levels) + (max_l3_attempts if reconstruct else 0)):
        if index < len(levels):
            label, level, make = levels[index]
        else:
            attempt = index - len(levels) + 1
            label, level, make = f"L3 attempt {attempt}", "agent-reconstruction", reconstruction(attempt, feedback)
        candidate = _make_candidate(modern_tree, level, make)
        if isinstance(candidate, str):
            result: FixCase | str = candidate
        elif candidate.task_patch in results:
            # L2 often rebuilds L1's patch; the same patch gets the same verdict.
            result = results[candidate.task_patch]
        else:
            result = _check(inputs, candidate, repeats)
            results[candidate.task_patch] = result
        if isinstance(result, str):
            logger.info(
                "repo=<%s>, pr=<%d>, level=<%s>, reason=<%s> | rejected", record.repo, record.number, label, result
            )
            feedback.append(f"{label}: {result}")
            continue
        return _finish(inputs, result, statement, statement_source)
    return _skip(record, f"no Change2Task level gave an accepted task state: {feedback}")


def _make_candidate(modern_tree: Path, level: Construction, make: Callable[[Path], str | None]) -> _Candidate | str:
    """Run one level on a scratch git repo of the modern base, then the qualification gate."""
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        repo = Path(tmp) / "repo"
        _scratch_repo(modern_tree, repo)
        if error := make(repo):
            return error
        _git(repo, "add", "-A")
        # No rename detection, so a deleted protected file is listed (and scoped) under its own name.
        task_patch = _git(repo, "diff", "--cached", "--binary", "--no-renames")
        if not task_patch.strip():
            return "candidate patch is empty"
        problems = _qualification_problems(repo)
        if problems:
            return "; ".join(problems)
        restore_patch = _git(repo, "diff", "--cached", "--binary", "--no-renames", "-R")
        changed = _git(repo, "diff", "--cached", "--name-only", "--no-renames", "-z").split("\0")
    return _Candidate(
        level=level, task_patch=task_patch, restore_patch=restore_patch, changed_files=[c for c in changed if c]
    )


def _qualification_problems(repo: Path) -> list[str]:
    """``git diff --check`` and reparsing changed Python, JSON and TOML files (Change2Task's parse check)."""
    problems = []
    check = subprocess.run(["git", "-C", str(repo), "diff", "--cached", "--check"], capture_output=True, text=True)
    if check.returncode != 0:
        problems.append("git diff --check failed: " + (check.stdout + check.stderr)[-2000:])
    for relative in _git(repo, "diff", "--cached", "--name-only", "--no-renames", "-z").split("\0"):
        path = repo / relative
        if not relative or not path.is_file():
            continue
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
            if path.suffix == ".py":
                ast.parse(text, filename=relative)
            elif path.suffix == ".json":
                json.loads(text)
            elif path.suffix == ".toml":
                tomllib.loads(text)
        except (SyntaxError, json.JSONDecodeError, tomllib.TOMLDecodeError) as exc:
            problems.append(f"reparse failed for {relative}: {exc}")
    return problems


def _check(inputs: _Inputs, candidate: _Candidate, repeats: int) -> FixCase | str:
    """Scope, size gates, lifecycle and fidelity; the case so far, or why the candidate failed."""
    if bad := forbidden_paths(candidate.changed_files, inputs.allowed):
        return f"edits outside the allowed scope: {bad}"
    if problems := size_problems(inputs.source_profile, patch_profile(candidate.restore_patch)):
        return ", ".join(problems)

    record, test_files = inputs.record, inputs.test_files
    level_out = inputs.out / candidate.level
    tree = level_out / "base" / "repo"
    if tree.exists():
        shutil.rmtree(tree)
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        repo = Path(tmp) / "repo"
        _scratch_repo(inputs.modern_tree, repo)
        subprocess.run(
            ["git", "-C", str(repo), "apply", "--binary", "-"], input=candidate.task_patch, text=True, check=True
        )
        hidden = [*test_files, *inputs.test_support]
        for path in hidden:
            (repo / path).unlink()
        _git(repo, "add", "-A", "--force")
        # The test patch adds the PR's test files back, at their modern-base version.
        test_patch = _git(repo, "diff", "--cached", "--binary", "-R", "--", *hidden)
        shutil.rmtree(repo / ".git")
        shutil.copytree(repo, tree, symlinks=True)

    variant = f"pr{record.number}-{candidate.level}"
    if candidate.level == "agent-reconstruction":  # several L3 attempts, so tag each by its patch
        variant += "-" + hashlib.sha256(candidate.task_patch.encode()).hexdigest()[:8]
    spec = spec_for(inputs.clone, record.repo, inputs.modern, tree, variant=variant)
    # Healthy and restored are the same tree here (G is the inverse of D), so both run as "after".
    runs = run_states(
        runtime=inputs.runtime,
        spec=spec,
        out=level_out,
        test_patch=test_patch,
        source_patch=candidate.restore_patch,
        test_files=test_files,
        before_runs=repeats,
        after_runs=2 * repeats,
    )
    if isinstance(runs, str):
        return runs
    targets, regressions = lifecycle_checks(*runs)
    if not targets:
        return "no target check: no test passes when healthy and restored and fails by assertion on the task state"
    if not regressions:
        return "no regression check: no test passes in all three states"
    restoration = patch_profile(candidate.restore_patch, len(targets), len(regressions))
    source = inputs.source_profile.model_copy(
        update={"target_checks": inputs.source_targets, "regression_checks": len(regressions)}
    )
    report = compare_profiles(source, restoration)
    if not report.passed:
        return ", ".join(report.failure_tags) + f" (fidelity {report.weighted_score:.2f})"
    return FixCase(
        case_id=case_id(record.repo, record.number),
        repo=record.repo,
        pr=record.number,
        start_sha=inputs.modern,
        problem_statement="",
        linked_issues=[i.number for i in record.linked_issues],
        environment=spec,
        source_patch=candidate.restore_patch,
        test_patch=test_patch,
        test_files=test_files,
        fail_to_pass=targets,
        pass_to_pass=regressions,
        pr_author_type=record.author.type,
        merged_at=record.merged_at.isoformat(),
        construction=candidate.level,
        task_patch=candidate.task_patch,
        fidelity=round(report.weighted_score, 3),
    )


def lifecycle_checks(challenge: list[dict[str, str]], healthy: list[dict[str, str]]) -> tuple[list[str], list[str]]:
    """(target checks, regression checks) from per-test outcomes in every run of each state.

    Targets pass in every healthy/restored run and fail in every task-state run with an assertion
    failure; ``error`` (including import failures) doesn't count, since the paper treats a run that
    can't start as inconclusive.
    """
    passing = set.intersection(*(set(t for t, o in run.items() if o == "passed") for run in healthy))
    targets = sorted(t for t in passing if all(run.get(t) == "failed" for run in challenge))
    regressions = sorted(t for t in passing if all(run.get(t) == "passed" for run in challenge))
    return targets, regressions


def _finish(
    inputs: _Inputs,
    case: FixCase,
    statement: str,
    statement_source: Literal["issue", "generated"],
) -> FixCase:
    """Add the statement, tags, leftover hints and frozen-image record.

    Interfaces are compared between the task state and the modern base, so hints show today's names and
    signatures. Tags read the PR's own test change. Leftover terms leave out names the repo already had
    before the PR, which would match everywhere.
    """
    record = inputs.record
    tree = inputs.out / case.construction / "base" / "repo"
    paths = [f.path for f in parse_patch(case.source_patch)]
    interfaces = tree_interfaces(tree, inputs.modern_tree, paths)
    # Today's names (interfaces) can differ from the PR's; the graded modern test modules use today's.
    tags, hinted = tag_case(statement, inputs.history_tests + "\n" + case.test_patch, interfaces)
    added = [
        i
        for i in tree_interfaces(tree, inputs.modern_tree, paths, new_only=True)
        if not _defined_at(inputs.clone, inputs.pre, i.name)
    ]
    hints = find_leftover_hints(tree, leftover_terms(added, record.number))
    if hints:
        tags.append(LEFTOVER_HINT)
    freeze(inputs.runtime, case.environment)
    case.problem_statement = statement
    case.statement_source = statement_source
    case.tags = tags
    case.hinted_interfaces = hinted
    case.leftover_hints = hints
    return case


def package_dir_at(clone: Path, sha: str) -> str:
    """The first of ``PACKAGE_DIRS`` with a pyproject.toml at ``sha``."""
    for candidate in PACKAGE_DIRS:
        path = "pyproject.toml" if candidate == "." else f"{candidate}/pyproject.toml"
        if (
            subprocess.run(["git", "-C", str(clone), "cat-file", "-e", f"{sha}:{path}"], capture_output=True).returncode
            == 0
        ):
            return candidate
    return "."


def _moves_into(clone: Path, pre: str, modern: str, package_dir: str) -> Callable[[str], bool] | None:
    """Which root paths the commit that moved the package into ``package_dir/`` put there, or None if no
    commit after ``pre`` adds ``package_dir/pyproject.toml``.

    A path moved if the move deleted it and added it under ``package_dir/``; files that stayed at the root
    (README, CI) don't. A path the move commit didn't have (the PR deleted it) follows its top directory.
    """
    added = _git(
        clone, "log", "--format=%H", "--diff-filter=A", f"{pre}..{modern}", "--", f"{package_dir}/pyproject.toml"
    )
    if not added.split():
        return None
    move = added.split()[-1]
    status = _git(clone, "diff", "--no-renames", "--name-status", "-z", f"{move}^", move).split("\0")
    changes = list(zip(status[::2], status[1::2], strict=False))  # -z output ends with a NUL
    new = {p for s, p in changes if s == "A"}
    moved = {p for s, p in changes if s == "D" and f"{package_dir}/{p}" in new}
    had = set(_git(clone, "ls-tree", "-r", "-z", "--name-only", f"{move}^").split("\0"))
    moved_dirs = {p.split("/", 1)[0] for p in moved if "/" in p}
    return lambda path: path in moved or (path not in had and "/" in path and path.split("/", 1)[0] in moved_dirs)


def _defined_at(clone: Path, sha: str, name: str) -> bool:
    """``name`` appears as a word anywhere in the repo at ``sha``."""
    found = subprocess.run(["git", "-C", str(clone), "grep", "-q", "-w", "-F", "-e", name, sha], capture_output=True)
    return found.returncode == 0


def _tests_touched(clone: Path, pre: str, merge: str, paths: list[str]) -> int:
    """Test functions the PR adds or changes in ``paths``: new at ``merge``, or with a different body than at
    ``pre`` (compared with ``ast``)."""
    count = 0
    for path in paths:
        before, after = _tests_in(_show(clone, pre, path)), _tests_in(_show(clone, merge, path))
        count += sum(1 for name, dumped in after.items() if before.get(name) != dumped)
    return count


def _tests_in(source: str | None) -> dict[str, str]:
    """``ast.dump`` of each test function (``test_*``, at module level or in a ``Test*`` class) by qualified name."""
    if source is None:
        return {}
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return {}
    found = {}
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith("test"):
            found[node.name] = ast.dump(node)
        elif isinstance(node, ast.ClassDef) and node.name.startswith("Test"):
            for item in node.body:
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)) and item.name.startswith("test"):
                    found[f"{node.name}.{item.name}"] = ast.dump(item)
    return found


def _show(clone: Path, sha: str, path: str) -> str | None:
    shown = subprocess.run(["git", "-C", str(clone), "show", f"{sha}:{path}"], capture_output=True, text=True)
    return shown.stdout if shown.returncode == 0 else None


def _without_paths(patch: str, drop: Callable[[str], bool]) -> str:
    """``patch`` without the files ``drop`` picks (by their new path, or old path for a deletion)."""
    parts = re.split(r"(?m)^(?=diff --git )", patch)
    return "".join(part for part in parts if not (part.strip() and any(drop(p) for p in patch_paths(part))))


def _scratch_repo(tree: Path, repo: Path) -> None:
    """Copy ``tree`` to ``repo`` and commit it, so a level's edits come out as a git diff."""
    shutil.copytree(tree, repo, symlinks=True)
    _git(repo, "init", "-q")
    _git(repo, "config", "core.hooksPath", "/dev/null")
    _git(repo, "add", "-A", "--force")
    _git(repo, *_GIT_IDENTITY, "commit", "-q", "-m", "modern base")


def _skip(record: PullRequestRecord, reason: str) -> FixCase | None:
    logger.info("repo=<%s>, pr=<%d>, reason=<%s> | no Change2Task case", record.repo, record.number, reason)
    return None


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True, text=True).stdout
