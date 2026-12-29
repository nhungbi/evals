"""Change2Task fallback: undo a merged PR on a modern base instead of starting at its pre-merge commit.

Used when the pre-merge commit no longer builds or runs its tests. Follows Change2Task (arXiv
2607.28591) and its released code (``microsoft/RepoLaunch``, branch ``change2task``, v0.3.0,
MIT); functions ported from it say so. A modern base ``H`` (frozen once per run, by default the
default branch head) gets a task patch ``D`` that removes the PR's behavior, giving the task
state ``C``. The restoration patch ``G`` is the inverse of ``D`` and is the case's reference fix.
``D`` comes from the first level that yields an accepted candidate:

- **L1, patch reversal:** apply the PR's source patch in reverse on ``H``.
- **L2, code mapping:** for each removed/added group in a hunk, find the added text in the file
  on ``H`` (exact, then with indentation normalized); if it occurs exactly once, put the removed
  text back, reindented. File additions or deletions, pure additions or deletions, and
  import-only groups put the PR outside L2.
- **L3, agent reconstruction:** a pluggable ``Reconstructor`` edits a copy of ``H``, given all
  earlier feedback (up to four attempts).

The checks each candidate must pass, and where this port differs from the released code, are in
plan.md Phase 5.
"""

import ast
import hashlib
import json
import logging
import re
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Callable
from dataclasses import dataclass, field
from fnmatch import fnmatch
from glob import escape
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
"""Runs per lifecycle state; the released code's default and minimum."""

PROTECTED_PATTERNS = (".git/**", ".github/**", "**/.DS_Store", "**/__pycache__/**")
"""The released code's protected paths, without ``paper/``, ``handoff/``, ``benchmark*/`` and
``evaluation*/``, which are its own repo's layout."""
DEPENDENCY_MANIFESTS = frozenset(
    {"Cargo.toml", "go.mod", "package.json", "pom.xml", "pyproject.toml", "requirements.txt", "setup.cfg", "setup.py"}
)
DOC_SUFFIXES = (".md", ".rst", ".adoc")
"""Docs the released ``case_from_commit`` leaves out of the source change."""
LOCKFILE_NAMES = frozenset(
    {"Cargo.lock", "Pipfile.lock", "package-lock.json", "pnpm-lock.yaml", "poetry.lock", "uv.lock", "yarn.lock"}
)

SYMBOL_PATTERNS = (
    re.compile(r"\b(?:async\s+def|def|class)\s+([A-Za-z_][A-Za-z0-9_]*)"),
    re.compile(r"\b(?:function|class|interface|enum)\s+([A-Za-z_$][A-Za-z0-9_$]*)"),
    re.compile(
        r"\b(?:public|private|protected|static|final|synchronized|abstract|\s)+"
        r"[A-Za-z_$][A-Za-z0-9_$<>, ?\[\]]*\s+([A-Za-z_$][A-Za-z0-9_$]*)\s*\("
    ),
    re.compile(r"\bfunc\s+(?:\([^)]*\)\s*)?([A-Za-z_][A-Za-z0-9_]*)\s*\("),
    re.compile(r"\bfn\s+([A-Za-z_][A-Za-z0-9_]*)\s*\("),
)
"""Symbol definitions in changed lines, from the released ``fidelity.py``."""

_CHANGE2TASK_TEST_PATTERNS = (
    re.compile(r"(?:^|/)(?:tests?|specs?|__tests__)(?:/|_|\.|$)"),
    re.compile(r"(?:_|\.)(?:test|spec)\.[^/]+$"),
)
_HUNK_HEADER = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@[ ]?(.*)")
_GIT_IDENTITY = ["-c", "user.name=pr-datasets", "-c", "user.email=pr-datasets@localhost", "-c", "commit.gpgsign=false"]


# --- Unified diff parsing (the parts of ``unidiff`` the released code uses) ---------------------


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


def is_change2task_test_file(path: str) -> bool:
    """The released code's test-file rule (``diff_parser.is_test_file``)."""
    lowered = path.replace("\\", "/").lower()
    return any(p.search(lowered) for p in _CHANGE2TASK_TEST_PATTERNS)


# --- Fidelity (ported from ``workflow/fidelity.py``) ---------------------------------------------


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
    """Count files, hunks, changed lines and symbols, as the released ``profile_patch`` does."""
    files = parse_patch(patch)
    symbols: set[str] = set()
    for file in files:
        for hunk in file.hunks:
            header = hunk.section.strip()
            if header and (prefix := header.split("(", 1)[0].split()):
                tail = prefix[-1].strip(":")
                if re.match(r"^[A-Za-z_$][A-Za-z0-9_.$:-]*$", tail):
                    symbols.add(tail)
            for line in hunk.lines:
                if line.kind in ("+", "-"):
                    for pattern in SYMBOL_PATTERNS:
                        symbols.update(pattern.findall(line.value))
    return ChangeProfile(
        files=len({f.path for f in files}),
        hunks=sum(len(f.hunks) for f in files),
        changed_lines=sum(f.added + f.removed for f in files),
        symbols=len(symbols),
        target_checks=target_checks,
        regression_checks=regression_checks,
        symbol_names=sorted(symbols),
    )


def _similarity(left: int, right: int) -> float:
    if left == 0 and right == 0:
        return 1.0
    if left == 0 or right == 0:
        return 0.0
    return min(left, right) / max(left, right)


def _directional_ratio(left: int, right: int) -> float | None:
    if left == 0 and right == 0:
        return 1.0
    if left == 0:
        return None
    return right / left


def compare_profiles(source: ChangeProfile, restoration: ChangeProfile) -> FidelityReport:
    """The published weights and gates, comparing the PR's source patch with the restoration patch."""
    components = {name: _similarity(getattr(source, name), getattr(restoration, name)) for name in FIDELITY_WEIGHTS}
    weighted = sum(components[name] * weight for name, weight in FIDELITY_WEIGHTS.items())
    ratios = {name: _directional_ratio(getattr(source, name), getattr(restoration, name)) for name in FIDELITY_WEIGHTS}
    tags = []
    if weighted < MIN_FIDELITY:
        tags.append("aggregate_fidelity_below_0.65")
    for name, tag in (("files", "file"), ("hunks", "hunk"), ("changed_lines", "line")):
        ratio = ratios[name]
        if ratio is None or ratio < MIN_SCOPE:
            tags.append(f"{tag}_scope_below_0.50")
    line_scale = ratios["changed_lines"]
    if line_scale is None or line_scale > MAX_LINE_SCALE:
        tags.append("line_scale_above_2.50")
    regression = ratios["regression_checks"]
    if regression is None or regression < MIN_REGRESSION_RATIO:
        tags.append("insufficient_regression_surface")
    return FidelityReport(weighted_score=weighted, components=components, directional_ratios=ratios, failure_tags=tags)


def size_problems(source: ChangeProfile, restoration: ChangeProfile) -> list[str]:
    """The gates that don't need test runs, checked before building images."""
    checks = ("file_scope", "hunk_scope", "line_scope", "line_scale")
    report = compare_profiles(source, restoration.model_copy(update={"regression_checks": source.regression_checks}))
    return [tag for tag in report.failure_tags if tag.startswith(checks)]


# --- Scope (ported from ``workflow/adapters.py``, construction phase) ---------------------------


def forbidden_paths(changed: list[str], allowed: list[str]) -> list[str]:
    """Changed paths a task patch may not touch, or that fall outside ``allowed`` globs."""
    bad = []
    for path in sorted({str(PurePosixPath(p.replace("\\", "/"))) for p in changed}):
        relative = PurePosixPath(path)
        name = relative.name
        if (
            not name
            or relative.is_absolute()
            or ".." in relative.parts
            or ".git" in relative.parts
            or any(fnmatch(path, p) or relative.match(p) for p in PROTECTED_PATTERNS)
            or name in LOCKFILE_NAMES
            or name in DEPENDENCY_MANIFESTS
            or is_change2task_test_file(path)
            or is_test_path(path)
            or not any(path == a or fnmatch(path, a) for a in allowed)
        ):
            bad.append(path)
    return bad


# --- L1 and L2 (ported from ``construction/generation.py``) --------------------------------------


@dataclass(frozen=True)
class EditGroup:
    path: str
    before: str
    """Text the PR added: what to find on the modern base."""
    after: str
    """Text the PR removed: what to put back."""
    section: str


def eligible_groups(source_patch: str) -> tuple[list[EditGroup], str]:
    """L2's edit groups, or an error saying why the patch is outside L2."""
    groups: list[EditGroup] = []
    for file in parse_patch(source_patch):
        if is_change2task_test_file(file.path):
            continue
        if file.is_added_file or file.is_removed_file:
            return [], "pure file additions/deletions are outside Level 2"
        for hunk in file.hunks:
            removed: list[str] = []
            added: list[str] = []
            for line in hunk.lines:
                if line.kind == "-":
                    removed.append(line.value)
                elif line.kind == "+":
                    added.append(line.value)
                elif error := _flush_group(groups, file.path, hunk.section, removed, added):
                    return [], error
            if error := _flush_group(groups, file.path, hunk.section, removed, added):
                return [], error
    return groups, ""


def _flush_group(groups: list[EditGroup], path: str, section: str, removed: list[str], added: list[str]) -> str | None:
    if not removed and not added:
        return None
    if not removed or not added:
        return "pure additions/deletions are outside Level 2"
    if _import_only([*removed, *added]):
        return "import-only edit groups are outside Level 2"
    groups.append(EditGroup(path=path, before="".join(added), after="".join(removed), section=section))
    removed.clear()
    added.clear()
    return None


def _import_only(lines: list[str]) -> bool:
    meaningful = [line.strip() for line in lines if line.strip()]
    return bool(meaningful) and all(
        line.startswith(("import ", "from ", "using ", "#include "))
        or line in {"(", ")"}
        or line.endswith((",", "(", ")"))
        for line in meaningful
    )


def resolve_path(root: Path, source_path: str) -> Path | None:
    """The file at ``source_path``, or the one file with that name under a same-named parent if it moved."""
    source = Path(source_path)
    if source.is_absolute() or ".." in source.parts or not source.name:
        return None
    root = root.resolve()
    exact = root / source
    if exact.is_file():
        return exact if exact.resolve() == exact else None
    parent = source.parent
    candidates = [
        c
        for c in root.rglob(escape(source.name))
        if c.is_file()
        and c.resolve() == c
        and (str(c.relative_to(root).parent).endswith(str(parent)) or c.parent.name == parent.name)
    ]
    return candidates[0] if len(candidates) == 1 else None


def replace_unique(source: str, before: str, after: str) -> str | None:
    """Replace the one occurrence of ``before`` (exact, then indentation-normalized) with ``after``."""
    exact = [m.start() for m in re.finditer(re.escape(before), source)]
    if len(exact) == 1:
        return source[: exact[0]] + after + source[exact[0] + len(before) :]
    normalized = _normalized_occurrences(source, before)
    if len(normalized) != 1:
        return None
    start, end, target_indent, source_indent = normalized[0]
    replacement = []
    for line in after.splitlines(keepends=True):
        if line.strip():
            body = line[source_indent:] if len(line) >= source_indent else line.lstrip()
            replacement.append(" " * target_indent + body)
        else:
            replacement.append(line)
    return source[:start] + "".join(replacement) + source[end:]


def _normalized_occurrences(source: str, before: str) -> list[tuple[int, int, int, int]]:
    source_lines = source.splitlines(keepends=True)
    before_lines = before.splitlines(keepends=True)
    if not before_lines:
        return []
    source_indent = min((len(x) - len(x.lstrip(" ")) for x in before_lines if x.strip()), default=0)
    needle = [x[source_indent:].rstrip("\r\n") if x.strip() else x.rstrip("\r\n") for x in before_lines]
    offsets: list[int] = []
    total = 0
    for line in source_lines:
        offsets.append(total)
        total += len(line)
    matches = []
    for index in range(len(source_lines) - len(needle) + 1):
        window = source_lines[index : index + len(needle)]
        target_indent = min((len(x) - len(x.lstrip(" ")) for x in window if x.strip()), default=0)
        normalized = [x[target_indent:].rstrip("\r\n") if x.strip() else x.rstrip("\r\n") for x in window]
        if normalized == needle:
            start = offsets[index]
            end = offsets[index + len(needle)] if index + len(needle) < len(offsets) else total
            matches.append((start, end, target_indent, source_indent))
    return matches


def patch_reversal(repo: Path, source_patch: str) -> str | None:
    """L1 on the working tree of git repo ``repo``; returns why it failed, or None."""
    for args in (["--check"], []):
        done = subprocess.run(
            ["git", "-C", str(repo), "apply", "--reverse", *args, "-"],
            input=source_patch,
            capture_output=True,
            text=True,
        )
        if done.returncode != 0:
            return done.stderr.strip() or "reverse application failed"
    return None


def code_mapping(repo: Path, source_patch: str) -> str | None:
    """L2 on the working tree of git repo ``repo``; returns why it failed, or None."""
    groups, error = eligible_groups(source_patch)
    if error:
        return error
    if not groups:
        return "no eligible paired source edit group"
    contents: dict[Path, str] = {}
    for group in groups:
        resolved = resolve_path(repo, group.path)
        if resolved is None:
            return f"modern file unresolved or ambiguous: {group.path}"
        content = contents.get(resolved)
        if content is None:
            content = resolved.read_text(encoding="utf-8", errors="replace")
        replaced = replace_unique(content, group.before, group.after)
        if replaced is None:
            rel = resolved.relative_to(repo.resolve())
            return f"historical post-change block is missing or ambiguous in {rel} ({group.section})"
        contents[resolved] = replaced
    for path, content in contents.items():
        path.write_text(content, encoding="utf-8")
        if path.suffix == ".py":
            try:
                ast.parse(content, filename=str(path))
            except SyntaxError as exc:
                return f"Python reparse failed for {path.name}: {exc}"
    return None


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
        # As the released ``case_from_commit``: there is nothing to undo on a base without the PR.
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
    # The released ``case_from_commit`` leaves docs out of the change to undo.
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
        # As the released code does: a change that touches these can never be undone within scope.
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
    """``git diff --check`` and reparsing changed Python, JSON and TOML files (the released qualification gate)."""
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
    failure; ``error`` (including import failures) doesn't count, as in the released lifecycle.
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
    ``pre`` (compared with ``ast``, as the released ``history._discover`` does)."""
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
