"""Deterministic quality checks for fix cases: interface hints and SWE-rebench V2's B2/B3 tags.

- **B2 (implicit naming):** a test calls a name the PR adds or changes, and the problem statement
  never mentions it. A public name becomes an interface hint for the agent; a private name means
  the test checks an implementation detail, so the case stays out of the test set.
- **B3 (external dependency):** the statement links to something the agent can't open, such as a
  URL or another issue, which the code-host denylist blocks anyway.
- **port:** the statement describes a change already made in another SDK (a ``[PORT]`` issue), so
  the other SDK's code is the answer. Not one of SWE-rebench V2's tags.
- **leftover-hint:** a Change2Task task state still mentions what was undone (in docs, the
  changelog or other code), so the agent can read the answer off the tree.

B1 (unrelated regression tests fail a correct fix) needs agent runs, so it is not set here.
"""

import ast
import re
import subprocess
from collections.abc import Callable
from pathlib import Path

from pydantic import BaseModel

B2 = "B2"
B2_PRIVATE = "B2-private"
B3 = "B3"
PORT = "port"
LEFTOVER_HINT = "leftover-hint"

HINT_SUFFIXES = frozenset({".py", ".pyi", ".md", ".rst", ".txt", ".toml", ".yaml", ".yml", ".json", ".cfg", ".ini"})
_MAX_HINT_FILE = 1_000_000
_MIN_HINT_NAME = 4

_IDENTIFIER = re.compile(r"\b[A-Za-z_][A-Za-z0-9_]*\b")
_URL = re.compile(r"https?://\S+")
_ISSUE_REF = re.compile(r"(?<![\w#&/])#\d+\b|\b[\w.-]+/[\w.-]+#\d+\b")
_PORT = re.compile(r"\[PORT\]|\b(TS|TypeScript)\s*(→|->|to)\s*(Py|Python)\b", re.IGNORECASE)
"""A ``[PORT]`` issue or a TS→Py statement; "port of/from" alone is network-port wording too often."""


class Interface(BaseModel):
    """A function, method or class the PR adds, or whose signature it changes."""

    kind: str
    qualname: str
    path: str
    signature: str

    @property
    def name(self) -> str:
        return self.qualname.rsplit(".", 1)[-1]

    @property
    def public(self) -> bool:
        """No directory, module or name part starts with ``_``; ``__init__`` and other dunder names don't count."""
        parts = [*self.path.removesuffix(".py").split("/"), *self.qualname.split(".")]
        return not any(p.startswith("_") and not (p.startswith("__") and p.endswith("__")) for p in parts)


def changed_interfaces(
    clone: Path, start_sha: str, end_sha: str, paths: list[str], new_only: bool = False
) -> list[Interface]:
    """Definitions in ``paths`` that are new at ``end_sha``, or whose parameters or bases changed since ``start_sha``.

    A new definition keeps its full signature. A changed one gets only its parameter names: a new default
    value or return type would give the fix away (SWE-rebench V2 A.3.7 counts only changed arguments). With
    ``new_only``, only definitions that don't exist at ``start_sha``.
    """
    return _changed(lambda p: _show(clone, start_sha, p), lambda p: _show(clone, end_sha, p), paths, new_only)


def tree_interfaces(before: Path, after: Path, paths: list[str], new_only: bool = False) -> list[Interface]:
    """``changed_interfaces`` between two checked-out trees, e.g. a Change2Task task state and its modern base."""

    def read(tree: Path) -> Callable[[str], str | None]:
        return lambda p: (tree / p).read_text() if (tree / p).is_file() else None

    return _changed(read(before), read(after), paths, new_only)


def _changed(
    read_before: Callable[[str], str | None], read_after: Callable[[str], str | None], paths: list[str], new_only: bool
) -> list[Interface]:
    found = []
    for path in paths:
        if not path.endswith(".py"):
            continue
        before = _definitions(read_before(path))
        after = _definitions(read_after(path))
        for qualname, (kind, signature, shape) in after.items():
            if qualname not in before:
                found.append(Interface(kind=kind, qualname=qualname, path=path, signature=signature))
            elif not new_only and before[qualname][2] != shape:
                found.append(Interface(kind=kind, qualname=qualname, path=path, signature=shape))
    return found


def names_in_added_lines(patch: str) -> set[str]:
    added = (line[1:] for line in patch.splitlines() if line.startswith("+") and not line.startswith("+++"))
    return {name for line in added for name in _IDENTIFIER.findall(line)}


def tag_case(statement: str, test_patch: str, interfaces: list[Interface]) -> tuple[list[str], list[Interface]]:
    """Return (tags, interfaces to hint): tests' unstated names, external links, and port statements."""
    added = "\n".join(
        line[1:] for line in test_patch.splitlines() if line.startswith("+") and not line.startswith("+++")
    )
    used = names_in_added_lines(test_patch)
    stated = set(_IDENTIFIER.findall(statement))
    unstated = [i for i in interfaces if _called(i, added, used) and _called_name(i) not in stated]
    tags = []
    if unstated:
        tags.append(B2)
    if any(not i.public for i in unstated):
        tags.append(B2_PRIVATE)
    if _URL.search(statement) or _ISSUE_REF.search(statement):
        tags.append(B3)
    if _PORT.search(statement):
        tags.append(PORT)
    return tags, [i for i in unstated if i.public]


def _called_name(interface: Interface) -> str:
    """The name a test writes to use it: the class for a constructor."""
    parts = interface.qualname.split(".")
    return parts[-2] if interface.name == "__init__" and len(parts) > 1 else interface.name


def _called(interface: Interface, added: str, used: set[str]) -> bool:
    """Whether the tests' added lines use it: a method as ``.name``, a constructor as ``Class(``."""
    name = _called_name(interface)
    if interface.name == "__init__":
        return re.search(rf"\b{re.escape(name)}\(", added) is not None
    if interface.kind == "Method":
        return re.search(rf"\.{re.escape(name)}\b", added) is not None
    return name in used


class LeftoverHint(BaseModel):
    """A line in the task state that mentions something the task undid."""

    path: str
    line: int
    term: str
    text: str


def leftover_terms(added: list[Interface], pr: int) -> dict[str, re.Pattern[str]]:
    """What to look for: names the PR added, and references to the PR itself (as in a changelog entry).

    Names shorter than four characters and dunder names are left out as too common (Kiro's cut-off).
    """
    terms = {
        i.name: re.compile(rf"\b{re.escape(i.name)}\b")
        for i in added
        if len(i.name) >= _MIN_HINT_NAME and not i.name.startswith("__")
    }
    terms[f"#{pr}"] = re.compile(rf"(?<![\w&])#{pr}\b|/pull/{pr}\b")
    return terms


def find_leftover_hints(tree: Path, terms: dict[str, re.Pattern[str]], limit: int = 50) -> list[LeftoverHint]:
    """Lines in text files under ``tree`` that match a term (Change2Task's leftover-hint check)."""
    hints: list[LeftoverHint] = []
    for path in sorted(tree.rglob("*")):
        if not _hint_file(path, tree):
            continue
        try:
            text = path.read_text()
        except (UnicodeDecodeError, OSError):
            continue
        for number, line in enumerate(text.splitlines(), start=1):
            for term, pattern in terms.items():
                if pattern.search(line):
                    rel = path.relative_to(tree).as_posix()
                    hints.append(LeftoverHint(path=rel, line=number, term=term, text=line.strip()[:200]))
                    if len(hints) >= limit:
                        return hints
    return hints


def _hint_file(path: Path, tree: Path) -> bool:
    if not path.is_file() or ".git" in path.relative_to(tree).parts:
        return False
    named = path.name.upper().startswith(("CHANGELOG", "CHANGES", "README", "HISTORY"))
    return (named or path.suffix in HINT_SUFFIXES) and path.stat().st_size <= _MAX_HINT_FILE


def interface_hint(interfaces: list[Interface]) -> str | None:
    """SWE-Bench Pro style interface block: what the tests call, not where the fix goes."""
    if not interfaces:
        return None
    blocks = [f"Type: {i.kind}\nName: {i.qualname}\nPath: {i.path}\nSignature: {i.signature}" for i in interfaces]
    return "\n\n".join(blocks)


def _definitions(source: str | None) -> dict[str, tuple[str, str, str]]:
    """Map module-level and class-level definitions to (kind, signature, shape).

    The shape is the signature without defaults, annotations or return type: what a changed definition
    is compared and hinted by.
    """
    if source is None:
        return {}
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return {}
    found: dict[str, tuple[str, str, str]] = {}

    def visit(nodes: list[ast.stmt], prefix: str, in_class: bool) -> None:
        for node in nodes:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                kind = "Method" if in_class else "Function"
                signature = f"{node.name}({ast.unparse(node.args)})" + _returns(node)
                found[prefix + node.name] = (kind, signature, f"{node.name}({_parameter_names(node.args)})")
            elif isinstance(node, ast.ClassDef):
                bases = ", ".join(ast.unparse(b) for b in node.bases)
                signature = f"class {node.name}({bases})" if bases else f"class {node.name}"
                found[prefix + node.name] = ("Class", signature, signature)
                visit(node.body, f"{prefix}{node.name}.", in_class=True)

    visit(tree.body, "", in_class=False)
    return found


def _parameter_names(args: ast.arguments) -> str:
    """``a, b, /, c, *rest, d, **kw``: names and markers only."""
    names = [a.arg for a in args.posonlyargs]
    if args.posonlyargs:
        names.append("/")
    names += [a.arg for a in args.args]
    if args.vararg:
        names.append(f"*{args.vararg.arg}")
    elif args.kwonlyargs:
        names.append("*")
    names += [a.arg for a in args.kwonlyargs]
    if args.kwarg:
        names.append(f"**{args.kwarg.arg}")
    return ", ".join(names)


def _returns(node: ast.FunctionDef | ast.AsyncFunctionDef) -> str:
    return f" -> {ast.unparse(node.returns)}" if node.returns else ""


def _show(clone: Path, sha: str, path: str) -> str | None:
    result = subprocess.run(["git", "-C", str(clone), "show", f"{sha}:{path}"], capture_output=True, text=True)
    return result.stdout if result.returncode == 0 else None
