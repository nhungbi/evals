"""Problem statements for PRs with no linked issue, and a leak check for them.

The generator prompt is adapted from SWE-rebench V2's (Appendix A.3.4): it keeps the goal line and the
rules (no file names, symbols, code or ``changed X to Y`` statements), and drops the Root Cause and
Risk & Validation sections (they point at the fix), the style constraints and the REPO input. Cases
with a generated statement are for training only.

The leak check is deterministic: it flags a statement that names a changed file, a private name
the patch defines, or a line of the patch's added code. SWE-rebench V2 measured 23.0% of its
generated statements leaking some detail (12 of 509 explicitly), using an LLM judge with a
human-written reference statement, which strands PRs don't have.
"""

import re

from pydantic import BaseModel
from strands import Agent
from strands.models.model import Model

from .environment import patch_paths
from .quality import Interface

GENERATOR_PROMPT = """\
You are a senior engineer writing a problem statement for a change, as an issue would describe it.

Goal: a problem statement that explains the problem and what correctness requires, without
revealing details unique to this patch.

You receive a code patch and the pull request's original description. Use them only to work out
the problem and the behavior a correct fix must have. Do not describe the implementation.

Rules:
- Do not mention file names, symbols, line numbers, commit hashes or code snippets.
- Do not describe algorithms, control flow or data structures.
- Avoid code-level "changed X to Y" statements.
- High-level component names are allowed.
- If the intent is unclear, state a brief assumption.

Format:
- Title: one line.
- Problem: 2-3 sentences.
- Expected behavior: up to 5 bullets.

Return only the problem statement.
"""

MIN_CODE_LINE = 25
"""Added lines shorter than this are too generic to count as leaked code."""


class StatementLeak(BaseModel):
    kind: str
    text: str


def generate_statement(title: str, description: str, source_patch: str, model: Model | str) -> str:
    agent = Agent(model=model, system_prompt=GENERATOR_PROMPT, callback_handler=None)
    prompt = (
        f"<title>\n{title}\n</title>\n\n<description>\n{description}\n</description>\n\n"
        f"<patch>\n{source_patch}\n</patch>"
    )
    return str(agent(prompt)).strip()


def find_leaks(statement: str, source_patch: str, interfaces: list[Interface]) -> list[StatementLeak]:
    """Changed file names, private names the patch defines, and added code lines that appear in ``statement``.

    Each leak is listed once.
    """
    found = []
    for path in patch_paths(source_patch):
        filename = path.rsplit("/", 1)[-1]
        if re.search(rf"(?<![\w.-]){re.escape(filename)}(?!\w)", statement):
            found.append(("file", filename))
    # Only names that are private themselves: a public method of a private class is often a plain word ("load").
    for name in sorted({i.name for i in interfaces if i.name.startswith("_") and not i.name.startswith("__")}):
        if re.search(rf"\b{re.escape(name)}\b", statement):
            found.append(("private_name", name))
    for line in source_patch.splitlines():
        code = line[1:].strip()
        if line.startswith("+") and not line.startswith("+++") and len(code) >= MIN_CODE_LINE and code in statement:
            found.append(("code", code))
    return [StatementLeak(kind=kind, text=text) for kind, text in dict.fromkeys(found)]
