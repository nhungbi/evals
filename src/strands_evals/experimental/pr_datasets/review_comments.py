"""Review comments for task types 2 and 3: split PRs into review rounds, then screen, label and link comments.

Follows FineCR (arXiv 2612.01019), which publishes its method and criteria but no code:

- **Rounds (FineCR 3.2):** a round is one or more consecutive commits plus the feedback on them,
  and ends when the author pushes again. Feedback is a review body, an inline comment or a
  discussion comment. Each is placed on the commit it was made on (GitHub's commit for reviews,
  the original commit for inline comments), even if it was later force-pushed out of the PR. A
  discussion comment goes on the newest head seen before it. Commit times stand in for push
  times. Rounds whose diff is over 1,000 lines are skipped.
- **Eligible (FineCR EC2):** the PR author's own comments are replies, not review, and are
  dropped. Other bots are dropped. Strandly's comments are kept and tagged, per the plan.
- **Screener (FineCR EC1, Martian's skip list):** an LLM decides whether the comment asks for or
  implies a change. An ``Uncertain`` answer counts as not actionable, as in FineCR. A comment that
  only asks for something done to the pull request (rebasing, editing its description) is not
  actionable (Kiro's rule); review and address cases leave out such parts of other comments.
- **Criterion labeler (FineCR 3.4, Table 2):** one of the 14 criteria, or none, plus a defect flag
  for the defects-only score (LangChain's subset, plan row 13). FineCR drops a comment that fits
  none; it is kept here with no criterion (Kiro's change): on evals #687 round 0, three of nine
  human requests (remove an example, shorten a docstring) fit none.
- **Linker (FineCR 3.5):** candidates are the PR's later commits that change one of the PR's files
  (FineCR takes every later commit), or an inline comment's own file; an inline comment's file
  shows whole (FineCR shows only that one, which can't show a requested test or a fix "elsewhere
  in the code"), and other files' diffs are cut to 150 lines. The LLM answers resolved,
  partially resolved or not resolved, and which candidates did it, from evidence in the diff
  rather than topic overlap.
- **Compliance check (plan, Martian's planned checks; Kiro's measures):** for acted-on Strandly
  comments, the lines the fix changed, the share of the fix's added lines still there at the
  merge and on today's main (a low share hints at a revert), and acted-on rates by Strandly's
  severity label.

Each LLM step is a ``strands.decisions`` ``DecisionModel``, like the fix-case judges.
"""

import asyncio
import logging
import re
import subprocess
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field
from strands.decisions import DecisionModel, Question, Uncertain

from ..._async import run_async
from .environment import commit_date, ensure_clone, ensure_commit, pre_merge_sha
from .records import Author, AuthorType, PullRequestRecord

logger = logging.getLogger(__name__)

MAX_ROUND_DIFF_LINES = 1000
MAX_GENERAL_FILE_DIFF_LINES = 150
MAX_CANDIDATES = 7
"""Linker candidates per comment: with the status question, 8 questions, the Decisions API's cap."""
MAX_STATE_CHARS = 60_000
MAX_CONCURRENT_CALLS = 8
LABEL_ATTEMPTS = 3
"""FineCR's screener retries a failed call up to three times in total."""
KEPT_LINE_MIN_CHARS = 8

CommentKind = Literal["inline", "review", "discussion"]
LinkStatus = Literal["resolved", "partially resolved", "not resolved"]

CRITERIA: dict[str, tuple[str, str, str]] = {
    "Design focus": (
        "Design & Architecture",
        "The comment concerns the overall design of the change and how it fits into the system, "
        "not only line-level details.",
        "Does the comment raise/evaluate the overall design or system fit (not only line-level mechanics)?",
    ),
    "Functionality & requirements": (
        "Correctness & Behavior",
        "The comment checks that the change does what the developer intends and meets its requirements.",
        "Does the comment verify that the change implements the intended behavior/requirements?",
    ),
    "Edge cases & failure scenarios": (
        "Correctness & Behavior",
        "The comment points to edge cases such as unusual inputs, error scenarios or concurrency "
        "problems that the change must handle.",
        "If the comment is about behavior/correctness, does it mention edge cases, error scenarios, "
        "or concurrency hazards?",
    ),
    "Complexity as understandability risk": (
        "Readability, Maintainability & Standards",
        "The comment says that the code is too complex to be understood quickly by readers, which "
        "makes bugs more likely.",
        "If the comment critiques complexity, does it frame complexity in terms of understandability and bug risk?",
    ),
    "Avoid over-engineering": (
        "Readability, Maintainability & Standards",
        "The comment asks the developer to solve the current problem instead of adding speculative "
        "generality for the future.",
        "Does the comment push back on speculative future-proofing in favor of solving current requirements?",
    ),
    "Naming clarity": (
        "Readability, Maintainability & Standards",
        "The comment asks for names that communicate the purpose of an item while staying easy to read.",
        "If the comment is about naming, does it push toward names that communicate purpose without "
        "harming readability?",
    ),
    'Comments explain "why"': (
        "Readability, Maintainability & Standards",
        "The comment asks for code comments that explain the intent or reasoning behind the code, "
        "not what the code does.",
        "If the comment is about code comments, does it encourage comments that explain "
        "intent/reasoning rather than restating code?",
    ),
    "Coding standards / style guide grounded": (
        "Readability, Maintainability & Standards",
        "The comment asks the code to follow an agreed style guide or coding standard rather than personal taste.",
        "If the comment is about style/standards, is it grounded in an agreed standard (style "
        "guide/coding standard) rather than taste?",
    ),
    "Documentation requested/updated when needed": (
        "Readability, Maintainability & Standards",
        "The comment asks for documentation to be added or updated when the change affects how the "
        "code is used, built, tested or released.",
        "If the change affects usage/build/test/release, does the comment ensure documentation is "
        "updated (or request it)?",
    ),
    "Ask for appropriate tests": (
        "Testing & Verification",
        "The comment asks for unit, integration or end-to-end tests that suit the change.",
        "Does the comment request unit/integration/e2e tests when appropriate?",
    ),
    "Test validity (not just presence)": (
        "Testing & Verification",
        "The comment checks that the tests are meaningful and really verify the behavior, not only that tests exist.",
        "If the comment discusses tests, does it check that tests are meaningful/valid (not superficial)?",
    ),
    "Performance & efficiency awareness": (
        "Risk & Non-Functional",
        "The comment points to performance bottlenecks or inefficiencies and asks for an improvement "
        "or a justification.",
        "If the comment concerns performance, does it surface bottlenecks/inefficiencies and ask for "
        "appropriate improvements/justification?",
    ),
    "Error handling & logging": (
        "Risk & Non-Functional",
        "The comment asks for proper error handling or logging so that problems can be debugged.",
        "If the comment concerns reliability, does it address error handling/logging for debuggability?",
    ),
    "Dependencies & reuse": (
        "Risk & Non-Functional",
        "The comment concerns the reuse of existing libraries or components and the management of dependencies.",
        "If the comment concerns dependencies, does it address reuse and dependency management "
        "quality (up-to-date, secure, maintained)?",
    ),
}
"""FineCR's Table 2: criterion -> (category, definition, reviewer question)."""

NO_CRITERION = "none of these"

_SEVERITY = re.compile(r"^\W*\*\*\s*(\w+)\s*(?:\((\w+)[^)]*\))?[^*\n]*\*\*\s*(?:\((\w+)[^)]*\))?")
"""Strandly's bold opener: ``**Important**``, ``**Issue (Important)**``, ``**Issue** (Suggestion, API)`` or
``🟡 **Important: ...**``; a level in parentheses wins over the bold word."""
SEVERITIES = ("critical", "important", "suggestion", "nit", "question")
_FIX_REPORT = re.compile(
    r"\s*(?:Checked in\b|(?:@[\w-]+[\s,]+)*(?:(?:good catch|confirmed)[.,!]?\s+(?:and\s+)?)?"
    r"(?:this is\s+|it's\s+|mostly\s+)?(?:fixed|addressed|done|resolved|removed|added|applied|reverted|updated|pushed)"
    r"\b(?:[^.\n]{0,40}?\s(?:in|at))?\s+`?[0-9a-f]{7,40}\b)",
    re.IGNORECASE,
)
"""Strandly reporting a fix it pushed: ``Fixed in abc1234``, ``@dev Done in ...``, ``This is fixed at ...``,
``Pushed `abc1234```, ``Added the row in ...``, or the older ``Checked in ...``."""


class Feedback(BaseModel):
    """One review body, inline comment or discussion comment, placed on the commit the reviewer saw.

    Attributes:
        anchor_sha: The commit the comment is placed on (see the module docstring).
        thread: Earlier comments in the same inline thread, oldest first, as ``login: body``.
        severity: Strandly's own label (``important``, ``suggestion`` and so on), if it gave one.
    """

    id: str
    kind: CommentKind
    author: Author
    body: str
    created_at: datetime
    anchor_sha: str
    path: str | None = None
    line: int | None = None
    diff_hunk: str | None = None
    thread_id: str | None = None
    reply_to_id: str | None = None
    thread: list[str] = Field(default_factory=list)
    thread_resolved: bool | None = None
    thread_outdated: bool | None = None
    severity: str | None = None


class Link(BaseModel):
    """The linker's candidates for one comment, chosen by rule, and its answer.

    Attributes:
        status: The linker's answer; None until it is asked (``review-labels`` without ``--model``).
        candidates_cut: True when more than ``MAX_CANDIDATES`` commits qualified and the newest were left out.
    """

    status: LinkStatus | None = None
    commits: list[str] = Field(default_factory=list)
    candidates: list[str] = Field(default_factory=list)
    candidates_cut: bool = False

    @property
    def acted_on(self) -> bool:
        return self.status in ("resolved", "partially resolved") and bool(self.commits)


class Compliance(BaseModel):
    """Kiro's measures for the plan's compliance check on one acted-on Strandly comment."""

    fix_lines: int
    kept_at_merge: float | None = None
    """Share of the fix's added lines (8+ characters) still in the file at the merge commit."""
    kept_on_main: float | None = None
    """The same share on the default branch head when labeled."""


class LabeledComment(BaseModel):
    feedback: Feedback
    actionable: bool | None = None
    criterion: str | None = None
    category: str | None = None
    defect: bool | None = None
    link: Link | None = None
    compliance: Compliance | None = None
    dropped: str | None = None
    """Why the comment is not kept, or None if it is."""

    @property
    def kept(self) -> bool:
        return self.dropped is None


class ReviewRound(BaseModel):
    """Attributes:
    head_sha: The newest commit of the round: the code its reviewers saw.
    head_in_pr: False when the head was force-pushed out of the PR's final commits.
    commits: The round's commits, oldest first.
    later_commits: States after the round, oldest first: candidates for resolving its comments.
        Each candidate's change is its diff from the state before it (``step_base``).
    diff_lines: Changed lines from the PR's fork point to ``head_sha``, binary files left out.
    """

    index: int
    head_sha: str
    head_in_pr: bool = True
    commits: list[str]
    later_commits: list[str]
    pr_files: list[str] = Field(default_factory=list)
    """Files the merged PR changes; general comments' step diffs are limited to them."""
    step_bases: dict[str, str] = Field(default_factory=dict)
    """Per candidate whose fork point from main moved, the tree ``step_base`` returns instead of the previous state."""
    comments: list[LabeledComment] = Field(default_factory=list)
    diff_lines: int | None = None
    skipped: str | None = None

    def step_base(self, sha: str) -> str:
        """What candidate ``sha`` is compared with: the state before it, with main's changes merged in
        when ``sha`` sits on a newer main (see ``rebased_base``)."""
        if sha in self.step_bases:
            return self.step_bases[sha]
        states = [self.head_sha, *self.later_commits]
        return states[states.index(sha) - 1]


class ReviewLabels(BaseModel):
    repo: str
    pr: int
    title: str
    author: Author
    merged_at: datetime
    rounds: list[ReviewRound]
    modern_sha: str | None = None

    def acted_on(self) -> list[tuple["ReviewRound", list[LabeledComment]]]:
        """Each used round with its kept comments the linker found acted on: what review and address cases use."""
        found = []
        for round_ in self.rounds:
            kept = [c for c in round_.comments if c.kept and c.link is not None and c.link.acted_on]
            if round_.skipped is None and kept:
                found.append((round_, kept))
        return found


# --- Rounds -----------------------------------------------------------------------------------


def strandly_severity(body: str) -> str | None:
    """The level Strandly's opener names, ``issue`` for an ``**Issue**`` with no level, or None."""
    match = _SEVERITY.match(body)
    if match is None:
        return None
    word, inside, after = (g.lower() if g else None for g in match.groups())
    for level in (inside, after, word):
        if level in SEVERITIES:
            return level
    return "issue" if word == "issue" else None


def feedback_items(record: PullRequestRecord, head_times: dict[str, datetime] | None = None) -> list[Feedback]:
    """Every non-empty review body, inline comment and discussion comment, placed on the commit its author saw.

    A review is placed on its reviewed commit and an inline comment on its original commit, even
    when that commit was later force-pushed out of the PR. A discussion comment has no commit, so it
    goes on the newest head seen before it: a PR commit by its commit time, a force-pushed head by
    ``head_times`` (its commit time, when known), and any head by its first feedback, whichever is
    earliest. A discussion comment older than every head goes on the earliest one.
    """
    items: list[Feedback] = []
    for review in record.reviews:
        if review.body.strip() and review.submitted_at is not None and review.commit_sha:
            items.append(
                Feedback(
                    id=review.id,
                    kind="review",
                    author=review.author,
                    body=review.body,
                    created_at=review.submitted_at,
                    anchor_sha=review.commit_sha,
                    severity=_severity(review.author, review.body),
                )
            )
    for comment in record.review_comments:
        anchor = comment.original_commit_sha or comment.commit_sha
        if not comment.body.strip() or anchor is None:
            continue
        # GitHub points every reply at the thread's first comment, so the thread is everything before it in it.
        thread = [
            f"{other.author.login}: {other.body}"
            for other in sorted(record.review_comments, key=lambda c: c.created_at)
            if other.thread_id == comment.thread_id and other.created_at < comment.created_at
        ]
        items.append(
            Feedback(
                id=comment.id,
                kind="inline",
                author=comment.author,
                body=comment.body,
                created_at=comment.created_at,
                anchor_sha=anchor,
                path=comment.path,
                line=comment.original_line or comment.line,
                diff_hunk=comment.diff_hunk,
                thread_id=comment.thread_id,
                reply_to_id=comment.reply_to_id,
                thread=thread,
                thread_resolved=comment.thread_resolved,
                thread_outdated=comment.thread_outdated,
                severity=_severity(comment.author, comment.body),
            )
        )
    seen: dict[str, datetime] = {**(head_times or {}), **{c.sha: c.committed_at for c in record.commits}}
    for item in items:
        seen[item.anchor_sha] = min(item.created_at, seen.get(item.anchor_sha, item.created_at))
    heads = sorted(seen.items(), key=lambda kv: kv[1])
    for discussion in record.issue_comments:
        before = [sha for sha, when in heads if when <= discussion.created_at] or [sha for sha, _ in heads[:1]]
        if discussion.body.strip() and before:
            items.append(
                Feedback(
                    id=discussion.id,
                    kind="discussion",
                    author=discussion.author,
                    body=discussion.body,
                    created_at=discussion.created_at,
                    anchor_sha=before[-1],
                    severity=_severity(discussion.author, discussion.body),
                )
            )
    return sorted(items, key=lambda f: f.created_at)


def extract_rounds(record: PullRequestRecord, head_times: dict[str, datetime] | None = None) -> list[ReviewRound]:
    """Review rounds, one per commit that got feedback, in order of their first feedback; nothing is screened yet.

    For a head still in the PR, the round's commits run from the previous such head, and the later
    commits are the PR's commits after it. A head that was force-pushed away holds only itself, and
    its later commits are the heads reviewed after it plus the PR's final head: commit times can't
    order rebased commits, but the reviewed heads are ordered by their reviews.
    """
    position = {c.sha: i for i, c in enumerate(record.commits)}
    grouped: dict[str, list[Feedback]] = defaultdict(list)
    for item in feedback_items(record, head_times):
        grouped[item.anchor_sha].append(item)
    ordered = sorted(grouped.items(), key=lambda kv: kv[1][0].created_at)
    final = record.commits[-1].sha if record.commits else record.head_sha
    rounds: list[ReviewRound] = []
    previous = -1
    for number, (head, items) in enumerate(ordered):
        if head in position:
            commits = [c.sha for c in record.commits[previous + 1 : position[head] + 1]] or [head]
            later = [c.sha for c in record.commits[position[head] + 1 :]]
            previous = max(previous, position[head])
        else:
            commits = [head]
            later = list(dict.fromkeys(h for h, _ in ordered[number + 1 :] if h != head))
            if final not in later and final != head:
                later.append(final)
        rounds.append(
            ReviewRound(
                index=number,
                head_sha=head,
                head_in_pr=head in position,
                commits=commits,
                later_commits=later,
                pr_files=record.files,
                comments=[LabeledComment(feedback=f, dropped=_ineligible(f, record)) for f in items],
            )
        )
    return rounds


def measure_rounds(rounds: list[ReviewRound], clone: Path, pre_merge: str) -> None:
    """Set each round's diff size and skip it when over ``MAX_ROUND_DIFF_LINES`` or its head can't be fetched.

    Later states that can't be fetched are dropped from the round's candidates, and each remaining one
    gets the base it is compared with (``rebased_base``).
    """
    for round_ in rounds:
        round_.later_commits = [sha for sha in round_.later_commits if _fetchable(clone, sha)]
        states = [round_.head_sha, *round_.later_commits]
        for before, sha in zip(states, states[1:], strict=False):
            if (rebased := rebased_base(clone, pre_merge, before, sha)) != before:
                round_.step_bases[sha] = rebased
        try:
            ensure_commit(clone, round_.head_sha)
            base = _git(clone, "merge-base", pre_merge, round_.head_sha).strip()
            numstat = _git(clone, "diff", "--numstat", base, round_.head_sha)
        except subprocess.CalledProcessError:
            round_.skipped = "head commit can't be fetched"
            continue
        round_.diff_lines = sum(
            int(added) + int(removed)
            for added, removed, _ in (line.split("\t", 2) for line in numstat.splitlines())
            if added != "-"
        )
        if round_.diff_lines > MAX_ROUND_DIFF_LINES:
            round_.skipped = f"diff over {MAX_ROUND_DIFF_LINES} lines"


def rebased_base(clone: Path, pre_merge: str, base: str, sha: str) -> str:
    """What to diff ``sha`` against so the diff shows only the PR's own change, not main's.

    When ``sha`` forked from a newer main than ``base`` (a merge from main or a rebase in between), this is
    ``base`` with main's changes up to that fork point merged in. If that merge conflicts, it is the PR's own
    newest merge-from-main commit in ``sha`` but not in ``base`` or main (its conflict resolutions are left
    out); with none (a rebase that conflicts), ``base``, with a warning.
    """
    fork = _git(clone, "merge-base", pre_merge, sha).strip()
    if _git(clone, "merge-base", pre_merge, base).strip() == fork:
        return base
    merged = _merge_tree(clone, base, fork)
    if merged is not None:
        return merged
    # Not main's own merges: from a force-pushed ``base``, ``base..sha`` reaches into main's history.
    for merge in _git(clone, "rev-list", "--merges", sha, f"^{base}", f"^{pre_merge}").split():
        if _git(clone, "merge-base", pre_merge, merge).strip() == fork:
            parent = _git(clone, "rev-parse", f"{merge}^1").strip()
            if parent == base:
                return merge
            # A force-pushed step: the PR's own changes between ``base`` and the merge come back as
            # ``parent - base`` in the diff to ``sha`` (base's tree replayed onto the merge).
            replayed = _merge_tree(clone, merge, base, merge_base=parent)
            if replayed is not None:
                return replayed
            logger.warning("base=<%s>, sha=<%s> | the PR's changes before %s are left out", base, sha, merge)
            return merge
    logger.warning("base=<%s>, sha=<%s> | main's changes conflict with the PR; the step diff includes them", base, sha)
    return base


def _merge_tree(clone: Path, ours: str, theirs: str, merge_base: str | None = None) -> str | None:
    """The tree ``git merge-tree --write-tree`` makes, or None on a conflict or any other failure (logged)."""
    extra = [f"--merge-base={merge_base}"] if merge_base else []
    merged = subprocess.run(
        ["git", "-C", str(clone), "merge-tree", "--write-tree", *extra, ours, theirs], capture_output=True, text=True
    )
    if merged.returncode == 0:
        return merged.stdout.split("\n", 1)[0].strip()
    if merged.returncode != 1:  # not a conflict: a missing blob, an old git
        logger.warning("ours=<%s>, theirs=<%s> | merge-tree failed: %s", ours, theirs, merged.stderr.strip()[:300])
    return None


def _ineligible(item: Feedback, record: PullRequestRecord) -> str | None:
    """FineCR EC2, except that Strandly is kept (and tagged by its author type).

    Strandly's own reports of a fix it pushed ("Fixed in abc123") speak for the author's side, which
    EC2 drops, so they are dropped too.
    """
    if item.author.login is not None and item.author.login == record.author.login:
        return "written by the PR author"
    if item.author.type == AuthorType.OTHER_BOT:
        return "written by a bot other than Strandly"
    if item.author.type == AuthorType.STRANDLY and _FIX_REPORT.match(item.body):
        return "Strandly reporting its own fix"
    return None


def _severity(author: Author, body: str) -> str | None:
    return strandly_severity(body) if author.type == AuthorType.STRANDLY else None


# --- LLM steps --------------------------------------------------------------------------------

PR_REQUESTS = (
    "rebasing, merging main in, squashing, choosing the merge strategy, editing the PR title or description, "
    "linking an issue or another PR from the PR, or rerunning CI"
)
"""Requests met on the pull request rather than in the repository's files: no reviewer can see them in the diff and
no patch can meet them (harness-sdk #7323 round 0 asked to rebase with ``git rebase --onto``)."""

SCREEN_QUESTION: Question = {
    "question": (
        "Does this review comment ask for, or clearly imply, a change to the code, tests, documentation "
        "or design? Explicit requests, questions that point to a possible issue, optional or nit "
        "suggestions and GitHub suggestion blocks count. Read the whole comment: if any part of it "
        "requests such a change, answer true, even if it starts with approval. Answer false if it only "
        "approves the change, thanks the developer, reports a status, progress, quota or limit, is a "
        "summary with no concrete finding, is a summary whose every finding repeats another comment in the "
        'round, says "looks good" or "no issues found", or discusses a '
        "topic without implying any change. Answer false too if it only asks for something done to the "
        f"pull request rather than to the repository's files: {PR_REQUESTS}. Also answer false for a "
        "follow-up that only confirms a "
        "fix, acknowledges a clarification, or says a parent comment was wrong, too broad, "
        "pre-existing, already addressed or out of scope, and for a comment that only asks the author to act "
        'on other comments ("address the findings"), unless it raises a new distinct issue.'
    ),
    "choices": "boolean",
}
"""FineCR's EC1 definition and screener rules, plus Martian's skip list (``EXTRACT_BOT_SUGGESTIONS``) and requests
about the pull request itself (``PR_REQUESTS``, Kiro's)."""


def classify_questions(subject: str = "comment") -> dict[str, Question]:
    """FineCR's criterion question and the defect flag, about a review comment or, as ``subject``, about one reviewer
    issue or requirement written from comments, which is judged alone (its comments may raise other concerns)."""
    taxonomy = "\n".join(
        f"- {name} ({category}): {definition} Reviewer question: {question}"
        for name, (category, definition, question) in CRITERIA.items()
    )
    alone = (
        ""
        if subject == "comment"
        else f" Judge the {subject} alone; the comments it comes from may raise other concerns."
    )
    return {
        "criterion": {
            "question": (
                f"Which criterion matches the {subject}'s main request?{alone} Classify by the reviewer's main "
                'intent, not by surface words such as "nit" or "suggest". Compare the two or three '
                f"closest criteria before answering. If the {subject} raises several concerns, pick its "
                f"main one. Pick {NO_CRITERION!r} if none fits.\n{taxonomy}"
            ),
            "choices": [*CRITERIA, NO_CRITERION],
        },
        "defect": {
            "question": (
                f"Does the {subject} point to a real defect that the change introduces, such as wrong "
                "behavior, a crash, data loss or a missing case that breaks something, rather than a "
                "style, naming, documentation, test or design preference?"
            ),
            "choices": "boolean",
        },
    }


def process_question(subject: str) -> Question:
    """Whether one reviewer issue or requirement only asks for something done to the pull request (``PR_REQUESTS``)."""
    return {
        "question": (
            f"Does the {subject} only ask for something done to the pull request rather than to the repository's "
            f"files: {PR_REQUESTS}? Answer false if it asks for any change to code, tests, documentation or other "
            "files, such as a code comment or a test that refers to an issue."
        ),
        "choices": "boolean",
    }


def criterion_of(answer: object) -> str | None:
    """The criterion a labeler answered, or None for none of them or an ``Uncertain`` answer."""
    return answer if isinstance(answer, str) and answer in CRITERIA else None


def link_questions(candidates: list[str]) -> dict[str, Question]:
    questions: dict[str, Question] = {
        "status": {
            "question": (
                "Did the developer's later commits resolve what the review comment asks for? Base the "
                "answer on concrete evidence in the diffs, not on topic overlap. Answer 'not resolved' "
                "when the evidence is unclear."
            ),
            "choices": ["resolved", "partially resolved", "not resolved"],
        }
    }
    for i, sha in enumerate(candidates):
        questions[f"commit_{i}"] = {
            "question": f"Does commit {sha[:12]} contain a change that resolves the comment, fully or in part?",
            "choices": "boolean",
        }
    return questions


async def screen(model: DecisionModel, state: str) -> bool:
    """FineCR's screener; an ``Uncertain`` answer is not actionable."""
    result = await model.ask(state, {"actionable": SCREEN_QUESTION})
    answer = result.answers["actionable"]
    return not isinstance(answer, Uncertain) and bool(answer)


async def classify(model: DecisionModel, state: str) -> tuple[str | None, bool | None]:
    """(criterion, defect); None when the comment fits no criterion or the answer is ``Uncertain``."""
    result = await model.ask(state, classify_questions())
    defect = result.answers["defect"]
    return criterion_of(result.answers["criterion"]), None if isinstance(defect, Uncertain) else bool(defect)


async def link(model: DecisionModel, state: str, candidates: list[str]) -> Link:
    if not candidates:
        return Link(status="not resolved")
    result = await model.ask(state, link_questions(candidates))
    status = result.answers["status"]
    if isinstance(status, Uncertain) or status not in ("resolved", "partially resolved"):
        return Link(status="not resolved", candidates=candidates)
    linked = [sha for i, sha in enumerate(candidates) if result.answers.get(f"commit_{i}") is True]
    return Link(status=status, commits=linked, candidates=candidates)  # type: ignore[arg-type]


# --- Context for the LLM steps ----------------------------------------------------------------


def comment_state(record: PullRequestRecord, round_: ReviewRound, comment: Feedback) -> str:
    """The comment with its PR, the round's commits and the round's other comments (FineCR's screener input)."""
    messages = {c.sha: c.message for c in record.commits}
    commits = "\n".join(f"- {sha[:12]}: {(messages.get(sha) or '').partition(chr(10))[0]}" for sha in round_.commits)
    others = "\n".join(
        f"- {c.feedback.author.login} ({c.feedback.kind}): {_clip(c.feedback.body, 500)}"
        for c in round_.comments
        if c.feedback.id != comment.id
    )
    return _clip(
        f"{_pr_header(record)}\n"
        f"<round_commits>\n{commits}\n</round_commits>\n\n"
        f"{_comment_block(comment)}\n"
        f"<other_comments_in_round>\n{others or '(none)'}\n</other_comments_in_round>",
        MAX_STATE_CHARS,
    )


def link_candidates(
    comment: Feedback, round_: ReviewRound, clone: Path, committed: dict[str, datetime] | None = None
) -> tuple[list[str], bool]:
    """Later states that could resolve ``comment``: made after it (FineCR 3.5) and changing one of its
    ``fix_files``.

    ``committed`` gives PR commits' times; a force-pushed head gets its git commit time. Steps that change
    nothing relevant are left out before the ``MAX_CANDIDATES`` cut, so they can't push real fixes out.
    """
    times = committed or {}

    def made_after(sha: str) -> bool:
        return (times[sha] if sha in times else commit_date(clone, sha)) > comment.created_at

    later = [sha for sha in round_.later_commits if made_after(sha) and fix_files(clone, round_, comment, sha)]
    return later[:MAX_CANDIDATES], len(later) > MAX_CANDIDATES


def fix_files(clone: Path, round_: ReviewRound, comment: Feedback, sha: str) -> set[str]:
    """Files step ``sha`` changed that can resolve ``comment``: the PR's files, and an inline comment's own file
    even when the merged PR no longer changes it. A fix can land in another file than the one commented on: a
    requested test, or evals #687 round 0's "for this and elsewhere in the code" docstring fix (b215d452)."""
    paths = {*round_.pr_files, comment.path} if comment.kind == "inline" and comment.path else set(round_.pr_files)
    return _step_files(clone, round_, sha, sorted(paths))


def link_state(
    record: PullRequestRecord, round_: ReviewRound, comment: LabeledComment, candidates: list[str], clone: Path
) -> str:
    """FineCR's linker input: the PR, the comment with its file, line and criterion, and each candidate's diff.

    An inline comment gets its file's diff whole and the other files' diffs cut like a general comment's.
    """
    feedback = comment.feedback
    by_sha = {c.sha: c for c in record.commits}
    blocks = []
    for sha in candidates:
        commit = by_sha.get(sha)
        if commit is None:
            header = f"commit {sha} (a later reviewed head; the diff is everything changed since the state before it)"
        else:
            header = (
                f"commit {sha}\nauthor: {commit.author_login}\ndate: {commit.committed_at.isoformat()}\n"
                f"message: {commit.message}"
            )
        base = round_.step_base(sha)
        if feedback.kind == "inline" and feedback.path:
            diff = _git(clone, "diff", base, sha, "--", feedback.path)
            if others := sorted(fix_files(clone, round_, feedback, sha) - {feedback.path}):
                diff += _cut_file_diffs(_git(clone, "diff", base, sha, "--", *others), MAX_GENERAL_FILE_DIFF_LINES)
        else:
            diff = _cut_file_diffs(_git(clone, "diff", base, sha, "--", *round_.pr_files), MAX_GENERAL_FILE_DIFF_LINES)
        blocks.append(f"<candidate>\n{header}\n<diff>\n{diff}\n</diff>\n</candidate>")
    criterion = f"criterion: {comment.criterion}\n" if comment.criterion else ""
    return _clip(
        f"{_pr_header(record)}\n{_comment_block(feedback)}\n{criterion}\n<later_commits>\n"
        + "\n".join(blocks)
        + "\n</later_commits>",
        MAX_STATE_CHARS,
    )


def _pr_header(record: PullRequestRecord) -> str:
    return f"<pull_request>\ntitle: {record.title}\n\n{_clip(record.body, 4000)}\n</pull_request>\n"


def _comment_block(comment: Feedback) -> str:
    where = f"file: {comment.path}, line: {comment.line}\n" if comment.path else ""
    hunk = f"<diff_hunk>\n{comment.diff_hunk}\n</diff_hunk>\n" if comment.diff_hunk else ""
    thread = "".join(f"<earlier_reply>\n{_clip(t, 2000)}\n</earlier_reply>\n" for t in comment.thread)
    return (
        f"<review_comment kind={comment.kind!r} author={comment.author.login!r}>\n{where}{hunk}{thread}"
        f"<text>\n{comment.body}\n</text>\n</review_comment>\n"
    )


def _cut_file_diffs(diff: str, limit: int) -> str:
    parts = re.split(r"(?m)^(?=diff --git )", diff)
    cut = []
    for part in parts:
        lines = part.splitlines()
        cut.append(
            "\n".join(lines[:limit] + ([f"... ({len(lines) - limit} more lines)"] if len(lines) > limit else []))
        )
    return "\n".join(p for p in cut if p)


def _clip(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[:limit] + f"\n... ({len(text) - limit} more characters)"


# --- Compliance -------------------------------------------------------------------------------


def compliance(
    comment: LabeledComment, round_: ReviewRound, clone: Path, merge_sha: str, modern_sha: str | None
) -> Compliance | None:
    """Fix size and how much of the fix survives, for an acted-on comment, over the linked commits' ``fix_files``."""
    if comment.link is None or not comment.link.acted_on:
        return None
    fix_lines, added = 0, defaultdict(list)
    for sha in comment.link.commits:
        base = round_.step_base(sha)
        files = sorted(fix_files(clone, round_, comment.feedback, sha))
        if not files:  # an empty pathspec would diff every file
            continue
        for line in _git(clone, "diff", "--numstat", base, sha, "--", *files).splitlines():
            a, r, _ = line.split("\t", 2)
            if a != "-":
                fix_lines += int(a) + int(r)
        for path in files:  # one file at a time: no header parsing
            for line in _git(clone, "diff", base, sha, "--", path).splitlines():
                if line.startswith("+") and not line.startswith("+++") and len(line[1:].strip()) >= KEPT_LINE_MIN_CHARS:
                    added[path].append(line[1:].strip())
    return Compliance(
        fix_lines=fix_lines,
        kept_at_merge=_kept_share(clone, merge_sha, added),
        kept_on_main=_kept_share(clone, modern_sha, added) if modern_sha else None,
    )


def _kept_share(clone: Path, sha: str, added: dict[str, list[str]]) -> float | None:
    total = kept = 0
    for path, lines in added.items():
        shown = subprocess.run(["git", "-C", str(clone), "show", f"{sha}:{path}"], capture_output=True, text=True)
        present = {line.strip() for line in shown.stdout.splitlines()} if shown.returncode == 0 else set()
        total += len(lines)
        kept += sum(line in present for line in lines)
    return round(kept / total, 3) if total else None


# --- Putting it together ----------------------------------------------------------------------


@dataclass
class Labelers:
    """One decision model per step; they may be the same model."""

    screener: DecisionModel
    classifier: DecisionModel
    linker: DecisionModel


async def label_record_async(
    record: PullRequestRecord, clones: Path, labelers: Labelers | None, modern_ref: str | None = "origin/HEAD"
) -> ReviewLabels:
    """Rounds, then screen, classify and link every eligible comment in rounds that aren't skipped.

    With no ``labelers``, stops after the rounds, the eligibility rule and the linker's candidates
    (each eligible comment's ``link``, with no status).
    """
    clone = ensure_clone(record.repo, clones)
    merge = record.merge_commit_sha or record.head_sha
    ensure_commit(clone, merge)
    rounds = extract_rounds(record, _head_times(record, clone))
    measure_rounds(rounds, clone, pre_merge_sha(clone, merge))
    modern = _git(clone, "rev-parse", f"{modern_ref}^{{commit}}").strip() if modern_ref else None
    eligible = [(r, c) for r in rounds if r.skipped is None for c in r.comments if c.dropped is None]
    committed = {c.sha: c.committed_at for c in record.commits}
    for round_, comment in eligible:
        candidates, cut = link_candidates(comment.feedback, round_, clone, committed)
        comment.link = Link(candidates=candidates, candidates_cut=cut)

    limit = asyncio.Semaphore(MAX_CONCURRENT_CALLS)

    async def one(round_: ReviewRound, comment: LabeledComment, labelers: Labelers) -> None:
        """Tried ``LABEL_ATTEMPTS`` times; a comment that keeps failing is dropped, as FineCR does, not the PR."""
        pending = comment.link
        async with limit:
            for attempt in range(1, LABEL_ATTEMPTS + 1):
                try:
                    await label_comment(record, round_, comment, clone, labelers, merge, modern)
                    return
                except Exception as error:  # a throttled or malformed model call, from any backend
                    logger.warning(
                        "comment=<%s>, attempt=<%d> | labeling failed: %s", comment.feedback.id, attempt, error
                    )
                    comment.actionable = comment.criterion = comment.category = comment.defect = None
                    comment.link = pending
            comment.dropped = "labeling failed"

    if labelers is not None:
        await asyncio.gather(*(one(r, c, labelers) for r, c in eligible))
    return ReviewLabels(
        repo=record.repo,
        pr=record.number,
        title=record.title,
        author=record.author,
        merged_at=record.merged_at,
        rounds=rounds,
        modern_sha=modern,
    )


async def label_comment(
    record: PullRequestRecord,
    round_: ReviewRound,
    comment: LabeledComment,
    clone: Path,
    labelers: Labelers,
    merge: str,
    modern: str | None,
) -> None:
    """Screen, classify, link and (for Strandly) check one comment, in place; stops at the first drop.

    ``comment.link`` holds the linker's candidates, which ``label_record_async`` sets first.
    """
    pending = comment.link
    assert pending is not None, "label_record_async sets each eligible comment's candidates first"
    state = comment_state(record, round_, comment.feedback)
    comment.actionable = await screen(labelers.screener, state)
    if not comment.actionable:
        comment.dropped = "not actionable"
        return
    comment.criterion, comment.defect = await classify(labelers.classifier, state)
    comment.category = CRITERIA[comment.criterion][0] if comment.criterion else None
    candidates = pending.candidates
    comment.link = await link(labelers.linker, link_state(record, round_, comment, candidates, clone), candidates)
    comment.link.candidates_cut = pending.candidates_cut
    if not comment.link.acted_on:
        comment.dropped = "not acted on"
        return
    if comment.feedback.author.type == AuthorType.STRANDLY:
        comment.compliance = compliance(comment, round_, clone, merge, modern)


def label_record(
    record: PullRequestRecord, clones: Path, labelers: Labelers | None, modern_ref: str | None = "origin/HEAD"
) -> ReviewLabels:
    return run_async(lambda: label_record_async(record, clones, labelers, modern_ref))


def _head_times(record: PullRequestRecord, clone: Path) -> dict[str, datetime]:
    """Git commit times of the reviewed heads that are no longer in the PR (force-pushed away)."""
    in_pr = {c.sha for c in record.commits}
    anchors = {r.commit_sha for r in record.reviews} | {
        c.original_commit_sha or c.commit_sha for c in record.review_comments
    }
    return {
        sha: commit_date(clone, sha)
        for sha in sorted(a for a in anchors if a and a not in in_pr)
        if _fetchable(clone, sha)
    }


def _fetchable(clone: Path, sha: str) -> bool:
    try:
        ensure_commit(clone, sha)
    except subprocess.CalledProcessError:
        logger.warning("sha=<%s> | commit can't be fetched", sha)
        return False
    return True


def _step_files(clone: Path, round_: ReviewRound, sha: str, paths: Sequence[str]) -> set[str]:
    return set(_git(clone, "diff", "--name-only", "-z", round_.step_base(sha), sha, "--", *paths).split("\0")) - {""}


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True, text=True).stdout
