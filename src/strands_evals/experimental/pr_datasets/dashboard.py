"""A static HTML dashboard of mined PRs, their tags, and how far each got through the pipeline.

``build_dashboard`` reads the store and whatever step outputs exist (review labels, fix cases and their
inputs, review cases, address-review cases) and writes one self-contained HTML file: open it in a
browser, no server. Each PR shows, step by step, what the step extracted or labeled, and for a step
that hasn't run, what it needs (a model, a container or an output directory). The page uses the strands-evals UI's own
stylesheet and theme script (``strands_evals/cli/assets``), so it looks like that UI. All PR and
comment text is put in the page as JSON and shown with ``textContent``, so nothing from GitHub is
parsed as HTML. The theme script keeps the light or dark choice in a cookie, which browsers don't keep
for a page opened from a file, so the choice resets on reload.
"""

import json
import re
from collections import Counter, defaultdict
from datetime import datetime
from importlib import resources
from pathlib import Path
from typing import Any

from .address_review import AddressCase
from .fix_cases import FLAW_TAGS, FixCase, FixInputs, is_test_path, problem_statement
from .judges import TEST_SCOPE, UNDERSPECIFIED
from .quality import B2, B2_PRIVATE, B3, LEFTOVER_HINT, PORT, tag_case
from .records import PullRequestRecord
from .review_cases import ReviewCase
from .review_comments import LabeledComment, ReviewLabels
from .splits import assign_splits
from .store import load_records

COMMENT_PREVIEW_CHARS = 280
STATEMENT_PREVIEW_CHARS = 400
TASK_TEXT_CHARS = 60_000
"""A task block (a statement, diff or patch) longer than this is cut, so one large diff can't swell the page."""
FIRST_TESTS = 5
LABELS_MODEL = "review-labels --model"

STEP_MODELS: dict[str, list[dict[str, Any]]] = {
    "Fix inputs": [{"kind": "Agent", "for": "statement for a PR with no linked issue (--statement-model)"}],
    "Fix case": [
        {"kind": "container", "for": "build and 3 reruns"},
        {"kind": "DecisionModel", "for": "3 quality judges"},
    ],
    "Review rounds": [{"kind": "DecisionModel", "for": "screener, labeler, linker"}],
    "Review cases": [
        {"kind": "Agent", "for": "issue list; reading the repo for the right-or-wrong judge"},
        {"kind": "DecisionModel", "for": "issue matching; right-or-wrong verdict"},
    ],
    "Address-review cases": [
        {"kind": "Agent", "for": "RRSJ checklist"},
        {"kind": "DecisionModel", "for": "RRSJ requirement judge; push-back judge"},
        {"kind": "container", "for": "resolution tests"},
    ],
    "Split": [
        {"kind": "Agent", "for": "memorization probe (the model under test)"},
        {"kind": "DecisionModel", "for": "memorization rating"},
    ],
}
"""What runs each step: every classification is a ``DecisionModel``; an Agent writes text or reads the repo."""

TAG_MEANINGS: dict[str, str] = {
    B2: "a test calls a name the PR adds or changes that the statement never mentions; given as an interface hint",
    B2_PRIVATE: "like B2, but the name is private, so the test checks an implementation detail: reported apart",
    B3: "the statement links to something the agent can't open (a URL, a code-host link, another issue)",
    PORT: "a [PORT] issue: the other SDK's change is in the checkout, so it's a port task, scored apart from fixes",
    LEFTOVER_HINT: "a Change2Task task state still mentions what was undone: training only",
    UNDERSPECIFIED: "a judge rated the statement too vague to know what a correct fix must do, or couldn't decide:"
    " reported apart",
    TEST_SCOPE: "a judge said the tests may fail a reasonable fix or check something the statement doesn't ask,"
    " or couldn't decide: reported apart",
}
"""The quality tags (``quality.py``, after SWE-rebench V2's B1-B3, and the judges' flags); B1 needs agent runs
and isn't set yet."""


def build_dashboard(
    store: Path,
    out: Path,
    labels: Path | None = None,
    fix_cases: Path | None = None,
    review_cases: Path | None = None,
    address_cases: Path | None = None,
    cutoff: datetime | None = None,
) -> int:
    """Write the dashboard to ``out``; returns the number of PRs in it."""
    records = load_records(store)
    data = dashboard_data(records, labels, fix_cases, review_cases, address_cases, cutoff)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(_page(data))
    return len(records)


def dashboard_data(
    records: list[PullRequestRecord],
    labels: Path | None = None,
    fix_cases: Path | None = None,
    review_cases: Path | None = None,
    address_cases: Path | None = None,
    cutoff: datetime | None = None,
) -> dict[str, Any]:
    """The page's data: one row per PR with its tags and, per pipeline step, what it extracted or labeled."""
    by_pr = {
        "labels": _load(labels, ReviewLabels, lambda x: (x.repo, x.pr)),
        "fix": _load(fix_cases, FixCase, lambda x: (x.repo, x.pr)),
        "inputs": _load(fix_cases / "inputs" if fix_cases else None, FixInputs, lambda x: (x.repo, x.pr)),
        "review": _load_many(review_cases, ReviewCase),
        "address": _load_many(address_cases, AddressCase),
    }
    splits = assign_splits(records, cutoff) if cutoff else {}
    rows = []
    for record in sorted(records, key=lambda r: r.merged_at, reverse=True):
        key = (record.repo, record.number)
        statement = problem_statement(record)
        statement_tags = tag_case(statement, "", [])[0] if statement else []
        inputs, fix = by_pr["inputs"].get(key), by_pr["fix"].get(key)
        steps = [
            _mined(record),
            _fix_inputs(record, statement, inputs),
            _fix_case(fix, inputs, given=fix_cases is not None),
            _rounds(by_pr["labels"].get(key), given=labels is not None),
            _review_cases(by_pr["review"].get(key, []), review_cases is not None),
            _address_cases(by_pr["address"].get(key, []), address_cases is not None),
            _split(splits.get(key), cutoff),
        ]
        rows.append(
            {
                "repo": record.repo,
                "number": record.number,
                "url": record.url,
                "title": record.title,
                "author": record.author.login or "(deleted)",
                "author_type": record.author.type.value if record.author.type else "untagged",
                "association": record.author.association or "",
                "merged_at": record.merged_at.isoformat()[:10],
                "tags": sorted({*statement_tags, *(fix.tags if fix else inputs.tags if inputs else [])}),
                "related": record.related_prs,
                "linked_issues": [i.number for i in record.linked_issues],
                "truncated": record.truncated,
                "split": splits[key].split if key in splits else None,
                "steps": steps,
                "tasks": _tasks(fix, by_pr["review"].get(key, []), by_pr["address"].get(key, [])),
                "rounds": _round_details(by_pr["labels"].get(key), record),
            }
        )
    return {
        "generated": datetime.now().isoformat(timespec="minutes"),
        "cutoff": cutoff.isoformat() if cutoff else None,
        "sources": {
            "store": True,
            "labels": labels is not None,
            "fix_cases": fix_cases is not None,
            "review_cases": review_cases is not None,
            "address_cases": address_cases is not None,
        },
        "step_models": STEP_MODELS,
        "tag_meanings": TAG_MEANINGS,
        "rows": rows,
    }


# --- Steps: {name, lane, status: done|train|partial|skipped|not-run, summary, fields} ---------------
# "train" is a good outcome that goes to training, not the held-out test set; "partial" is unfinished work.
# A field is one thing the step extracts or labels: its value, or (value None) what the step needs to run.


def _step(
    name: str, lane: str, status: str, summary: str, fields: list[dict[str, Any]] | None = None
) -> dict[str, Any]:
    return {"name": name, "lane": lane, "status": status, "summary": summary, "fields": fields or []}


def _field(label: str, value: str | list[str] | None = None, needs: str | None = None) -> dict[str, Any]:
    return {"label": label, "value": value, "needs": needs}


def _mined(record: PullRequestRecord) -> dict[str, Any]:
    author = record.author
    kind = author.type.value if author.type else "untagged"
    fields = [
        _field("author", " · ".join(x for x in (author.login or "(deleted)", kind, author.association) if x)),
        _field("opened → merged", f"{record.created_at:%Y-%m-%d} → {record.merged_at:%Y-%m-%d}"),
        _field("linked issues", [f"#{i.number} {i.title}" for i in record.linked_issues] or "none"),
        _field("related PRs", ", ".join(f"#{n}" for n in record.related_prs) or "none"),
        _field("Strandly commits", "yes" if record.strandly_commits else "no"),
        _field(
            "mined",
            f"{_n(len(record.files), 'file')}, {_n(len(record.commits), 'commit')}, "
            f"{_n(len(record.reviews), 'review')}, {len(record.review_comments)} inline and "
            f"{len(record.issue_comments)} discussion comments",
        ),
    ]
    if record.truncated:
        fields.append(_field("lists cut off at the page limit", ", ".join(record.truncated)))
    return _step("Mined + tagged", "pr", "partial" if record.truncated else "done", f"author: {kind}", fields)


def _fix_inputs(record: PullRequestRecord, statement: str | None, inputs: FixInputs | None) -> dict[str, Any]:
    """What the fix-case builder takes from the PR before the container (``fix-cases --inputs-only``)."""
    if inputs is None:
        return _fix_precheck(record, statement)
    spec, fields = inputs.environment, []
    if inputs.problem_statement:
        text = _clip(" ".join(inputs.problem_statement.split()), STATEMENT_PREVIEW_CHARS)
        fields.append(_field(f"statement (from the {inputs.statement_source})", text))
    if spec is not None:
        fields.append(
            _field("start commit", f"{spec.start_sha[:12]}, dependencies pinned to {spec.start_date:%Y-%m-%d %H:%M}")
        )
        fields.append(_field("package · version", f"{spec.package_dir} · {spec.version}"))
    if inputs.source_patch or inputs.test_patch:
        fields.append(_field("source patch (the answer)", _patch_summary(inputs.source_patch)))
        fields.append(_field("test patch (hidden, for grading)", _patch_summary(inputs.test_patch)))
    if inputs.test_files:
        fields.append(_field("test modules to run", inputs.test_files))
    if inputs.interfaces:
        fields.append(_field("changed interfaces", [f"{i.kind} {i.qualname} ({i.path})" for i in inputs.interfaces]))
    if inputs.skipped is None or inputs.tests_run:
        fields.append(_field("quality tags", ", ".join(inputs.tags) or "none"))
        if inputs.hinted_interfaces:
            fields.append(_field("interface hint for the agent", [i.qualname for i in inputs.hinted_interfaces]))
    if spec is not None and spec.hidden_paths:
        same = spec.hidden_paths == inputs.test_files
        fields.append(_field("hidden from the agent", "the test modules above" if same else spec.hidden_paths))
    if inputs.skipped and not inputs.tests_run:
        return _step("Fix inputs", "fix", "skipped", f"stopped: {inputs.skipped}", fields)
    return _step("Fix inputs", "fix", "done", "ready for the container", fields)


def _fix_precheck(record: PullRequestRecord, statement: str | None) -> dict[str, Any]:
    """What the file list says about a fix case, before ``fix-cases`` has run (an estimate)."""
    tests = [f for f in record.files if is_test_path(f)]
    sources = [f for f in record.files if not is_test_path(f)]
    checks = [
        ("linked issue in the same repo", statement is not None),
        ("changes source files", bool(sources)),
        ("changes test files", bool(tests)),
    ]
    missing = [name for name, ok in checks if not ok]
    fields = [_field(name, "yes" if ok else "no") for name, ok in checks]
    later = _field("start commit, environment, patches, tags", needs="fix-cases --inputs-only")
    if not missing:
        return _step("Fix inputs", "fix", "done", "file list: could become a fix case", [*fields, later])
    if missing == ["linked issue in the same repo"] and sources and tests:
        return _step("Fix inputs", "fix", "partial", "no linked issue: only with a generated statement", fields)
    return _step("Fix inputs", "fix", "skipped", "missing " + ", ".join(missing), fields)


def _fix_case(case: FixCase | None, inputs: FixInputs | None, given: bool) -> dict[str, Any]:
    if case is not None:
        start = f"{case.construction} at {case.start_sha[:12]}"
        verdicts = [
            f"{v.judge or v.model_id or 'judge'}: issue clarity {v.issue_clarity}, test scope {v.test_scope}"
            for v in case.judge_verdicts
        ]
        fields = [
            _field("start", start + (f" · Change2Task fidelity {case.fidelity}" if case.fidelity is not None else "")),
            _field("fail-to-pass", [_n(len(case.fail_to_pass), "test"), *case.fail_to_pass[:FIRST_TESTS]]),
            _field("pass-to-pass", _n(len(case.pass_to_pass), "test")),
            _field("quality judges", verdicts or None, None if verdicts else "fix-cases --judge-model"),
            _field("held-out test set", "eligible" if case.test_set_eligible else "; ".join(case.test_set_blockers)),
        ]
        if case.leftover_hints:
            fields.append(_field("leftover hints", [f"{h.path}:{h.line} {h.term}" for h in case.leftover_hints]))
        kind = " (a port task)" if case.task == "port" else ""
        if case.test_set_eligible:
            flaws = [tag for tag in case.tags if tag in FLAW_TAGS]
            summary = "test-set eligible" + kind + (f", reported apart: {', '.join(flaws)}" if flaws else "")
            return _step("Fix case", "fix", "done", summary, fields)
        return _step("Fix case", "fix", "train", "training only" + kind, fields)
    later = [
        _field("fail-to-pass and pass-to-pass tests", needs="Docker or Finch (fix-cases)"),
        _field("quality judges", needs="fix-cases --judge-model"),
    ]
    if inputs is not None and inputs.skipped:
        return _step("Fix case", "fix", "skipped", f"stopped: {inputs.skipped}" if inputs.tests_run else "no inputs")
    if not given or (inputs is not None and not inputs.tests_run):
        return _step("Fix case", "fix", "not-run", "needs Docker or Finch", later)
    if inputs is None:
        return _step("Fix case", "fix", "skipped", "fix-cases didn't take it (it takes PRs with a linked issue)")
    return _step("Fix case", "fix", "skipped", "no case built (see the fix-cases log for why)")


def _by_rule(comment: LabeledComment) -> bool:
    """Dropped by the eligibility rule, before any model saw it."""
    return comment.dropped is not None and comment.actionable is None and comment.dropped != "labeling failed"


def _rounds(labels: ReviewLabels | None, given: bool) -> dict[str, Any]:
    later = [
        _field("screener: asks for a change?", needs=LABELS_MODEL),
        _field("labeler: criterion and defect", needs=LABELS_MODEL),
        _field("linker: acted on by a later commit?", needs=LABELS_MODEL),
    ]
    if not given:
        return _step("Review rounds", "review", "not-run", "no review-labels output given", later)
    if labels is None or not labels.rounds:
        return _step("Review rounds", "review", "skipped", "no review round")
    used = [r for r in labels.rounds if r.skipped is None]
    reasons = Counter(r.skipped for r in labels.rounds if r.skipped)
    fields = [
        _field(
            "rounds", [f"{len(labels.rounds)}, {len(used)} used", *(f"skipped, {k}: {n}" for k, n in reasons.items())]
        )
    ]
    if not used:
        return _step("Review rounds", "review", "skipped", "no used round", fields)
    comments = [c for r in used for c in r.comments]
    ruled_out = [c for c in comments if _by_rule(c)]
    eligible = [c for c in comments if not _by_rule(c)]
    if ruled_out:
        dropped = Counter(c.dropped for c in ruled_out).most_common()
        fields.append(_field("dropped by the eligibility rule", [f"{reason}: {n}" for reason, n in dropped]))
    if not eligible:
        return _step("Review rounds", "review", "skipped", "no eligible comment", fields)
    authors = Counter(c.feedback.author.type.value if c.feedback.author.type else "untagged" for c in eligible)
    fields.append(_field("eligible comments", ", ".join(f"{n} {who}" for who, n in authors.most_common())))
    if any(c.link is not None for c in eligible):
        linkable = sum(1 for c in eligible if c.link is not None and c.link.candidates)
        fields.append(_field("with a later commit to link", f"{linkable} of {len(eligible)}"))
    screened = [c for c in eligible if c.actionable is not None]
    if not screened:
        return _step(
            "Review rounds",
            "review",
            "partial",
            f"{_n(len(used), 'used round')}, {_n(len(eligible), 'eligible comment')}",
            [*fields, *later],
        )
    actionable = [c for c in screened if c.actionable]
    answered = [c for c in eligible if c.link is not None and c.link.status]
    acted = sum(len(kept) for _, kept in labels.acted_on())
    fields += [
        _field("screener: asks for a change", f"{len(actionable)} of {len(screened)}"),
        _field("labeler: fits a criterion", f"{sum(1 for c in actionable if c.criterion)} of {len(actionable)}"),
        _field("linker: acted on", f"{acted} of {len(answered)}"),
    ]
    return _step(
        "Review rounds",
        "review",
        "done" if acted else "skipped",
        f"{acted} acted-on of {len(screened)} screened",
        fields,
    )


def _n(count: int, noun: str) -> str:
    return f"{count} {noun}{'' if count == 1 else 's'}"


def _review_cases(cases: list[ReviewCase], given: bool) -> dict[str, Any]:
    if not given:
        later = [
            _field("one case per round with an acted-on comment", needs="review-cases on review-labels --model output")
        ]
        return _step("Review cases", "review", "not-run", "no review-cases output given", later)
    if not cases:
        return _step("Review cases", "review", "skipped", "no case")
    fields = []
    for case in sorted(cases, key=lambda c: c.round_index):
        producers = Counter(r.producer for r in case.reference).most_common()
        lines = [
            f"reviews {case.head_sha[:12]}, a diff of {_n(len(_patch_stats(case.diff)), 'file')}",
            "answer key: " + ", ".join(f"{n} {who}" for who, n in producers) + " comments",
        ]
        lines += [f"{i.id}: {i.text}" for i in case.issues] or ["issues: not derived yet (review-cases --model)"]
        lines += [f"{i.id} (left out, about the PR itself): {i.text}" for i in case.process_issues]
        fields.append(_field(f"round {case.round_index}", lines))
    return _step("Review cases", "review", "done", _n(len(cases), "case"), fields)


def _address_cases(cases: list[AddressCase], given: bool) -> dict[str, Any]:
    if not given:
        later = [
            _field("one case per round with an acted-on comment", needs="address-cases on review-labels --model output")
        ]
        return _step("Address-review cases", "review", "not-run", "no address-cases output given", later)
    if not cases:
        return _step("Address-review cases", "review", "skipped", "no case")
    fields = []
    for case in sorted(cases, key=lambda c: (c.round_index, c.push_back, c.case_id)):
        lines = [f"{_n(len(case.comments), 'comment')} to address"]
        if not case.push_back:
            lines.append(
                "developer fix: " + (", ".join(p for p, _, _ in _patch_stats(case.developer_patch)) or "tests only")
            )
            if case.developer_test_patch:
                lines.append("developer tests: " + ", ".join(p for p, _, _ in _patch_stats(case.developer_test_patch)))
            needed = "checklist: not derived yet (address-cases --model)"
            lines.append(f"checklist: {_n(len(case.requirements), 'requirement')}" if case.requirements else needed)
            if case.resolution_tests is not None:
                lines.append(f"resolution tests: {_n(len(case.resolution_tests.fail_to_pass), 'fail-to-pass test')}")
        label = f"round {case.round_index}" + (f", push-back ({case.push_back_kind})" if case.push_back else "")
        fields.append(_field(label, lines))
    pushed = sum(c.push_back for c in cases)
    summary = _n(len(cases) - pushed, "case") + (f" + {pushed} push-back" if pushed else "")
    return _step("Address-review cases", "review", "done", summary, fields)


# --- Tasks: each case as the agent gets it (its agent_view) and what only the grader keeps -----------


def _tasks(fix: FixCase | None, reviews: list[ReviewCase], addresses: list[AddressCase]) -> list[dict[str, Any]]:
    tasks = []
    if fix is not None:
        view = fix.agent_view()
        agent = [_block("problem statement", view["problem_statement"])]
        if "interfaces" in view:
            agent.append(_block("interface hint", view["interfaces"]))
        grader = [
            _block(f"fail-to-pass tests ({len(fix.fail_to_pass)})", "\n".join(fix.fail_to_pass)),
            _block(f"pass-to-pass tests ({len(fix.pass_to_pass)})", "\n".join(fix.pass_to_pass) or "none"),
            _block("reference fix (source patch)", fix.source_patch),
            _block("hidden tests (test patch)", fix.test_patch),
        ]
        tasks.append(_task(f"{fix.task.capitalize()} case {fix.case_id}", agent, grader))
    for review in sorted(reviews, key=lambda c: c.round_index):
        view = review.agent_view()
        agent = [
            _block("title", view["title"]),
            _block("description", view["description"] or "(empty)"),
            _block(f"diff at {review.head_sha[:12]}", view["diff"]),
        ]
        issues = [
            f"{i.id} [{i.criterion}{', defect' if i.defect else ''}; from {', '.join(i.producers)}] {i.text}"
            for i in review.issues
        ]
        grader = [_block("issues (the answer key)", "\n\n".join(issues) or "not derived yet (review-cases --model)")]
        if review.process_issues:
            left_out = "\n\n".join(f"{i.id} {i.text}" for i in review.process_issues)
            grader.append(_block("left out: asks only for something done to the PR, not graded", left_out))
        tasks.append(_task(f"Review case, round {review.round_index}", agent, grader))
    for address in sorted(addresses, key=lambda c: (c.round_index, c.push_back, c.case_id)):
        shown = address.agent_view()
        agent = [_block("title", str(shown["title"])), _block("description", str(shown["description"]) or "(empty)")]
        for n, comment in enumerate(address.comments, 1):
            where = f"{comment.path}:{comment.line}" if comment.path else "general comment"
            parts = [f"diff hunk:\n{comment.diff_hunk}"] if comment.diff_hunk else []
            parts += [f"earlier reply:\n{reply}" for reply in comment.thread] + [comment.body]
            agent.append(_block(f"comment {n} · {comment.kind} · {where}", "\n\n".join(parts)))
        if address.push_back:
            grader = [
                _block("the comment before it was made wrong", address.original_comment or ""),
                _block("passes when", "the patch is empty and the reply says why the comment is wrong"),
            ]
            kind = f" ({address.push_back_kind})" if address.push_back_kind else ""
            title = f"Address-review case, round {address.round_index} · push-back{kind}"
        else:
            checklist = "\n".join(f"{r.id} [{r.criterion}]: {r.text}" for r in address.requirements)
            grader = [_block("checklist (RRSJ)", checklist or "not derived yet (address-cases --model)")]
            if address.process_requirements:
                left_out = "\n".join(f"{r.id}: {r.text}" for r in address.process_requirements)
                grader.append(_block("left out: asks only for something done to the PR, not graded", left_out))
            if address.unaddressed_requirements:
                not_done = "\n".join(f"{r.id}: {r.text}" for r in address.unaddressed_requirements)
                label = "left out: the developer didn't do these (partially resolved comments), not graded"
                grader.append(_block(label, not_done))
            grader.append(_block("developer fix", address.developer_patch or "(tests only)"))
            if address.developer_test_patch:
                grader.append(_block("developer tests", address.developer_test_patch))
            if address.resolution_tests is not None:
                tests = address.resolution_tests.fail_to_pass
                grader.append(_block(f"resolution tests: fail-to-pass ({len(tests)})", "\n".join(tests)))
            title = f"Address-review case, round {address.round_index}"
        tasks.append(_task(title, agent, grader))
    return tasks


def _task(title: str, agent: list[dict[str, str]], grader: list[dict[str, str]]) -> dict[str, Any]:
    return {"title": title, "agent": agent, "grader": grader}


def _block(label: str, text: str) -> dict[str, str]:
    if len(text) > TASK_TEXT_CHARS:
        text = text[:TASK_TEXT_CHARS] + f"\n… {len(text) - TASK_TEXT_CHARS} more characters cut"
    return {"label": label, "text": text}


def _split(decision: Any, cutoff: datetime | None) -> dict[str, Any]:
    if cutoff is None:
        return _step("Split", "pr", "not-run", "no --cutoff given", [_field("side", needs="dashboard --cutoff")])
    fields = [_field("side", f"{decision.split}: {decision.reason}")]
    if len(decision.group) > 1:
        fields.append(_field("kept with related PRs", ", ".join(f"#{n}" for n in decision.group)))
    if decision.split == "train":
        return _step("Split", "pr", "train", f"train: {decision.reason}", fields)
    needs = "the model under test and a judge model; until it runs, the PR's cases stay in training"
    fields.append(_field("memorization check", needs=needs))
    return _step("Split", "pr", "done", f"test side: {decision.reason}", fields)


def _round_details(labels: ReviewLabels | None, record: PullRequestRecord) -> list[dict[str, Any]]:
    if labels is None:
        return []
    subjects = {c.sha: c.message.partition("\n")[0] for c in record.commits}
    return [
        {
            "index": r.index,
            "head": r.head_sha[:12],
            "head_in_pr": r.head_in_pr,
            "skipped": r.skipped,
            "diff_lines": r.diff_lines,
            "comments": [
                {
                    "author": c.feedback.author.login or "(deleted)",
                    "author_type": c.feedback.author.type.value if c.feedback.author.type else "untagged",
                    "kind": c.feedback.kind,
                    "path": c.feedback.path,
                    "line": c.feedback.line,
                    "body": c.feedback.body[:COMMENT_PREVIEW_CHARS],
                    "severity": c.feedback.severity,
                    "criterion": c.criterion,
                    "defect": c.defect,
                    "link": c.link.status if c.link else None,
                    "dropped": c.dropped,
                    "screened": c.actionable is not None,
                    "trail": [] if r.skipped else _trail(c, subjects),
                }
                for c in r.comments
            ],
        }
        for r in labels.rounds
    ]


def _trail(c: LabeledComment, subjects: dict[str, str]) -> list[dict[str, Any]]:
    """What each review step decided about one comment, up to the step that dropped it."""
    if _by_rule(c):
        return [_field("eligibility rule", f"dropped: {c.dropped}")]
    trail = [_field("eligibility rule", "eligible")]
    if c.actionable is None and c.dropped != "labeling failed":
        trail.append(_field("screener, labeler, linker", needs=LABELS_MODEL))
    elif c.actionable is None:
        trail.append(_field("labeling", f"failed every try; {c.dropped}"))
    else:
        trail.append(_field("screener", "asks for a change" if c.actionable else "asks for no change"))
        if c.actionable:
            criterion = f"{c.criterion} ({c.category})" + (" · defect" if c.defect else "") if c.criterion else None
            trail.append(_field("labeler", criterion or "fits no criterion"))
    if c.link is not None:
        shown = [f"{sha[:8]} {subjects.get(sha, '(a later reviewed head)')}" for sha in c.link.candidates]
        shown += ["(more left out)"] if c.link.candidates_cut else []
        trail.append(_field("linker candidates", shown or "none: no later commit changes a file that can resolve it"))
        if c.link.status:
            linked = ", ".join(sha[:8] for sha in c.link.commits)
            trail.append(_field("linker", c.link.status + (f" by {linked}" if linked else "")))
    if c.compliance is not None:
        kept = f"kept at merge {c.compliance.kept_at_merge}, on main {c.compliance.kept_on_main}"
        trail.append(_field("compliance", f"fix of {c.compliance.fix_lines} lines; {kept}"))
    return trail


def _patch_stats(patch: str) -> list[tuple[str, int, int]]:
    """(path, added lines, removed lines) for each file of a git patch, for display."""
    stats = []
    for part in re.split(r"(?m)^diff --git ", patch)[1:]:
        header, _, body = part.partition("\n")
        lines = body.splitlines()
        added = sum(1 for line in lines if line.startswith("+") and not line.startswith("+++"))
        removed = sum(1 for line in lines if line.startswith("-") and not line.startswith("---"))
        stats.append((header.rsplit(" b/", 1)[-1], added, removed))
    return stats


def _patch_summary(patch: str) -> list[str]:
    stats = _patch_stats(patch)
    total = f"{_n(len(stats), 'file')}, +{sum(a for _, a, _ in stats)} −{sum(r for _, _, r in stats)}"
    return [total, *(f"{path} +{a} −{r}" for path, a, r in stats)]


def _clip(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[:limit].rstrip() + " …"


# --- Loading ----------------------------------------------------------------------------------


def _load(directory: Path | None, model: Any, key: Any) -> dict[tuple[str, int], Any]:
    if directory is None:
        return {}
    return {
        key(item): item for item in (model.model_validate_json(p.read_text()) for p in sorted(directory.glob("*.json")))
    }


def _load_many(directory: Path | None, model: Any) -> dict[tuple[str, int], list[Any]]:
    found: dict[tuple[str, int], list[Any]] = defaultdict(list)
    for path in sorted(directory.glob("*.json")) if directory else []:
        item = model.model_validate_json(path.read_text())
        found[(item.repo, item.pr)].append(item)
    return found


def _script_json(data: dict[str, Any]) -> str:
    """JSON safe inside a ``<script>`` element: ``<`` is escaped so no text can close the element."""
    return json.dumps(data, ensure_ascii=False).replace("<", "\\u003c")


def _page(data: dict[str, Any]) -> str:
    """The page, styled by the strands-evals UI's own stylesheet, theme script, wordmark and theme toggle."""
    assets = resources.files("strands_evals.cli").joinpath("assets")
    ui = assets.joinpath("ui.html").read_text(encoding="utf-8")
    parts = {
        "__CSS__": assets.joinpath("ui.css").read_text(encoding="utf-8"),
        "__THEME__": assets.joinpath("ui-theme.js").read_text(encoding="utf-8"),
        "__BRAND__": _fragment(ui, r'<div class="brand".*?</svg>\s*</div>', '<div class="brand">Strands</div>'),
        "__TOGGLE__": _fragment(ui, r'<button class="theme-toggle".*?</button>', ""),
    }
    page = _PAGE
    for marker, text in parts.items():
        page = page.replace(marker, text)
    return page.replace("__DATA__", _script_json(data))


def _fragment(html: str, pattern: str, fallback: str) -> str:
    found = re.search(pattern, html, re.S)
    return found.group(0) if found else fallback


_PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy"
      content="default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'">
<title>PR dataset pipeline</title>
<style>
__CSS__
/* This page only: one column with no sidebar, a wider main, and the step marks. */
.app { grid-template-columns: minmax(0, 1fr); grid-template-areas: "bar" "main"; }
main { max-width: none; }
.bar .name { font: 500 14px var(--mono); letter-spacing: .02em; }
.ctl select.find { width: auto; }
.stats { display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); }
.stat .v.none { color: var(--ink3); font-weight: 400; }
/* What a step has not reached yet is not a failure, so the bar's remainder is a plain track. */
.passbar { background: var(--track); }
td .path { font-weight: 400; }
.stepbox .vb { display: flex; align-items: flex-start; }
.stepbox .vb i { margin-top: 7px; }
.kinds { display: flex; flex-wrap: wrap; gap: 4px; margin-top: 10px; }
.tag.DecisionModel { color: var(--data); background: color-mix(in srgb, var(--data) 10%, var(--card)); }
.tag.Agent { color: var(--evals); background: color-mix(in srgb, var(--evals) 10%, var(--card)); }
.tag.container { color: var(--warn); background: color-mix(in srgb, var(--warn) 12%, var(--card)); }
.done { color: var(--good); } .train { color: var(--data); } .partial { color: var(--warn); }
.skipped { color: var(--bad); }
.not-run { color: var(--ink3); }
.dots { display: flex; gap: 5px; padding-top: 4px; }
.dots i, .legend i { width: 10px; height: 10px; border-radius: 50%; background: currentColor; display: inline-block; }
.dots i.not-run, .legend i.not-run { background: none; border: 1.5px dashed var(--line); }
a.pr { color: var(--ink1); text-decoration: none; border-bottom: 1px dashed var(--line); }
a.pr:hover { color: var(--accent); border-bottom-color: var(--accent); }
.stepgrid { display: grid; grid-template-columns: repeat(auto-fit, minmax(440px, 1fr)); gap: 12px; }
.stepgrid { margin: 4px 0 14px; }
h3.lane { margin: 16px 0 6px; color: var(--ink2); font: 600 12px var(--mono); letter-spacing: .08em; }
dl.fields { display: grid; grid-template-columns: max-content minmax(0, 1fr); gap: 4px 12px; margin: 8px 0 0; }
dl.fields { font-size: 13px; }
dl.fields dt { color: var(--ink3); font: 500 11px var(--mono); padding-top: 2px; max-width: 170px; }
dl.fields dd { margin: 0; color: var(--ink2); overflow-wrap: anywhere; white-space: pre-wrap; }
dl.fields ul { margin: 0; padding-left: 16px; }
dl.fields .needs { color: var(--ink3); font-style: italic; }
dl.trail { margin: 6px 0 0 12px; padding-left: 10px; border-left: 2px solid var(--hair); }
.stepbox { background: var(--card); border: 1px solid var(--hair); border-radius: var(--r); padding: 12px 14px; }
.stepbox h4, .round h5 {
  margin: 0 0 6px; color: var(--ink3); font: 600 11px var(--mono); letter-spacing: .1em; text-transform: uppercase;
}
.stepbox ul { margin: 6px 0 0; padding-left: 16px; font-size: 13px; color: var(--ink2); }
.round { margin: 14px 0 0; }
.comment { font-size: 13px; border-top: 1px solid var(--hair); padding: 8px 0; }
.comment .who { display: flex; flex-wrap: wrap; gap: 6px; align-items: center; }
.comment .body { white-space: pre-wrap; color: var(--ink2); margin-top: 4px; }
.task summary { cursor: pointer; margin-top: 8px; color: var(--ink2); font: 600 12px var(--mono); }
.task .tlabel { margin-top: 8px; color: var(--ink3); font: 500 11px var(--mono); }
.task pre {
  margin: 4px 0 0; max-height: 320px; overflow: auto; padding: 8px 10px; white-space: pre-wrap;
  overflow-wrap: anywhere; font: 12px/1.45 var(--mono); color: var(--ink2); background: var(--bg);
  border: 1px solid var(--hair); border-radius: var(--r);
}
</style>
<script>
__THEME__
</script>
</head>
<body>
<div class="app">
  <header class="bar">
    __BRAND__
    <span class="name">PR datasets</span>
    <div class="grow"></div>
    __TOGGLE__
  </header>
  <main>
    <h2>PR dataset pipeline</h2>
    <p class="sub" id="meta"></p>
    <div class="stats" id="funnel"></div>
    <div class="legend">
      <span><span class="tag DecisionModel">DecisionModel</span> classifies</span>
      <span><span class="tag Agent">Agent</span> writes text or uses repo tools</span>
      <span><span class="tag container">container</span> needs Docker or Finch</span>
    </div>
    <div class="legend" id="tag-legend"></div>
    <div class="ctl" style="margin-top:24px">
      <input class="find" type="search" id="f-q" placeholder="Search title, number, tag" aria-label="Search">
      <select class="find" id="f-repo" aria-label="Repository"></select>
      <select class="find" id="f-author" aria-label="Author type"></select>
      <select class="find" id="f-split" aria-label="Split"></select>
      <select class="find" id="f-step" aria-label="Step"></select>
      <span class="grow"></span>
      <span class="legend" style="margin:0">
        <span class="done"><i></i>done</span><span class="train"><i></i>training</span>
        <span class="partial"><i></i>partial</span>
        <span class="skipped"><i></i>stopped</span><span><i class="not-run"></i>not run</span>
      </span>
      <span class="path" id="count"></span>
    </div>
    <div class="scroll"><table class="rep">
      <thead><tr>
        <th>PR</th><th>Title</th><th>Author</th><th>Merged</th><th>Tags</th><th id="steps-head">Steps</th>
      </tr></thead>
      <tbody id="rows"></tbody>
    </table></div>
  </main>
</div>
<script type="application/json" id="data">__DATA__</script>
<script>
const DATA = JSON.parse(document.getElementById("data").textContent);
const rows = DATA.rows;
const stepNames = rows.length ? rows[0].steps.map(s => s.name) : [];
const STATUS = {"done": "done", "train": "training", "partial": "partial", "skipped": "stopped", "not-run": "not run"};
const BY_LABEL = Object.fromEntries(Object.entries(STATUS).map(([status, label]) => [label, status]));
const el = (tag, attrs = {}, ...kids) => {
  const n = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k === "text") n.textContent = v; else if (k === "class") n.className = v; else n.setAttribute(k, v);
  }
  for (const kid of kids) if (kid) n.append(kid);
  return n;
};
const tag = (text, cls = "") => el("span", {class: "tag " + cls, text});
function kinds(name) {
  const models = DATA.step_models[name] || [];
  if (!models.length) return null;
  const box = el("div", {class: "kinds"});
  for (const m of models) {
    box.append(el("span", {class: "tag " + m.kind, text: m.kind, title: m.for}));
  }
  return box;
}

const tagLegend = document.getElementById("tag-legend");
for (const [name, meaning] of Object.entries(DATA.tag_meanings)) {
  tagLegend.append(el("span", {}, tag(name, "warn"), document.createTextNode(" " + meaning)));
}
const noB1 = "B1 (a correct fix fails unrelated tests) needs agent runs and isn't set yet";
tagLegend.append(el("span", {class: "path", text: noB1}));

document.getElementById("meta").textContent =
  `${rows.length} PRs · generated ${DATA.generated}` +
  (DATA.cutoff ? ` · split cutoff ${DATA.cutoff.slice(0, 10)}` : "") +
  " · steps with no output show as not run";

function funnel() {
  const box = document.getElementById("funnel");
  box.replaceChildren();
  stepNames.forEach((name, i) => {
    const statuses = rows.map(r => r.steps[i].status);
    // Training (partial) passes the other steps; the Split box counts the held-out test side only.
    const split = name === "Split";
    const passed = statuses.filter(s => s === "done" || ((s === "train" || s === "partial") && !split)).length;
    const notRun = statuses.every(s => s === "not-run");
    const bar = el("div", {class: "passbar"}); const fill = el("span");
    fill.style.width = notRun ? "0" : (100 * passed / Math.max(rows.length, 1)) + "%";
    bar.append(fill);
    box.append(el("div", {class: "stat"},
      el("span", {class: "v" + (notRun ? " none" : ""), text: notRun ? "–" : String(passed)}),
      el("span", {class: "k", text: name}),
      el("span", {class: "n", text: notRun ? "not run" : `${split ? "test side " : ""}of ${rows.length} PRs`}),
      bar, kinds(name)));
  });
}

function options(id, label, values) {
  const s = document.getElementById(id);
  s.append(el("option", {value: "", text: label}));
  for (const v of values) s.append(el("option", {value: v, text: v}));
  s.addEventListener("change", render);
}
options("f-repo", "All repos", [...new Set(rows.map(r => r.repo))]);
options("f-author", "All authors", [...new Set(rows.map(r => r.author_type))]);
options("f-split", "Any split", ["test", "train"]);
const SHOWN = ["done", "training", "partial", "stopped"];
options("f-step", "Any step", stepNames.flatMap(n => SHOWN.map(s => n + ": " + s)));
document.getElementById("f-q").addEventListener("input", render);

function matches(r) {
  const v = id => document.getElementById(id).value;
  if (v("f-repo") && r.repo !== v("f-repo")) return false;
  if (v("f-author") && r.author_type !== v("f-author")) return false;
  if (v("f-split") && r.split !== v("f-split")) return false;
  if (v("f-step")) {
    const [name, want] = v("f-step").split(": ");
    const step = r.steps.find(s => s.name === name);
    if (!step || step.status !== BY_LABEL[want]) return false;
  }
  const q = v("f-q").trim().toLowerCase();
  if (q && !(`#${r.number} ${r.title} ${r.tags.join(" ")} ${r.author}`.toLowerCase().includes(q))) return false;
  return true;
}

// Each field is what a step extracted or labeled; a field with no value names what the step needs to run.
function fieldList(fields, cls = "fields") {
  const dl = el("dl", {class: cls});
  for (const f of fields) {
    const dd = el("dd");
    if (f.value === null) {
      dd.append(el("span", {class: "needs", text: "not run" + (f.needs ? " · needs " + f.needs : "")}));
    } else if (Array.isArray(f.value)) {
      const ul = el("ul"); for (const v of f.value) ul.append(el("li", {text: v})); dd.append(ul);
    } else {
      dd.textContent = f.value;
    }
    dl.append(el("dt", {text: f.label}), dd);
  }
  return dl;
}

function stepBox(s) {
  return el("div", {class: "stepbox"}, el("h4", {text: s.name}),
    el("div", {class: "vb " + s.status}, el("i"), el("span", {text: STATUS[s.status] + " · " + s.summary})),
    s.fields.length ? fieldList(s.fields) : null, kinds(s.name));
}

// A case in full: each part opens to labeled text blocks; a long block scrolls inside its box.
function taskBox(t) {
  const part = (title, blocks) => {
    const d = el("details", {class: "taskpart"}, el("summary", {text: title}));
    for (const b of blocks) d.append(el("div", {class: "tlabel", text: b.label}), el("pre", {text: b.text}));
    return d;
  };
  return el("div", {class: "stepbox task"}, el("h4", {text: t.title}),
    part("What the agent gets", t.agent), part("What only the grader keeps", t.grader));
}

function roundBox(round) {
  const box = el("div", {class: "round"});
  const head = `Round ${round.index} · head ${round.head}` +
    (round.head_in_pr ? "" : " (force-pushed away)") +
    (round.diff_lines != null ? ` · ${round.diff_lines} diff lines` : "") +
    (round.skipped ? ` · skipped: ${round.skipped}` : "");
  box.append(el("h5", {text: head}));
  for (const c of round.comments) {
    const where = [c.kind, c.path ? `${c.path}:${c.line ?? ""}` : null, c.severity].filter(Boolean).join(" · ");
    box.append(el("div", {class: "comment"},
      el("div", {class: "who"}, tag(c.author_type), el("b", {text: c.author}), el("span", {class: "path", text: where}),
        c.dropped ? tag("dropped: " + c.dropped) : tag(c.screened ? "kept" : "eligible", "ok")),
      el("div", {class: "body", text: c.body}),
      c.trail.length ? fieldList(c.trail, "fields trail") : null));
  }
  return box;
}

const LANES = [["pr", "PR"], ["fix", "Fix case path"], ["review", "Review path"]];
function detail(r) {
  const td = el("td", {colspan: "6"});
  for (const [lane, title] of LANES) {
    const grid = el("div", {class: "stepgrid"});
    for (const s of r.steps.filter(s => s.lane === lane)) grid.append(stepBox(s));
    td.append(el("h3", {class: "lane", text: title}), grid);
  }
  if (r.tasks.length) {
    td.append(el("h3", {class: "lane", text: "Tasks: what the agent gets and what only the grader keeps"}));
    const grid = el("div", {class: "stepgrid"});
    for (const t of r.tasks) grid.append(taskBox(t));
    td.append(grid);
  }
  if (r.rounds.length) {
    td.append(el("h3", {class: "lane", text: "Review rounds: every comment and what each step decided"}));
    for (const round of r.rounds) td.append(roundBox(round));
  }
  return el("tr", {class: "detail"}, td);
}

function render() {
  const body = document.getElementById("rows");
  body.replaceChildren();
  const shown = rows.filter(matches);
  document.getElementById("count").textContent = `${shown.length} shown`;
  for (const r of shown) {
    const dots = el("div", {class: "dots"});
    for (const s of r.steps) {
      dots.append(el("i", {class: s.status, title: `${s.name}: ${STATUS[s.status]} · ${s.summary}`}));
    }
    const tags = el("td", {}, el("div", {class: "chips"}));
    const chips = tags.firstChild;
    chips.append(tag(r.author_type));
    if (r.split) chips.append(tag(r.split, r.split === "test" ? "ok" : ""));
    for (const t of r.tags) {
      const chip = tag(t, "warn");
      if (DATA.tag_meanings[t]) chip.title = DATA.tag_meanings[t];
      chips.append(chip);
    }
    if (r.related.length) chips.append(tag(`related ×${r.related.length}`));
    const caret = el("span", {class: "caret"});
    const link = r.url.startsWith("https://github.com/")
      ? el("a", {class: "pr", href: r.url, target: "_blank", rel: "noopener noreferrer", text: "#" + r.number})
      : el("span", {text: "#" + r.number});
    const tr = el("tr", {class: "case"},
      el("td", {}, caret, link, el("div", {class: "path", text: r.repo.split("/")[1]})),
      el("td", {text: r.title}), el("td", {class: "ev", text: r.author}),
      el("td", {class: "ev mono", style: "white-space:nowrap", text: r.merged_at}), tags, el("td", {}, dots));
    let open = null;
    tr.addEventListener("click", e => {
      if (e.target.tagName === "A") return;
      caret.classList.toggle("open");
      if (open) { open.remove(); open = null; } else { open = detail(r); tr.after(open); }
    });
    body.append(tr);
  }
}
document.getElementById("steps-head").title = stepNames.join(" → ");
document.getElementById("steps-head").textContent = "Steps (" + stepNames.length + ")";
funnel(); render();
</script>
</body>
</html>
"""
