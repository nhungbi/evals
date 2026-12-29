"""A static HTML dashboard of mined PRs, their tags, and how far each got through the pipeline.

``build_dashboard`` reads the store and whatever step outputs exist (review labels, fix cases, review
cases, address-review cases) and writes one self-contained HTML file: open it in a browser, no server.
A step with no output directory shows as "not run". The page uses the strands-evals UI's own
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
from .fix_cases import FixCase, is_test_path, problem_statement
from .quality import tag_case
from .records import PullRequestRecord
from .review_cases import ReviewCase
from .review_comments import ReviewLabels
from .splits import assign_splits
from .store import load_records

COMMENT_PREVIEW_CHARS = 280

STEP_MODELS: dict[str, list[dict[str, Any]]] = {
    "Fix case": [
        {"kind": "container", "for": "build and 3 reruns"},
        {"kind": "Agent", "for": "statement for a PR with no linked issue"},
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
    """The page's data: one row per PR with its tags and one entry per pipeline step."""
    by_pr = {
        "labels": _load(labels, ReviewLabels, lambda x: (x.repo, x.pr)),
        "fix": _load(fix_cases, FixCase, lambda x: (x.repo, x.pr)),
        "review": _load_many(review_cases, ReviewCase),
        "address": _load_many(address_cases, AddressCase),
    }
    splits = assign_splits(records, cutoff) if cutoff else {}
    rows = []
    for record in sorted(records, key=lambda r: r.merged_at, reverse=True):
        key = (record.repo, record.number)
        statement = problem_statement(record)
        statement_tags = tag_case(statement, "", [])[0] if statement else []
        steps = [
            _mined(record),
            _fix_precheck(record, statement),
            _fix_case(by_pr["fix"].get(key), given=fix_cases is not None),
            _rounds(by_pr["labels"].get(key), given=labels is not None),
            _cases("Review cases", by_pr["review"].get(key, []), review_cases is not None),
            _cases("Address-review cases", by_pr["address"].get(key, []), address_cases is not None),
            _split(splits.get(key), cutoff),
        ]
        fix = by_pr["fix"].get(key)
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
                "tags": sorted({*statement_tags, *(fix.tags if fix else [])}),
                "related": record.related_prs,
                "linked_issues": [i.number for i in record.linked_issues],
                "truncated": record.truncated,
                "split": splits[key].split if key in splits else None,
                "steps": steps,
                "rounds": _round_details(by_pr["labels"].get(key)),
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
        "rows": rows,
    }


# --- Steps: each is {name, status: done|partial|skipped|not-run, summary, details} ---------------


def _step(name: str, status: str, summary: str, details: list[str] | None = None) -> dict[str, Any]:
    return {"name": name, "status": status, "summary": summary, "details": details or []}


def _mined(record: PullRequestRecord) -> dict[str, Any]:
    details = [
        f"{len(record.files)} files, {len(record.commits)} commits, {len(record.reviews)} reviews",
        f"{len(record.review_comments)} inline comments, {len(record.issue_comments)} discussion comments",
    ]
    if record.truncated:
        details.append(f"lists cut off at the page limit: {', '.join(record.truncated)}")
    author = record.author.type.value if record.author.type else "untagged"
    return _step("Mined + tagged", "partial" if record.truncated else "done", f"author: {author}", details)


def _fix_precheck(record: PullRequestRecord, statement: str | None) -> dict[str, Any]:
    """What the file list says about a fix case, before any clone or container (an estimate)."""
    tests = [f for f in record.files if is_test_path(f)]
    sources = [f for f in record.files if not is_test_path(f)]
    checks = [
        ("linked issue in the same repo", statement is not None),
        ("changes source files", bool(sources)),
        ("changes test files", bool(tests)),
    ]
    missing = [name for name, ok in checks if not ok]
    details = [f"{'✓' if ok else '✗'} {name}" for name, ok in checks]
    details.append("From the file list only; the build step scopes it to the package directory.")
    if not missing:
        return _step("Fix pre-check", "done", "could become a fix case", details)
    if missing == ["linked issue in the same repo"] and sources and tests:
        return _step("Fix pre-check", "partial", "no linked issue: only with a generated statement", details)
    return _step("Fix pre-check", "skipped", "missing " + ", ".join(missing), details)


def _fix_case(case: FixCase | None, given: bool) -> dict[str, Any]:
    if not given:
        return _step("Fix case", "not-run", "no fix-cases output given")
    if case is None:
        return _step("Fix case", "skipped", "no case built (see the fix-cases log for why)")
    details = [
        f"start: {case.construction} at {case.start_sha[:12]}",
        f"{len(case.fail_to_pass)} fail-to-pass, {len(case.pass_to_pass)} pass-to-pass",
        f"statement from the {case.statement_source}",
        f"judges: {sum(v.passed for v in case.judge_verdicts)} of {len(case.judge_verdicts)} pass",
    ]
    if case.fidelity is not None:
        details.append(f"Change2Task fidelity {case.fidelity}")
    if case.leftover_hints:
        details.append(f"{len(case.leftover_hints)} leftover hints, first in {case.leftover_hints[0].path}")
    status = "done" if case.test_set_eligible else "partial"
    return _step("Fix case", status, "test-set eligible" if case.test_set_eligible else "training only", details)


def _rounds(labels: ReviewLabels | None, given: bool) -> dict[str, Any]:
    if not given:
        return _step("Review rounds", "not-run", "no review-labels output given")
    if labels is None or not labels.rounds:
        return _step("Review rounds", "skipped", "no review round")
    used = [r for r in labels.rounds if r.skipped is None]
    comments = [c for r in used for c in r.comments]
    if not used:
        reasons = Counter(r.skipped for r in labels.rounds)
        return _step("Review rounds", "skipped", "no used round", [f"skipped, {k}: {n}" for k, n in reasons.items()])
    # Dropped before screening (the eligibility rule) means there was nothing to label.
    if all(c.dropped and c.actionable is None and c.dropped != "labeling failed" for c in comments):
        dropped_all = Counter(c.dropped for c in comments)
        details = [f"dropped, {reason}: {n}" for reason, n in dropped_all.most_common()]
        return _step("Review rounds", "skipped", "no eligible comment", details)
    dropped = Counter(c.dropped for c in comments if c.dropped)
    labeled = any(c.actionable is not None for c in comments)
    acted = sum(len(kept) for _, kept in labels.acted_on())
    screened = sum(1 for c in comments if c.actionable is not None)
    details = [
        f"{_n(len(labels.rounds), 'round')}, {len(labels.rounds) - len(used)} skipped",
        f"{len(comments)} comments in used rounds",
        *(f"dropped, {reason}: {n}" for reason, n in dropped.most_common()),
    ]
    if not labeled:
        kept = sum(1 for c in comments if c.dropped is None)
        details.append("Not screened yet (run review-labels with --model).")
        summary = f"{_n(len(used), 'used round')}, {_n(kept, 'eligible comment')}"
        return _step("Review rounds", "partial", summary, details)
    return _step("Review rounds", "done" if acted else "skipped", f"{acted} acted-on of {screened} screened", details)


def _n(count: int, noun: str) -> str:
    return f"{count} {noun}{'' if count == 1 else 's'}"


def _cases(name: str, cases: list[Any], given: bool) -> dict[str, Any]:
    if not given:
        return _step(name, "not-run", "no output given")
    if not cases:
        return _step(name, "skipped", "no case")
    pushed = sum(getattr(c, "push_back", False) for c in cases)
    summary = f"{len(cases) - pushed} cases" + (f" + {pushed} push-back" if pushed else "")
    return _step(name, "done", summary, [c.case_id for c in cases])


def _split(decision: Any, cutoff: datetime | None) -> dict[str, Any]:
    if cutoff is None:
        return _step("Split", "not-run", "no --cutoff given")
    details = [f"kept with related PRs {decision.group}"] if len(decision.group) > 1 else []
    if decision.split == "train":
        return _step("Split", "partial", f"train: {decision.reason}", details)
    details.append("Its cases stay in training until a memorization check finds no strong contamination.")
    return _step("Split", "done", f"test side: {decision.reason}", details)


def _round_details(labels: ReviewLabels | None) -> list[dict[str, Any]]:
    if labels is None:
        return []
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
                }
                for c in r.comments
            ],
        }
        for r in labels.rounds
    ]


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
.done { color: var(--good); } .partial { color: var(--warn); } .skipped { color: var(--bad); }
.not-run { color: var(--ink3); }
.dots { display: flex; gap: 5px; padding-top: 4px; }
.dots i, .legend i { width: 10px; height: 10px; border-radius: 50%; background: currentColor; display: inline-block; }
.dots i.not-run, .legend i.not-run { background: none; border: 1.5px dashed var(--line); }
a.pr { color: var(--ink1); text-decoration: none; border-bottom: 1px dashed var(--line); }
a.pr:hover { color: var(--accent); border-bottom-color: var(--accent); }
.stepgrid { display: grid; grid-template-columns: repeat(auto-fill, minmax(240px, 1fr)); gap: 12px; }
.stepgrid { margin: 4px 0 14px; }
.stepbox { background: var(--card); border: 1px solid var(--hair); border-radius: var(--r); padding: 12px 14px; }
.stepbox h4, .round h5 {
  margin: 0 0 6px; color: var(--ink3); font: 600 11px var(--mono); letter-spacing: .1em; text-transform: uppercase;
}
.stepbox ul { margin: 6px 0 0; padding-left: 16px; font-size: 13px; color: var(--ink2); }
.round { margin: 14px 0 0; }
.comment { font-size: 13px; border-top: 1px solid var(--hair); padding: 8px 0; }
.comment .who { display: flex; flex-wrap: wrap; gap: 6px; align-items: center; }
.comment .body { white-space: pre-wrap; color: var(--ink2); margin-top: 4px; }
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
    <div class="ctl" style="margin-top:24px">
      <input class="find" type="search" id="f-q" placeholder="Search title, number, tag" aria-label="Search">
      <select class="find" id="f-repo" aria-label="Repository"></select>
      <select class="find" id="f-author" aria-label="Author type"></select>
      <select class="find" id="f-split" aria-label="Split"></select>
      <select class="find" id="f-step" aria-label="Step"></select>
      <span class="grow"></span>
      <span class="legend" style="margin:0">
        <span class="done"><i></i>done</span><span class="partial"><i></i>partial</span>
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
const STATUS = {"done": "done", "partial": "partial", "skipped": "stopped", "not-run": "not run"};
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
    const passed = statuses.filter(s => s === "done" || (s === "partial" && !split)).length;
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
options("f-step", "Any step", stepNames.flatMap(n => [n + ": done", n + ": partial", n + ": stopped"]));
document.getElementById("f-q").addEventListener("input", render);

function matches(r) {
  const v = id => document.getElementById(id).value;
  if (v("f-repo") && r.repo !== v("f-repo")) return false;
  if (v("f-author") && r.author_type !== v("f-author")) return false;
  if (v("f-split") && r.split !== v("f-split")) return false;
  if (v("f-step")) {
    const [name, want] = v("f-step").split(": ");
    const step = r.steps.find(s => s.name === name);
    if (!step || step.status !== (want === "stopped" ? "skipped" : want)) return false;
  }
  const q = v("f-q").trim().toLowerCase();
  if (q && !(`#${r.number} ${r.title} ${r.tags.join(" ")} ${r.author}`.toLowerCase().includes(q))) return false;
  return true;
}

function detail(r) {
  const td = el("td", {colspan: "6"});
  const grid = el("div", {class: "stepgrid"});
  for (const s of r.steps) {
    const ul = el("ul"); for (const d of s.details) ul.append(el("li", {text: d}));
    grid.append(el("div", {class: "stepbox"}, el("h4", {text: s.name}),
      el("div", {class: "vb " + s.status}, el("i"), el("span", {text: STATUS[s.status] + " · " + s.summary})),
      s.details.length ? ul : null, kinds(s.name)));
  }
  td.append(grid);
  const info = [];
  if (r.linked_issues.length) info.push("linked issues " + r.linked_issues.map(n => "#" + n).join(", "));
  if (r.related.length) info.push("related PRs " + r.related.map(n => "#" + n).join(", "));
  if (info.length) td.append(el("div", {class: "path", text: info.join(" · ")}));
  for (const round of r.rounds) {
    const box = el("div", {class: "round"});
    const head = `Round ${round.index} · head ${round.head}` +
      (round.head_in_pr ? "" : " (force-pushed away)") +
      (round.diff_lines != null ? ` · ${round.diff_lines} diff lines` : "") +
      (round.skipped ? ` · skipped: ${round.skipped}` : "");
    box.append(el("h5", {text: head}));
    for (const c of round.comments) {
      const labels = [c.kind, c.path ? `${c.path}:${c.line ?? ""}` : null, c.severity, c.criterion,
                      c.defect ? "defect" : null, c.link ? "link: " + c.link : null].filter(Boolean).join(" · ");
      box.append(el("div", {class: "comment"},
        el("div", {class: "who"}, tag(c.author_type), el("b", {text: c.author}),
          el("span", {class: "path", text: labels}),
          c.dropped ? tag("dropped: " + c.dropped) : tag(c.screened ? "kept" : "eligible", "ok")),
        el("div", {class: "body", text: c.body})));
    }
    td.append(box);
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
    for (const t of r.tags) chips.append(tag(t, "warn"));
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
