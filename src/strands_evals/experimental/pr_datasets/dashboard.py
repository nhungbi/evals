"""A static HTML dashboard of mined PRs, their tags, and how far each got through the pipeline.

``build_dashboard`` reads the store and whatever step outputs exist (review labels, fix cases, review
cases, address-review cases) and writes one self-contained HTML file: open it in a browser, no server.
A step with no output directory shows as "not run". All PR and comment text is put in the page as JSON
and shown with ``textContent``, so nothing from GitHub is parsed as HTML.
"""

import json
from collections import Counter, defaultdict
from datetime import datetime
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
        {"kind": "DecisionModel", "for": "issue matching; right-or-wrong verdict", "to_convert": True},
    ],
    "Address-review cases": [
        {"kind": "Agent", "for": "RRSJ checklist"},
        {"kind": "DecisionModel", "for": "RRSJ requirement judge; push-back judge", "to_convert": True},
        {"kind": "container", "for": "resolution tests"},
    ],
}
"""What runs each step: every classification is a ``DecisionModel``; ``to_convert`` marks one the code still
runs as an Agent."""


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
    out.write_text(_PAGE.replace("__DATA__", _script_json(data)))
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
    status = "done" if decision.split == "test" else "partial"
    return _step("Split", status, f"{decision.split}: {decision.reason}", details)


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


_PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy"
      content="default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'">
<title>PR dataset pipeline</title>
<style>
:root { --bg:#fff; --text:#1f2328; --card:#f6f8fa; --border:#d0d7de; --muted:#59636e; --accent:#0969da;
        --ok:#1a7f37; --warn:#9a6700; --danger:#cf222e; --info:#0969da; --agent:#8250df; }
@media (prefers-color-scheme: dark) {
  :root { --bg:#0d1117; --text:#e6edf3; --card:#161b22; --border:#30363d; --muted:#9198a1; --accent:#4493f8;
          --ok:#3fb950; --warn:#d29922; --danger:#f85149; --info:#4493f8; --agent:#ab7df8; }
}
* { box-sizing: border-box; }
body { margin:0; font:14px/1.45 ui-sans-serif, system-ui, sans-serif; background:var(--bg); color:var(--text); }
header { padding:16px 20px 8px; }
h1 { font-size:18px; margin:0 0 4px; }
.muted { color:var(--muted); }
.funnel { display:flex; gap:8px; flex-wrap:wrap; padding:8px 20px; }
.stage { background:var(--card); color:var(--text); border:1px solid var(--border); border-radius:8px;
         padding:8px 12px; min-width:150px; }
.stage b { font-size:18px; display:block; }
.bar { height:4px; border-radius:2px; background:var(--border); margin-top:6px; overflow:hidden; }
.bar span { display:block; height:100%; background:var(--accent); }
.badges { margin-top:6px; }
.badge { display:inline-block; font-size:10.5px; border:1px solid; border-radius:8px; padding:0 6px;
         margin:0 3px 2px 0; background:var(--bg); }
.badge.DecisionModel { color:var(--info); border-color:var(--info); }
.badge.Agent { color:var(--agent); border-color:var(--agent); }
.badge.container { color:var(--warn); border-color:var(--warn); }
.badge.to-convert { border-style:dashed; }
.models-legend { padding:0 20px; font-size:12px; color:var(--muted); }
.filters { display:flex; gap:8px; flex-wrap:wrap; padding:8px 20px; align-items:center; }
select, input { font:inherit; background:var(--bg); color:var(--text); border:1px solid var(--border);
                border-radius:6px; padding:5px 8px; }
input[type=search] { min-width:220px; }
.wrap { padding:0 20px 24px; overflow-x:auto; }
table { border-collapse:collapse; width:100%; min-width:900px; }
th, td { text-align:left; padding:6px 8px; border-bottom:1px solid var(--border); vertical-align:top; }
td.nowrap { white-space:nowrap; }
th { font-size:12px; color:var(--muted); font-weight:600; position:sticky; top:0; background:var(--bg); }
tr.pr { cursor:pointer; }
tr.pr:hover td { background:var(--card); }
a { color:var(--accent); text-decoration:none; }
a:hover { text-decoration:underline; }
.chip { display:inline-block; font-size:11px; border:1px solid var(--border); border-radius:10px;
        padding:0 7px; margin:1px 2px 1px 0; color:var(--text); background:var(--bg); }
.chip.strandly { border-color:var(--info); color:var(--info); }
.chip.other_bot { border-color:var(--warn); color:var(--warn); }
.chip.tag { border-color:var(--danger); color:var(--danger); }
.chip.test { border-color:var(--ok); color:var(--ok); }
.steps { display:flex; gap:3px; }
.dot { width:14px; height:14px; border-radius:3px; border:1px solid var(--border); }
.dot.done { background:var(--ok); border-color:var(--ok); }
.dot.partial { background:var(--warn); border-color:var(--warn); }
.dot.skipped { background:var(--danger); border-color:var(--danger); }
.dot.not-run { background:transparent; border-style:dashed; }
.legend { display:flex; gap:12px; align-items:center; font-size:12px; color:var(--muted); }
.legend .dot { display:inline-block; vertical-align:middle; margin-right:4px; }
tr.detail td { background:var(--card); color:var(--text); }
.stepgrid { display:grid; grid-template-columns:repeat(auto-fill, minmax(230px, 1fr)); gap:8px; margin:4px 0 10px; }
.stepbox { border:1px solid var(--border); border-left-width:4px; border-radius:6px; padding:6px 8px;
           background:var(--bg); color:var(--text); }
.stepbox.done { border-left-color:var(--ok); } .stepbox.partial { border-left-color:var(--warn); }
.stepbox.skipped { border-left-color:var(--danger); } .stepbox.not-run { border-left-color:var(--border); }
.stepbox h4 { margin:0 0 2px; font-size:13px; }
.stepbox ul { margin:4px 0 0; padding-left:16px; font-size:12px; color:var(--muted); }
.round { margin:6px 0; }
.round h5 { margin:6px 0 2px; font-size:12px; }
.comment { font-size:12px; border-top:1px dashed var(--border); padding:4px 0; }
.comment .body { white-space:pre-wrap; color:var(--muted); }
</style>
</head>
<body>
<header>
  <h1>PR dataset pipeline</h1>
  <div class="muted" id="meta"></div>
</header>
<div class="funnel" id="funnel"></div>
<div class="models-legend">
  <span class="badge DecisionModel">DecisionModel</span>classifies ·
  <span class="badge DecisionModel to-convert">DecisionModel</span>classifies; the code still runs it as an Agent ·
  <span class="badge Agent">Agent</span>writes text or uses repo tools ·
  <span class="badge container">container</span>needs Docker or Finch
</div>
<div class="filters">
  <select id="f-repo" aria-label="Repository"></select>
  <select id="f-author" aria-label="Author type"></select>
  <select id="f-split" aria-label="Split"></select>
  <select id="f-step" aria-label="Step"></select>
  <input type="search" id="f-q" placeholder="Search title, number, tag" aria-label="Search">
  <span class="muted" id="count"></span>
  <span class="legend">
    <span><span class="dot done"></span>done</span>
    <span><span class="dot partial"></span>partial</span>
    <span><span class="dot skipped"></span>stopped</span>
    <span><span class="dot not-run"></span>not run</span>
  </span>
</div>
<div class="wrap"><table>
  <thead><tr>
    <th>PR</th><th>Title</th><th>Author</th><th>Merged</th><th>Tags</th><th id="steps-head">Steps</th>
  </tr></thead>
  <tbody id="rows"></tbody>
</table></div>
<script type="application/json" id="data">__DATA__</script>
<script>
const DATA = JSON.parse(document.getElementById("data").textContent);
const rows = DATA.rows;
const stepNames = rows.length ? rows[0].steps.map(s => s.name) : [];
const el = (tag, attrs = {}, ...kids) => {
  const n = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k === "text") n.textContent = v; else if (k === "class") n.className = v; else n.setAttribute(k, v);
  }
  for (const kid of kids) if (kid) n.append(kid);
  return n;
};
const chip = (text, cls = "") => el("span", {class: "chip " + cls, text});
function badges(name) {
  const models = DATA.step_models[name] || [];
  if (!models.length) return null;
  const box = el("div", {class: "badges"});
  for (const m of models) {
    const note = m.to_convert ? " (the code still runs it as an Agent)" : "";
    box.append(el("span", {class: "badge " + m.kind + (m.to_convert ? " to-convert" : ""), text: m.kind,
                           title: m.for + note}));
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
    const passed = statuses.filter(s => s === "done" || s === "partial").length;
    const notRun = statuses.every(s => s === "not-run");
    const stage = el("div", {class: "stage"},
      el("span", {class: "muted", text: name}),
      el("b", {text: notRun ? "–" : String(passed)}),
      el("span", {class: "muted", text: notRun ? "not run" : `of ${rows.length} PRs`}));
    const bar = el("div", {class: "bar"}); const fill = el("span");
    fill.style.width = notRun ? "0" : (100 * passed / Math.max(rows.length, 1)) + "%";
    bar.append(fill); stage.append(bar, badges(name) || ""); box.append(stage);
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
    grid.append(el("div", {class: "stepbox " + s.status}, el("h4", {text: s.name}),
      el("div", {text: s.summary}), s.details.length ? ul : null, badges(s.name)));
  }
  td.append(grid);
  const info = [];
  if (r.linked_issues.length) info.push("linked issues " + r.linked_issues.map(n => "#" + n).join(", "));
  if (r.related.length) info.push("related PRs " + r.related.map(n => "#" + n).join(", "));
  if (info.length) td.append(el("div", {class: "muted", text: info.join(" · ")}));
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
        chip(c.author_type, c.author_type), el("b", {text: c.author + " "}), el("span", {class: "muted", text: labels}),
        c.dropped
          ? el("span", {class: "chip tag", text: "dropped: " + c.dropped})
          : el("span", {class: "chip test", text: c.screened ? "kept" : "eligible"}),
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
    const steps = el("div", {class: "steps"});
    r.steps.forEach(s => steps.append(el("span", {class: "dot " + s.status, title: `${s.name}: ${s.summary}`})));
    const tags = el("td");
    tags.append(chip(r.author_type, r.author_type));
    if (r.split) tags.append(chip(r.split, r.split === "test" ? "test" : ""));
    for (const t of r.tags) tags.append(chip(t, "tag"));
    if (r.related.length) tags.append(chip(`related ×${r.related.length}`));
    const link = r.url.startsWith("https://github.com/")
      ? el("a", {href: r.url, target: "_blank", rel: "noopener noreferrer", text: "#" + r.number})
      : el("span", {text: "#" + r.number});
    const tr = el("tr", {class: "pr"},
      el("td", {}, link, el("div", {class: "muted", text: r.repo.split("/")[1]})),
      el("td", {text: r.title}), el("td", {text: r.author}), el("td", {class: "nowrap", text: r.merged_at}),
      tags, el("td", {}, steps));
    let open = null;
    tr.addEventListener("click", e => {
      if (e.target.tagName === "A") return;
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
