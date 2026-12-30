"""Command line: ``python -m strands_evals.experimental.pr_datasets mine ...``."""

import argparse
import json
import logging
import shutil
import subprocess
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Literal

from strands.decisions import DecisionModel

from ..._async import run_async
from .address_review import (
    AddressCase,
    Checklist,
    build_address_cases,
    derive_checklist,
    push_back_cases,
    resolution_tests,
)
from .change2task import build_change2task_case, modern_base
from .dashboard import build_dashboard
from .environment import ContainerRuntime, check_environment, ensure_clone
from .fix_cases import (
    FLAW_TAGS,
    Fallback,
    FixCase,
    StatementGenerator,
    build_fix_case,
    check_case,
    judge_fix_case,
    prepare_fix_case,
    problem_statement,
)
from .github import GitHubClient
from .judges import llm_judge
from .miner import mine_merged_prs
from .records import PullRequestRecord
from .reports import author_label, online_report
from .review_cases import (
    CommentJudge,
    Issue,
    ReviewCase,
    StructuredCall,
    adversarial_examples,
    agent_call,
    build_review_cases,
    check_judge,
    checkout,
    checkout_head,
    derive_issues,
    example_tree,
    load_crjudgebench,
)
from .review_comments import Labelers, ReviewLabels, label_record
from .splits import assign_splits, parse_cutoff
from .statements import generate_statement
from .store import load_records, save_records
from .tagger import tag_records


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m strands_evals.experimental.pr_datasets")
    commands = parser.add_subparsers(dest="command", required=True)
    mine = commands.add_parser("mine", help="fetch merged PRs, tag them, and save one JSON file per PR")
    mine.add_argument("--repo", required=True, help="owner/name, e.g. strands-agents/evals")
    mine.add_argument("--limit", type=_positive, default=50)
    mine.add_argument("--path-prefix", help="keep only PRs that change a file under this path")
    mine.add_argument("--out", type=Path, required=True, help="directory to save records in")

    check = commands.add_parser(
        "env-check", help="build agent and grading images at pre-merge commits and run each commit's own tests"
    )
    check.add_argument("--store", type=Path, required=True, help="directory `mine` saved records in")
    check.add_argument("--repo", required=True)
    check.add_argument("--limit", type=_positive, default=10, help="newest N PRs by merge date")
    check.add_argument("--work", type=Path, required=True, help="directory for clones, build contexts and logs")
    check.add_argument("--runtime", default="docker", help="docker-compatible CLI, e.g. docker or finch")
    fix = commands.add_parser(
        "fix-cases", help="build fix-from-issue cases, check each with the reference fix and an empty patch"
    )
    fix.add_argument("--store", type=Path, required=True, help="directory `mine` saved records in")
    fix.add_argument("--repo", required=True)
    fix.add_argument("--limit", type=_positive, default=10, help="newest N PRs by merge date")
    fix.add_argument("--work", type=Path, required=True, help="directory for clones, build contexts and logs")
    fix.add_argument("--out", type=Path, required=True, help="directory to save cases in, one JSON file each")
    fix.add_argument("--runtime", default="docker", help="docker-compatible CLI, e.g. docker or finch")
    fix.add_argument(
        "--judge-model",
        action="append",
        default=[],
        help="Bedrock model ID for a clarity and test-scope judge, run as an LLMDecisionModel; repeat for each "
        "judge (three in the plan). For System One backends, call judge_fix_case from Python.",
    )
    fix.add_argument(
        "--statement-model",
        help="Bedrock model ID that writes statements for PRs with no linked issue (training cases only)",
    )
    fix.add_argument(
        "--change2task",
        action="store_true",
        help="when a pre-merge commit doesn't build or run its tests, undo the PR on a modern base instead "
        "(L1 patch reversal, then L2 code mapping; L3 needs an agent and is Python-only)",
    )
    fix.add_argument(
        "--modern-ref",
        default="origin/HEAD",
        help="git ref to freeze as the Change2Task modern base, resolved once per run (default: the default branch)",
    )
    fix.add_argument(
        "--inputs-only",
        action="store_true",
        help="stop before the container: save each PR's start commit, environment, patches, statement and tags "
        "in OUT/inputs (needs no container runtime)",
    )
    review = commands.add_parser(
        "review-labels",
        help="split PRs into review rounds, then screen, label and link each reviewer comment (FineCR)",
    )
    review.add_argument("--store", type=Path, required=True, help="directory `mine` saved records in")
    review.add_argument("--repo", required=True)
    review.add_argument("--limit", type=_positive, default=20, help="newest N PRs by merge date")
    review.add_argument("--work", type=Path, required=True, help="directory for clones")
    review.add_argument("--out", type=Path, required=True, help="directory to save one JSON file per PR in")
    review.add_argument(
        "--model",
        help="Bedrock model ID for the screener, labeler and linker, run as an LLMDecisionModel. Without it, "
        "only rounds and the eligibility rule are computed. For System One backends, call label_record from Python.",
    )
    cases = commands.add_parser(
        "review-cases", help="build review cases (task type 2) from `review-labels` output, one per review round"
    )
    cases.add_argument("--store", type=Path, required=True, help="directory `mine` saved records in")
    cases.add_argument("--labels", type=_directory, required=True, help="directory `review-labels --model` wrote")
    cases.add_argument("--work", type=Path, required=True, help="directory for clones and checkouts")
    cases.add_argument("--out", type=Path, required=True, help="directory to save one JSON file per case in")
    cases.add_argument(
        "--model",
        help="Bedrock model ID that turns each case's comments into issues (FineCR stage 1, an agent) and labels each "
        "issue (as an LLMDecisionModel), once per case",
    )
    address = commands.add_parser(
        "address-cases",
        help="build address-review cases (task type 3) and push-back cases from `review-labels --model` output",
    )
    address.add_argument("--store", type=Path, required=True, help="directory `mine` saved records in")
    address.add_argument("--labels", type=_directory, required=True, help="directory `review-labels --model` wrote")
    address.add_argument("--work", type=Path, required=True, help="directory for clones, checkouts and test images")
    address.add_argument("--out", type=Path, required=True, help="directory to save one JSON file per case in")
    address.add_argument(
        "--model",
        help="Bedrock model ID that writes each case's requirement checklist (RRSJ stage 1, an agent), labels each "
        "requirement and checks the checklist on the developer's fix (as an LLMDecisionModel), once per case",
    )
    address.add_argument(
        "--runtime", help="docker-compatible CLI; with it, the linked commits' tests are validated as resolution tests"
    )
    dash = commands.add_parser(
        "dashboard", help="write one HTML page showing each mined PR, its tags and how far it got through each step"
    )
    dash.add_argument("--store", type=Path, required=True, help="directory `mine` saved records in")
    dash.add_argument("--out", type=Path, required=True, help="HTML file to write; open it in a browser")
    dash.add_argument("--labels", type=_directory, help="directory `review-labels` wrote")
    dash.add_argument("--fix-cases", type=_directory, help="directory `fix-cases` wrote")
    dash.add_argument("--review-cases", type=_directory, help="directory `review-cases` wrote")
    dash.add_argument("--address-cases", type=_directory, help="directory `address-cases` wrote")
    dash.add_argument("--cutoff", type=_cutoff, help="training cutoff for the split column, e.g. 2026-06-30")
    split = commands.add_parser(
        "split", help="assign each mined PR to the held-out test set or training, keeping related PRs together"
    )
    split.add_argument("--store", type=Path, required=True, help="directory `mine` saved records in")
    split.add_argument(
        "--cutoff",
        required=True,
        type=_cutoff,
        help="the evaluated model's training cutoff, e.g. 2026-06 or 2026-06-30; PRs opened, first committed "
        "and merged after it are test",
    )
    split.add_argument("--out", type=Path, required=True, help="JSON file for one decision per PR")
    judge = commands.add_parser(
        "judge-check",
        help="measure the right-or-wrong judge on CRJudgeBench rows or on wrong copies of review cases' comments",
    )
    source = judge.add_mutually_exclusive_group(required=True)
    source.add_argument("--crjudgebench", type=Path, help="a CRJudgeBench JSONL split, e.g. test.jsonl")
    source.add_argument("--cases", type=_directory, help="directory `review-cases` wrote")
    judge.add_argument(
        "--model",
        required=True,
        help="Bedrock model ID for the judge: the agent that reads the code and the LLMDecisionModel that decides",
    )
    judge.add_argument("--work", type=Path, required=True, help="directory for clones and checkouts")
    judge.add_argument("--limit", type=_positive, help="first N examples only")
    judge.add_argument("--out", type=Path, required=True, help="JSON file for the summary and each verdict")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    commands_by_name = {
        "mine": _mine,
        "env-check": _env_check,
        "fix-cases": _fix_cases,
        "review-labels": _review_labels,
        "review-cases": _review_cases,
        "address-cases": _address_cases,
        "split": _split,
        "dashboard": _dashboard,
        "judge-check": _judge_check,
    }
    return commands_by_name[args.command](args)


def _positive(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("must be 1 or more")
    return value


def _directory(text: str) -> Path:
    """An input directory that must exist, so a mistyped path isn't read as an empty step output."""
    path = Path(text)
    if not path.is_dir():
        raise argparse.ArgumentTypeError(f"no directory {text}")
    return path


def _cutoff(text: str) -> datetime:
    try:
        return parse_cutoff(text)
    except ValueError:
        raise argparse.ArgumentTypeError("use YYYY-MM, YYYY-MM-DD or an ISO time, e.g. 2026-06-30T12:00Z") from None


def _mine(args: argparse.Namespace) -> int:
    def save_page(page: list[PullRequestRecord]) -> None:
        # Saved as each page arrives, so a later failed page doesn't lose the ones before it.
        tag_records(page)
        save_records(page, args.out)

    new = mine_merged_prs(GitHubClient(), args.repo, args.limit, path_prefix=args.path_prefix, on_page=save_page)

    # Retag the whole store so related PRs are linked across runs.
    by_key = {(r.repo, r.number): r for r in load_records(args.out)}
    by_key.update({(r.repo, r.number): r for r in new})
    records = list(by_key.values())
    tag_records(records)
    save_records(records, args.out)

    sys.stdout.write(_summary(new, args.out))
    return 0


def _env_check(args: argparse.Namespace) -> int:
    records = _newest(args.store, args.repo, args.limit)
    if not records:
        return 1
    runtime = _runtime(args.runtime)
    if runtime is None:
        return 1
    ran = 0
    for record in records:
        try:
            check = check_environment(record, args.work / "clones", args.work / "contexts", runtime)
        except (subprocess.CalledProcessError, FileNotFoundError) as error:  # a git error or no pyproject.toml
            sys.stdout.write(f"PR {record.number}: skipped, {error}\n")
            continue
        ran += check.tests_ran
        note = f" ({check.error})" if check.error else ""
        sys.stdout.write(
            f"PR {check.pr} at {check.start_sha[:12]}: grading exit {check.base_exit},"
            f" agent exit {check.agent_exit}{note}\n"
        )
    sys.stdout.write(f"tests ran in both images for {ran} of {len(records)} PRs\n")
    return 0 if ran == len(records) else 1


def _fix_cases(args: argparse.Namespace) -> int:
    generate: StatementGenerator | None = None
    if args.statement_model:

        def generate(record: PullRequestRecord, source_patch: str) -> str:
            return generate_statement(record.title, record.body, source_patch, args.statement_model)

    newest = _newest(args.store, args.repo, limit=None)
    if not newest:
        return 1
    records = [r for r in newest if args.statement_model or problem_statement(r)][: args.limit]
    if not records:
        sys.stderr.write(f"no records with a linked issue for {args.repo} in {args.store}; run `mine` first\n")
        return 1
    runtime: ContainerRuntime | None = None
    if not args.inputs_only and (runtime := _runtime(args.runtime)) is None:
        return 1
    clones, contexts = args.work / "clones", args.work / "contexts"
    fallback: Fallback | None = None
    if args.change2task and runtime is not None:
        modern = modern_base(ensure_clone(records[0].repo, clones), args.modern_ref)
        sys.stdout.write(f"Change2Task modern base: {modern[:12]} ({args.modern_ref})\n")

        def fallback(
            record: PullRequestRecord, statement: str, source: Literal["issue", "generated"]
        ) -> FixCase | None:
            return build_change2task_case(record, statement, source, clones, contexts, runtime, modern_sha=modern)

    judges = {model_id: llm_judge(model_id) for model_id in args.judge_model}
    inputs_dir = args.out / "inputs"
    inputs_dir.mkdir(parents=True, exist_ok=True)
    built = checked = eligible = flagged = modern_cases = failed = ready = 0
    for record in records:
        inputs, case = None, None
        try:
            inputs = prepare_fix_case(record, clones, contexts, generate)
            ready += inputs.skipped is None
            if runtime is not None:
                case = build_fix_case(record, clones, contexts, runtime, fallback=fallback, inputs=inputs)
        except (subprocess.CalledProcessError, FileNotFoundError) as error:  # one PR's git error ends only that PR
            logging.warning("repo=<%s>, pr=<%d> | skipped: %s", record.repo, record.number, error)
            failed += 1
            if inputs is not None:
                inputs.skipped = f"failed with an error: {error}"
        if inputs is not None:
            name = f"{record.repo.replace('/', '__')}-pr-{record.number}.json"
            (inputs_dir / name).write_text(inputs.model_dump_json(indent=2))
        if case is None or runtime is None:
            continue
        built += 1
        modern_cases += case.construction != "pre-merge"
        if not check_case(case, runtime):
            continue
        checked += 1
        if judges:
            judge_fix_case(case, judges)
        eligible += case.test_set_eligible
        flagged += case.test_set_eligible and not FLAW_TAGS.isdisjoint(case.tags)
        (args.out / f"{case.case_id}.json").write_text(case.model_dump_json(indent=2))
    if runtime is None:
        sys.stdout.write(
            f"{len(records)} PRs: {ready} reach the container step, {len(records) - ready - failed} stop before it,"
            f" {failed} failed with an error; each PR's inputs are in {inputs_dir}\n"
        )
        return 0
    note = (
        f", {flagged} of them with a flaw tag (reported apart)" if args.judge_model else " (none without --judge-model)"
    )
    sys.stdout.write(
        f"{len(records)} PRs: {built} became cases ({modern_cases} through Change2Task, {failed} failed with an error),"
        f" {checked} passed the reference and empty-patch check"
        f" and were saved in {args.out}; {eligible} are eligible for the held-out test set{note}\n"
    )
    return 0


def _review_labels(args: argparse.Namespace) -> int:
    records = _newest(args.store, args.repo, args.limit)
    if not records:
        return 1
    labelers = None
    if args.model:
        model = llm_judge(args.model)
        labelers = Labelers(screener=model, classifier=model, linker=model)
    args.out.mkdir(parents=True, exist_ok=True)
    results: list[ReviewLabels] = []
    for record in records:
        labels = label_record(record, args.work / "clones", labelers)
        results.append(labels)
        (args.out / f"pr-{record.number}.json").write_text(labels.model_dump_json(indent=2))
    sys.stdout.write(_review_summary(results, args.out, labeled=labelers is not None))
    return 0


def _review_cases(args: argparse.Namespace) -> int:
    records = {(r.repo, r.number): r for r in load_records(args.store)}
    if not records:
        sys.stderr.write(f"no records in {args.store}; run `mine` first\n")
        return 1
    call = agent_call(args.model) if args.model else None
    labeler = llm_judge(args.model) if args.model else None
    args.out.mkdir(parents=True, exist_ok=True)
    built = failed = left_out = 0
    for path in sorted(args.labels.glob("*.json")):
        labels = ReviewLabels.model_validate_json(path.read_text())
        record = records.get((labels.repo, labels.pr))
        if record is None:
            sys.stderr.write(f"no record for {labels.repo}#{labels.pr} in {args.store}; skipped\n")
            continue
        for case in build_review_cases(labels, record, args.work / "clones"):
            if call is not None and labeler is not None:
                tree = checkout(case, args.work / "clones", args.work / "checkouts" / case.case_id)
                try:
                    case.issues, case.process_issues = _derive(call, labeler, case, tree)
                except Exception as error:  # one case's bad issue list or failed call doesn't end the run
                    logging.warning("case=<%s> | no issue list, skipped: %s", case.case_id, error)
                    failed += 1
                    continue
                left_out += len(case.process_issues)
            (args.out / f"{case.case_id}.json").write_text(case.model_dump_json(indent=2))
            built += 1
    note = f"; {failed} skipped with no issue list" if failed else ""
    note += f"; issues left out as requests about the PR itself: {left_out}" if left_out else ""
    sys.stdout.write(
        f"saved {built} review cases in {args.out}{note}{'' if call else ' (no issues without --model)'}\n"
    )
    return 0


def _address_cases(args: argparse.Namespace) -> int:
    records = {(r.repo, r.number): r for r in load_records(args.store)}
    if not records:
        sys.stderr.write(f"no records in {args.store}; run `mine` first\n")
        return 1
    call = agent_call(args.model) if args.model else None
    judge = llm_judge(args.model) if args.model else None
    runtime = None
    if args.runtime and (runtime := _runtime(args.runtime)) is None:
        return 1
    args.out.mkdir(parents=True, exist_ok=True)
    counts: Counter[str] = Counter()
    for path in sorted(args.labels.glob("*.json")):
        labels = ReviewLabels.model_validate_json(path.read_text())
        record = records.get((labels.repo, labels.pr))
        if record is None:
            sys.stderr.write(f"no record for {labels.repo}#{labels.pr} in {args.store}; skipped\n")
            continue
        # Resolution tests (image builds and reruns) come after the checklist, so a case that gets none costs none.
        for case in build_address_cases(labels, record, args.work / "clones"):
            if call is not None and judge is not None:
                tree = checkout_head(
                    case.repo, case.head_sha, args.work / "clones", args.work / "checkouts" / case.case_id
                )
                try:
                    checklist = _checklist(call, judge, case, tree)
                except Exception as error:  # one case's bad checklist or failed call doesn't end the run
                    logging.warning("case=<%s> | no checklist, skipped: %s", case.case_id, error)
                    counts["skipped with no checklist"] += 1
                    continue
                case.requirements, case.process_requirements, case.unaddressed_requirements = checklist
                counts["requirements left out as about the PR itself"] += len(checklist.process)
                counts["requirements the developer didn't do, left out"] += len(checklist.unaddressed)
            if runtime is not None and case.developer_test_patch:
                clone = ensure_clone(case.repo, args.work / "clones")
                case.resolution_tests = resolution_tests(
                    case, record, clone, case.developer_test_patch, args.work / "tests", runtime
                )
            counts["cases"] += 1
            counts["with resolution tests"] += case.resolution_tests is not None
            for c in [case, *push_back_cases(case)]:
                counts["push-back"] += c.push_back
                (args.out / f"{c.case_id}.json").write_text(c.model_dump_json(indent=2))
    sys.stdout.write(f"saved in {args.out}: {dict(counts)}{'' if call else ' (no checklists without --model)'}\n")
    return 0


def _checklist(call: StructuredCall, judge: DecisionModel, case: AddressCase, tree: Path) -> Checklist:
    return run_async(lambda: derive_checklist(call, judge, case, tree))


def _derive(
    call: StructuredCall, labeler: DecisionModel, case: ReviewCase, tree: Path
) -> tuple[list[Issue], list[Issue]]:
    return run_async(lambda: derive_issues(call, labeler, case, tree))


def _dashboard(args: argparse.Namespace) -> int:
    count = build_dashboard(
        args.store, args.out, args.labels, args.fix_cases, args.review_cases, args.address_cases, args.cutoff
    )
    if not count:
        sys.stderr.write(f"no records in {args.store}; run `mine` first\n")
        return 1
    sys.stdout.write(f"wrote {count} PRs to {args.out.resolve()}\n")
    return 0


def _split(args: argparse.Namespace) -> int:
    records = load_records(args.store)
    if not records:
        sys.stderr.write(f"no records in {args.store}; run `mine` first\n")
        return 1
    decisions = assign_splits(records, args.cutoff)
    rows = [d.model_dump() for _, d in sorted(decisions.items())]
    args.out.write_text(json.dumps(rows, indent=2))
    counts = Counter((d.repo, d.split) for d in decisions.values())
    reasons = Counter(
        "held back by a related PR" if d.reason.startswith("related") else d.reason for d in decisions.values()
    )
    sys.stdout.write(
        f"saved {len(rows)} decisions in {args.out}\nby repo and split: {dict(counts)}\nreasons: {dict(reasons)}\n"
    )
    return 0


def _judge_check(args: argparse.Namespace) -> int:
    if args.crjudgebench:
        examples = load_crjudgebench(args.crjudgebench)
    else:
        cases = [ReviewCase.model_validate_json(p.read_text()) for p in sorted(args.cases.glob("*.json"))]
        examples = [e for case in cases for e in adversarial_examples(case)]
    examples = examples[: args.limit]
    clones, trees = args.work / "clones", args.work / "trees"
    judge = CommentJudge(investigator=agent_call(args.model), decider=llm_judge(args.model))
    check, verdicts = run_async(lambda: check_judge(judge, examples, lambda e: example_tree(e, clones, trees)))
    args.out.write_text(
        json.dumps(
            {
                "summary": check.model_dump(),
                "verdicts": [
                    {
                        "example_id": e.example_id,
                        "kind": e.kind,
                        "label": e.label,
                        "needs_check": e.needs_check,
                        **(v.model_dump() if v else {"error": True}),
                    }
                    for e, v in zip(examples, verdicts, strict=True)
                ],
            },
            indent=2,
        )
    )
    sys.stdout.write(f"{check.model_dump_json(indent=2)}\n")
    if verdicts and all(v is None for v in verdicts):
        sys.stderr.write("every judge call failed (check Bedrock credentials and the model ID); no result\n")
        return 1
    if not check.examples:
        sys.stderr.write("no example has a confirmed label (only unchecked location copies); no result\n")
        return 1
    return 0


def _runtime(executable: str) -> ContainerRuntime | None:
    """A container runtime, or None after saying so on stderr when ``executable`` isn't installed."""
    if shutil.which(executable) is None:
        sys.stderr.write(f"{executable} not found; install it or pass --runtime with docker or finch\n")
        return None
    return ContainerRuntime(executable)


def _review_summary(results: list[ReviewLabels], out: Path, labeled: bool) -> str:
    rounds = [r for labels in results for r in labels.rounds]
    skipped = Counter(r.skipped for r in rounds if r.skipped)
    comments = [c for r in rounds if not r.skipped for c in r.comments]
    by_type: Counter[str] = Counter(author_label(c.feedback.author.type) for c in comments)
    kept: Counter[str] = Counter(author_label(c.feedback.author.type) for c in comments if c.kept)
    drops: Counter[str] = Counter(c.dropped for c in comments if c.dropped)
    lines = [
        f"saved {len(results)} PRs in {out}: {len(rounds)} review rounds, {len(rounds) - sum(skipped.values())} used",
        f"rounds skipped: {dict(skipped)}",
        f"comments in used rounds by author: {dict(by_type)}",
        f"{'kept' if labeled else 'eligible'} by author: {dict(kept)}",
        f"dropped: {dict(drops)}",
    ]
    if labeled:
        online = online_report(results)
        severity = {k: (v.acted_on, v.actionable) for k, v in online.strandly_by_severity.items()}
        lines.append(f"Strandly acted on / actionable by severity: {severity}")
        if online.strandly_compliance:
            lines.append(f"Strandly compliance: {online.strandly_compliance.model_dump()}")
    return "\n".join(lines) + "\n"


RENAMED_REPOS = {"strands-agents/sdk-python": "strands-agents/harness-sdk"}
"""Old names GitHub still redirects (lower case); the miner saves the current name."""


def _newest(store: Path, repo: str, limit: int | None) -> list[PullRequestRecord]:
    """The newest ``repo`` records by merge date, matching the name in any case or by an old name; says on
    stderr which repos the store has when none match."""
    stored = load_records(store)
    wanted = RENAMED_REPOS.get(repo.lower(), repo.lower())
    records = [r for r in stored if r.repo.lower() == wanted]
    if not records:
        has = ", ".join(sorted({r.repo for r in stored})) or "no records"
        sys.stderr.write(f"no records for {repo} in {store} (it has {has}); run `mine` first\n")
    return sorted(records, key=lambda r: r.merged_at, reverse=True)[:limit]


def _summary(records: list[PullRequestRecord], out: Path) -> str:
    if not records:
        return f"no merged PRs matched; nothing new saved in {out}\n"
    comments: Counter[str] = Counter()
    for r in records:
        comments.update(author_label(c.author.type) for c in r.review_comments)
        comments.update(author_label(c.author.type) for c in r.issue_comments)
        comments.update(author_label(v.author.type) for v in r.reviews if v.body.strip())
    lines = [
        f"saved {len(records)} PRs from {records[0].repo} in {out}",
        f"PR authors: {dict(Counter(author_label(r.author.type) for r in records))}",
        f"comment authors: {dict(comments)}",
        f"PRs with a linked issue: {sum(1 for r in records if r.linked_issues)}",
        f"PRs with truncated lists: {sum(1 for r in records if r.truncated)}",
    ]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    raise SystemExit(main())
