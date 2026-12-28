"""Command line: ``python -m strands_evals.experimental.pr_datasets mine ...``."""

import argparse
import logging
import sys
from collections import Counter
from pathlib import Path
from typing import Literal

from .change2task import build_change2task_case, modern_base
from .environment import ContainerRuntime, check_environment, ensure_clone
from .fix_cases import (
    Fallback,
    FixCase,
    StatementGenerator,
    build_fix_case,
    check_case,
    judge_fix_case,
    problem_statement,
)
from .github import GitHubClient
from .judges import llm_judge
from .miner import mine_merged_prs
from .records import AuthorType, PullRequestRecord
from .review_comments import Labelers, ReviewLabels, acted_on_by_severity, label_record
from .statements import generate_statement
from .store import load_records, save_records
from .tagger import tag_records


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m strands_evals.experimental.pr_datasets")
    commands = parser.add_subparsers(dest="command", required=True)
    mine = commands.add_parser("mine", help="fetch merged PRs, tag them, and save one JSON file per PR")
    mine.add_argument("--repo", required=True, help="owner/name, e.g. strands-agents/evals")
    mine.add_argument("--limit", type=int, default=50)
    mine.add_argument("--path-prefix", help="keep only PRs that change a file under this path")
    mine.add_argument("--out", type=Path, required=True, help="directory to save records in")

    check = commands.add_parser(
        "env-check", help="build agent and grading images at pre-merge commits and run each commit's own tests"
    )
    check.add_argument("--store", type=Path, required=True, help="directory `mine` saved records in")
    check.add_argument("--repo", required=True)
    check.add_argument("--limit", type=int, default=10, help="newest N PRs by merge date")
    check.add_argument("--work", type=Path, required=True, help="directory for clones, build contexts and logs")
    check.add_argument("--runtime", default="docker", help="docker-compatible CLI, e.g. docker or finch")
    fix = commands.add_parser(
        "fix-cases", help="build fix-from-issue cases, check each with the reference fix and an empty patch"
    )
    fix.add_argument("--store", type=Path, required=True, help="directory `mine` saved records in")
    fix.add_argument("--repo", required=True)
    fix.add_argument("--limit", type=int, default=10, help="newest N PRs by merge date")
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
    review = commands.add_parser(
        "review-labels",
        help="split PRs into review rounds, then screen, label and link each reviewer comment (FineCR)",
    )
    review.add_argument("--store", type=Path, required=True, help="directory `mine` saved records in")
    review.add_argument("--repo", required=True)
    review.add_argument("--limit", type=int, default=20, help="newest N PRs by merge date")
    review.add_argument("--work", type=Path, required=True, help="directory for clones")
    review.add_argument("--out", type=Path, required=True, help="directory to save one JSON file per PR in")
    review.add_argument(
        "--model",
        help="Bedrock model ID for the screener, labeler and linker, run as an LLMDecisionModel. Without it, "
        "only rounds and the eligibility rule are computed. For System One backends, call label_record from Python.",
    )
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    if args.command == "env-check":
        return _env_check(args)
    if args.command == "fix-cases":
        return _fix_cases(args)
    if args.command == "review-labels":
        return _review_labels(args)
    new = mine_merged_prs(GitHubClient(), args.repo, args.limit, path_prefix=args.path_prefix)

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
        sys.stderr.write(f"no records for {args.repo} in {args.store}; run `mine` first\n")
        return 1
    runtime = ContainerRuntime(args.runtime)
    ran = 0
    for record in records:
        check = check_environment(record, args.work / "clones", args.work / "contexts", runtime)
        ran += check.tests_ran
        sys.stdout.write(
            f"PR {check.pr} at {check.start_sha[:12]}: grading exit {check.base_exit}, agent exit {check.agent_exit}\n"
        )
    sys.stdout.write(f"tests ran in both images for {ran} of {len(records)} PRs\n")
    return 0 if ran == len(records) else 1


def _fix_cases(args: argparse.Namespace) -> int:
    generate: StatementGenerator | None = None
    if args.statement_model:

        def generate(record: PullRequestRecord, source_patch: str) -> str:
            return generate_statement(record.title, record.body, source_patch, args.statement_model)

    records = [r for r in _newest(args.store, args.repo, limit=None) if args.statement_model or problem_statement(r)]
    records = records[: args.limit]
    if not records:
        sys.stderr.write(f"no records with a linked issue for {args.repo} in {args.store}; run `mine` first\n")
        return 1
    runtime = ContainerRuntime(args.runtime)
    clones, contexts = args.work / "clones", args.work / "contexts"
    fallback: Fallback | None = None
    if args.change2task:
        modern = modern_base(ensure_clone(records[0].repo, clones), args.modern_ref)
        sys.stdout.write(f"Change2Task modern base: {modern[:12]} ({args.modern_ref})\n")

        def fallback(
            record: PullRequestRecord, statement: str, source: Literal["issue", "generated"]
        ) -> FixCase | None:
            return build_change2task_case(record, statement, source, clones, contexts, runtime, modern_sha=modern)

    judges = {model_id: llm_judge(model_id) for model_id in args.judge_model}
    args.out.mkdir(parents=True, exist_ok=True)
    built = checked = eligible = modern_cases = 0
    for record in records:
        case = build_fix_case(record, clones, contexts, runtime, generate=generate, fallback=fallback)
        if case is None:
            continue
        built += 1
        modern_cases += case.construction != "pre-merge"
        if not check_case(case, runtime):
            continue
        checked += 1
        if judges:
            judge_fix_case(case, judges)
        eligible += case.test_set_eligible
        (args.out / f"{case.case_id}.json").write_text(case.model_dump_json(indent=2))
    sys.stdout.write(
        f"{len(records)} PRs: {built} became cases ({modern_cases} through Change2Task),"
        f" {checked} passed the reference and empty-patch check"
        f" and were saved in {args.out}; {eligible} are eligible for the held-out test set"
        f"{'' if args.judge_model else ' (none without --judge-model)'}\n"
    )
    return 0


def _review_labels(args: argparse.Namespace) -> int:
    records = _newest(args.store, args.repo, args.limit)
    if not records:
        sys.stderr.write(f"no records for {args.repo} in {args.store}; run `mine` first\n")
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


def _review_summary(results: list[ReviewLabels], out: Path, labeled: bool) -> str:
    rounds = [r for labels in results for r in labels.rounds]
    skipped = Counter(r.skipped for r in rounds if r.skipped)
    comments = [c for r in rounds if not r.skipped for c in r.comments]
    by_type: Counter[str] = Counter(_type(c.feedback.author.type) for c in comments)
    kept: Counter[str] = Counter(_type(c.feedback.author.type) for c in comments if c.kept)
    drops: Counter[str] = Counter(c.dropped for c in comments if c.dropped)
    lines = [
        f"saved {len(results)} PRs in {out}: {len(rounds)} review rounds, {len(rounds) - sum(skipped.values())} used",
        f"rounds skipped: {dict(skipped)}",
        f"comments in used rounds by author: {dict(by_type)}",
        f"{'kept' if labeled else 'eligible'} by author: {dict(kept)}",
        f"dropped: {dict(drops)}",
    ]
    if labeled:
        severity = acted_on_by_severity(results)
        lines.append(f"Strandly acted on / actionable by severity: {severity}")
    return "\n".join(lines) + "\n"


def _newest(store: Path, repo: str, limit: int | None) -> list[PullRequestRecord]:
    records = (r for r in load_records(store) if r.repo == repo)
    return sorted(records, key=lambda r: r.merged_at, reverse=True)[:limit]


def _summary(records: list[PullRequestRecord], out: Path) -> str:
    if not records:
        return f"no merged PRs matched; nothing new saved in {out}\n"
    comments: Counter[str] = Counter()
    for r in records:
        comments.update(_type(c.author.type) for c in r.review_comments)
        comments.update(_type(c.author.type) for c in r.issue_comments)
        comments.update(_type(v.author.type) for v in r.reviews if v.body.strip())
    lines = [
        f"saved {len(records)} PRs from {records[0].repo} in {out}",
        f"PR authors: {dict(Counter(_type(r.author.type) for r in records))}",
        f"comment authors: {dict(comments)}",
        f"PRs with a linked issue: {sum(1 for r in records if r.linked_issues)}",
        f"PRs with truncated lists: {sum(1 for r in records if r.truncated)}",
    ]
    return "\n".join(lines) + "\n"


def _type(author_type: AuthorType | None) -> str:
    return author_type.value if author_type else "untagged"


if __name__ == "__main__":
    raise SystemExit(main())
