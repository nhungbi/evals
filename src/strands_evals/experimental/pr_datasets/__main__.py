"""Command line: ``python -m strands_evals.experimental.pr_datasets mine ...``."""

import argparse
import logging
import sys
from collections import Counter
from pathlib import Path

from .environment import ContainerRuntime, check_environment
from .github import GitHubClient
from .miner import mine_merged_prs
from .records import AuthorType, PullRequestRecord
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
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    if args.command == "env-check":
        return _env_check(args)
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
    records = sorted(
        (r for r in load_records(args.store) if r.repo == args.repo), key=lambda r: r.merged_at, reverse=True
    )[: args.limit]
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
