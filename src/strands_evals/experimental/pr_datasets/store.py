"""Save and load PR records as one JSON file per PR."""

from pathlib import Path

from .records import PullRequestRecord


def record_path(root: Path, repo: str, number: int) -> Path:
    owner, name = repo.split("/", 1)
    return root / f"{owner}__{name}" / f"pr-{number}.json"


def save_records(records: list[PullRequestRecord], root: Path) -> list[Path]:
    paths = []
    for record in records:
        path = record_path(root, record.repo, record.number)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(record.model_dump_json(indent=2))
        paths.append(path)
    return paths


def load_records(root: Path) -> list[PullRequestRecord]:
    return [PullRequestRecord.model_validate_json(p.read_text()) for p in sorted(root.glob("*/pr-*.json"))]
