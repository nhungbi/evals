"""Container environments for a PR's start commit: one for the agent, one for grading.

The base image holds the repo at the start commit with its test environment installed, and
is what grading runs in. The agent image starts from it, removes the hidden files and
rebuilds the repo as one fresh commit, so no history or hidden test is reachable.

Dependencies are pinned by date: ``UV_EXCLUDE_NEWER`` makes uv ignore any package uploaded after
the start commit, the same idea as SWE-bench-Live's pip proxy. Hatch installs with pip unless told
otherwise, which ignores that variable, so ``HATCH_ENV_TYPE_VIRTUAL_UV_PATH`` makes it use uv for
environments that don't set ``installer`` themselves. The network denylist maps code hosts to
``0.0.0.0`` at run time; build steps keep full access, since setup is trusted.
"""

import hashlib
import logging
import re
import shlex
import subprocess
import tempfile
import uuid
from datetime import datetime
from pathlib import Path

from pydantic import BaseModel, Field

from .records import PullRequestRecord

logger = logging.getLogger(__name__)

DENIED_HOSTS = (
    "github.com",
    "www.github.com",
    "raw.githubusercontent.com",
    "codeload.github.com",
    "api.github.com",
    "objects.githubusercontent.com",
    "gitlab.com",
    "www.gitlab.com",
    "gitlab.alpinelinux.org",
    "gitee.com",
    "www.gitee.com",
    "raw.gitee.com",
    "bitbucket.org",
    "www.bitbucket.org",
    "api.bitbucket.org",
    "codeberg.org",
    "www.codeberg.org",
    "gitcode.com",
    "www.gitcode.com",
    "raw.gitcode.com",
    "coding.net",
    "e.coding.net",
    "huggingface.co",
    "www.huggingface.co",
    "hf.co",
    "www.hf.co",
    "hf-mirror.com",
    "www.hf-mirror.com",
    "githubusercontent.com",
    "patch-diff.githubusercontent.com",
    "gist.githubusercontent.com",
    "gist.github.com",
    "uploads.github.com",
)
"""Code hosts blocked while the agent works and while grading.

SWE-Bench Pro Verified's ``network_policy.py`` (open-compass/AgentCompass), plus GitHub hosts it leaves
out: ``patch-diff.githubusercontent.com`` serves any PR's full diff, and gists and uploads can hold
code. Name mapping blocks only these exact names and misses mirrors, proxies and direct IP access;
the answer-leakage evaluator, which also matches subdomains, is the backstop.
"""

PACKAGE_DIRS = ("strands-py", ".")
"""Where to look for the package's pyproject.toml, first match wins."""

VERSION_TAGS = {"strands-py": "python/v*", ".": "v*"}
"""Release tag pattern per package dir. Both pilot packages take their version from git tags,
which a tree without ``.git`` lacks, so the version is passed in as a pretend version."""

REPO_DIR = "/app"

TIMED_OUT = 124
"""Exit code ``ContainerRuntime.run`` returns when a run timed out, as coreutils ``timeout`` does."""

BUILD_FAILED = -1
"""Exit code ``EnvironmentCheck`` records for an image that was not built or did not build."""

RUNNER_USER = "runner"
"""Unprivileged account that grading runs tests as. It owns the repo and the test environment, so it
only keeps code under test away from system files; a fresh container per run is the isolation."""

_GIT_IDENTITY = "-c user.name=pr-datasets -c user.email=pr-datasets@localhost"


class EnvironmentSpec(BaseModel):
    """Everything needed to build the two images for one start commit.

    Attributes:
        start_date: Commit date of ``start_sha``; packages uploaded after it are ignored.
        package_dir: Directory of the package's pyproject.toml, relative to the repo root.
        hidden_paths: Repo-relative paths removed from the agent image, e.g. the PR's test files.
        variant: Set when the tree is ``start_sha`` with changes, e.g. a Change2Task task state, so
            tasks on the same commit get their own image tags.
        image_ids: Image ID per tag once built, so a frozen image can be found again.
        installed: Package versions installed in the test environment, ``name -> version``.
    """

    repo: str
    start_sha: str
    start_date: datetime
    package_dir: str = "."
    version: str = "0.0.0"
    python: str = "3.12"
    hidden_paths: list[str] = Field(default_factory=list)
    variant: str = ""
    image_ids: dict[str, str] = Field(default_factory=dict)
    installed: dict[str, str] = Field(default_factory=dict)

    @property
    def base_tag(self) -> str:
        return self._tag("base")

    @property
    def agent_tag(self) -> str:
        return self._tag("agent")

    def _tag(self, image: str) -> str:
        variant = f"-{self.variant.lower()}" if self.variant else ""
        if image == "agent" and self.hidden_paths:
            # Images that hide different files get different tags, so env-check (which hides nothing)
            # can't replace a case's agent image with one that still has its hidden tests.
            variant += "-h" + hashlib.sha256("\0".join(sorted(self.hidden_paths)).encode()).hexdigest()[:8]
        return f"pr-datasets/{self.repo.replace('/', '__').lower()}:{self.start_sha[:12]}{variant}-{image}"

    @property
    def test_command(self) -> str:
        return f"cd {shlex.quote(self.workdir)} && hatch test -py {self.python}"

    @property
    def workdir(self) -> str:
        return REPO_DIR if self.package_dir == "." else f"{REPO_DIR}/{self.package_dir}"


def patch_paths(patch: str) -> list[str]:
    """Every path a git patch touches, old and new names of a rename included.

    From ``git apply --numstat -z``, which gives a renamed file's new name (the one ``--exclude``
    matches) and handles spaces and quoted names; ``rename from`` lines add the old names. A patch git
    can't parse falls back to its ``diff --git`` headers (and won't apply in grading anyway).
    """
    with tempfile.TemporaryDirectory() as tmp:
        numstat = subprocess.run(
            ["git", "apply", "--numstat", "-z", "-"], input=patch, capture_output=True, text=True, cwd=tmp
        )
    paths = [entry.split("\t", 2)[2] for entry in numstat.stdout.split("\0") if entry.count("\t") >= 2]
    if numstat.returncode != 0:  # not a patch git can parse: read the headers instead
        paths = re.findall(r"^diff --git a/\S+ b/(\S+)$", patch, flags=re.MULTILINE)
    return sorted({*paths, *re.findall(r"^rename from (.+)$", patch, flags=re.MULTILINE)})


_FETCHED: set[Path] = set()
"""Clones fetched by this process."""


def ensure_clone(repo: str, clones: Path) -> Path:
    """Clone ``repo`` without blobs into ``clones`` once, or fetch new commits into an existing clone.

    An existing clone is fetched once per process. A failed fetch only warns: the clone still has every
    commit it had, and ``ensure_commit`` fetches a missing one by name.
    """
    path = clones / repo.replace("/", "__")
    if path.exists():
        if path.resolve() not in _FETCHED:
            fetched = subprocess.run(
                ["git", "-C", str(path), "fetch", "--quiet", "origin"], capture_output=True, text=True
            )
            if fetched.returncode != 0:
                logger.warning(
                    "clone=<%s>, error=<%s> | fetch failed; using the clone as it is", path, fetched.stderr.strip()
                )
            else:
                _FETCHED.add(path.resolve())
    else:
        clones.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            [
                "git",
                "clone",
                "--quiet",
                "--filter=blob:none",
                "--no-checkout",
                f"https://github.com/{repo}.git",
                str(path),
            ],
            check=True,
        )
    return path


def ensure_commit(clone: Path, sha: str) -> None:
    """Fetch ``sha`` by name if no branch has it, e.g. a PR base that was later rewritten."""
    found = subprocess.run(["git", "-C", str(clone), "cat-file", "-e", f"{sha}^{{commit}}"], capture_output=True)
    if found.returncode != 0:
        _git(clone, "fetch", "--quiet", "origin", sha)


def pre_merge_sha(clone: Path, merge_sha: str) -> str:
    """The merge commit's first parent: the base branch just before the PR landed."""
    return _git(clone, "rev-parse", f"{merge_sha}^1").strip()


def pr_start_sha(clone: Path, record: PullRequestRecord) -> str | None:
    """``pre_merge_sha`` of the PR's merge commit, or None if it has none or the diff from there misses a file
    the PR changed: after a rebase merge the first parent is the PR's own second-to-last commit, which
    already holds part of the fix. A truncated file list isn't checked."""
    if record.merge_commit_sha is None:
        return None
    start = pre_merge_sha(clone, record.merge_commit_sha)
    if record.files and "files" not in record.truncated:
        changed = _git(clone, "diff", "--name-only", "-z", "--no-renames", start, record.merge_commit_sha)
        if not set(record.files) <= set(changed.split("\0")):
            return None
    return start


def commit_date(clone: Path, sha: str) -> datetime:
    return datetime.fromisoformat(_git(clone, "show", "-s", "--format=%cI", sha).strip())


def package_version(clone: Path, sha: str, package_dir: str) -> str:
    """Version from the newest release tag reachable from ``sha``, or ``0.0.0`` if there is none."""
    pattern = VERSION_TAGS.get(package_dir, "v*")
    found = subprocess.run(
        ["git", "-C", str(clone), "describe", "--tags", "--abbrev=0", "--match", pattern, sha],
        capture_output=True,
        text=True,
    )
    if found.returncode != 0:
        return "0.0.0"
    return found.stdout.strip().rsplit("v", 1)[-1]


def export_tree(clone: Path, sha: str, dest: Path) -> None:
    """Write the files tracked at ``sha`` into ``dest``, with no ``.git``."""
    dest.mkdir(parents=True, exist_ok=True)
    archive = subprocess.run(["git", "-C", str(clone), "archive", sha], check=True, capture_output=True)
    subprocess.run(["tar", "-x", "-C", str(dest)], input=archive.stdout, check=True)


def find_package_dir(tree: Path, candidates: tuple[str, ...] = PACKAGE_DIRS) -> str:
    for candidate in candidates:
        if (tree / candidate / "pyproject.toml").is_file():
            return candidate
    raise FileNotFoundError(f"no pyproject.toml in any of {candidates} under {tree}")


def spec_for(
    clone: Path, repo: str, sha: str, tree: Path, hidden_paths: list[str] | None = None, variant: str = ""
) -> EnvironmentSpec:
    package_dir = find_package_dir(tree)
    return EnvironmentSpec(
        repo=repo,
        start_sha=sha,
        start_date=commit_date(clone, sha),
        package_dir=package_dir,
        version=package_version(clone, sha, package_dir),
        hidden_paths=hidden_paths or [],
        variant=variant,
    )


def base_dockerfile(spec: EnvironmentSpec) -> str:
    """The grading image's Dockerfile.

    The pretend version is the generic form, so it also applies to any dependency built from an sdist that
    reads its version with setuptools-scm. The per-distribution ``..._FOR_<DIST>`` form can't be used:
    hatch-vcs doesn't pass the project name to setuptools-scm, so that form never matches the repo itself.
    """
    return f"""\
FROM python:{spec.python}-slim
RUN apt-get update && apt-get install -y --no-install-recommends git && rm -rf /var/lib/apt/lists/*
ENV UV_EXCLUDE_NEWER={spec.start_date.isoformat()} PIP_DISABLE_PIP_VERSION_CHECK=1 \\
    SETUPTOOLS_SCM_PRETEND_VERSION={spec.version} VCS_VERSIONING_PRETEND_VERSION={spec.version} \\
    HATCH_DATA_DIR=/opt/hatch HATCH_ENV_TYPE_VIRTUAL_UV_PATH=/usr/local/bin/uv
RUN pip install --no-cache-dir uv && uv pip install --system hatch
COPY repo {REPO_DIR}
WORKDIR {spec.workdir}
RUN hatch env create hatch-test.py{spec.python}
RUN {_fresh_commit()}
RUN useradd -m {RUNNER_USER} && chown -R {RUNNER_USER} {REPO_DIR} /opt/hatch
"""


def agent_dockerfile(spec: EnvironmentSpec) -> str:
    remove = f"rm -rf -- {' '.join(shlex.quote(p) for p in spec.hidden_paths)} && " if spec.hidden_paths else ""
    return f"""\
FROM {spec.base_tag}
RUN cd {REPO_DIR} && {remove}rm -rf .git && {_fresh_commit()} && chown -R {RUNNER_USER} {REPO_DIR}
"""


def _fresh_commit() -> str:
    """One commit holding every file, hooks off; ``--force`` keeps tracked files that match .gitignore.

    ``safe.directory``: in the agent image root makes this commit in a tree the base image gave the runner,
    which git otherwise refuses (exit 128, "dubious ownership").
    """
    git = f"git -C {REPO_DIR} -c safe.directory={REPO_DIR}"
    return (
        f"{git} init -q && {git} config core.hooksPath /dev/null"
        f" && {git} add -A --force && {git} {_GIT_IDENTITY} commit -q -m 'start state'"
    )


def write_contexts(spec: EnvironmentSpec, out: Path) -> tuple[Path, Path]:
    """Write the Dockerfiles for ``out/base`` (which holds the tree in ``repo/``) and ``out/agent``."""
    base, agent = out / "base", out / "agent"
    base.mkdir(parents=True, exist_ok=True)
    agent.mkdir(parents=True, exist_ok=True)
    (base / "Dockerfile").write_text(base_dockerfile(spec))
    (agent / "Dockerfile").write_text(agent_dockerfile(spec))
    return base, agent


class ContainerRuntime:
    """Builds and runs images with a Docker-compatible CLI (``docker`` or ``finch``)."""

    def __init__(self, executable: str = "docker"):
        self.executable = executable

    def build(self, context: Path, tag: str) -> None:
        logger.info("tag=<%s> | building image", tag)
        subprocess.run([self.executable, "build", "-q", "-t", tag, str(context)], check=True)

    def run(
        self,
        tag: str,
        command: str,
        denied_hosts: tuple[str, ...] = DENIED_HOSTS,
        mounts: dict[Path, str] | None = None,
        timeout: float | None = None,
        user: str | None = None,
    ) -> subprocess.CompletedProcess[str]:
        """Run ``command`` with bash in a throwaway container; returns the finished process without raising.

        Mount sources are made absolute (Docker reads a relative one as a volume name). On ``timeout`` the
        container is removed, since killing the client leaves it running, and exit code 124 comes back.
        """
        name = f"pr-datasets-{uuid.uuid4().hex[:12]}"
        args = [self.executable, "run", "--rm", "--name", name]
        if user:
            args += ["--user", user]
        args += [f"--add-host={host}:0.0.0.0" for host in denied_hosts]
        for source, target in (mounts or {}).items():
            args += ["-v", f"{source.resolve()}:{target}:ro"]
        args += [tag, "bash", "-lc", command]
        try:
            return subprocess.run(args, capture_output=True, text=True, timeout=timeout)
        except subprocess.TimeoutExpired:
            logger.warning("tag=<%s>, timeout=<%s> | container timed out; removing it", tag, timeout)
            subprocess.run([self.executable, "rm", "-f", name], capture_output=True)
            return subprocess.CompletedProcess(args, TIMED_OUT, stdout="", stderr="timed out")

    def image_id(self, tag: str) -> str:
        found = subprocess.run(
            [self.executable, "image", "inspect", "--format", "{{.Id}}", tag],
            check=True,
            capture_output=True,
            text=True,
        )
        return found.stdout.strip()


def freeze(runtime: ContainerRuntime, spec: EnvironmentSpec) -> None:
    """Record both image IDs and the test environment's package versions on ``spec`` (in place).

    For cases on a modern base, where the date pin is not the only thing keeping a rebuild the same.
    """
    spec.image_ids = {tag: runtime.image_id(tag) for tag in (spec.base_tag, spec.agent_tag)}
    env = f"hatch-test.py{spec.python}"
    command = f'cd {shlex.quote(spec.workdir)} && uv pip freeze --python "$(hatch env find {env})/bin/python"'
    result = runtime.run(spec.base_tag, command)
    if result.returncode != 0:
        logger.warning("tag=<%s>, exit=<%d> | could not list installed packages", spec.base_tag, result.returncode)
        return
    spec.installed = parse_freeze(result.stdout)


def parse_freeze(text: str) -> dict[str, str]:
    """``name==version`` lines to a dict; a URL install keeps the whole requirement as the value.

    Editable installs (``-e file:///...``, the repo itself) are left out: the line names no package.
    """
    installed = {}
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith(("#", "-e ")):
            continue
        name, sep, version = line.partition("==")
        if sep:
            installed[name.strip()] = version.strip()
        else:
            installed[line.split(" @ ", 1)[0].strip()] = line
    return installed


class EnvironmentCheck(BaseModel):
    """Exit codes of the start commit's own test suite in each image (pytest: 0 all passed, 1 some failed).

    Images that were not built, or did not build, give ``BUILD_FAILED`` for both, with the reason in ``error``.
    """

    repo: str
    pr: int
    start_sha: str
    base_exit: int
    agent_exit: int
    error: str | None = None

    @property
    def tests_ran(self) -> bool:
        return self.base_exit in (0, 1) and self.agent_exit in (0, 1)


def check_environment(
    record: PullRequestRecord, clones: Path, work: Path, runtime: ContainerRuntime, timeout: float = 3600
) -> EnvironmentCheck:
    """Build both images at the PR's pre-merge commit and run its existing tests in each."""
    clone = ensure_clone(record.repo, clones)
    if record.merge_commit_sha:
        ensure_commit(clone, record.merge_commit_sha)
    sha = pr_start_sha(clone, record)
    if sha is None:
        return EnvironmentCheck(
            repo=record.repo,
            pr=record.number,
            start_sha="",
            base_exit=BUILD_FAILED,
            agent_exit=BUILD_FAILED,
            error="no start commit: no merge commit, or a rebase merge",
        )
    out = work / record.repo.replace("/", "__") / sha[:12]
    tree = out / "base" / "repo"
    if not tree.exists():
        export_tree(clone, sha, tree)
    spec = spec_for(clone, record.repo, sha, tree)
    base, agent = write_contexts(spec, out)
    try:
        runtime.build(base, spec.base_tag)
        runtime.build(agent, spec.agent_tag)
    except subprocess.CalledProcessError as error:
        return EnvironmentCheck(
            repo=record.repo,
            pr=record.number,
            start_sha=sha,
            base_exit=BUILD_FAILED,
            agent_exit=BUILD_FAILED,
            error=f"image build failed: {error}",
        )
    exits = []
    for tag in (spec.base_tag, spec.agent_tag):
        # The grading image runs as the user grading uses, so permission problems show up here first.
        user = RUNNER_USER if tag == spec.base_tag else None
        result = runtime.run(tag, spec.test_command, timeout=timeout, user=user)
        (out / f"{tag.rsplit('-', 1)[-1]}-tests.log").write_text(result.stdout + result.stderr)
        exits.append(result.returncode)
    return EnvironmentCheck(repo=record.repo, pr=record.number, start_sha=sha, base_exit=exits[0], agent_exit=exits[1])


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True, text=True).stdout
