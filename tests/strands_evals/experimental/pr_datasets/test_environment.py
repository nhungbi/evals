import subprocess
from datetime import datetime, timezone
from pathlib import Path

import pytest

from strands_evals.experimental.pr_datasets import Author, PullRequestRecord
from strands_evals.experimental.pr_datasets import environment as env

GIT = ["git", "-c", "user.name=t", "-c", "user.email=t@t", "-c", "commit.gpgsign=false", "-c", "tag.gpgsign=false"]


def _git(repo: Path, *args: str) -> str:
    return subprocess.run([*GIT, "-C", str(repo), *args], check=True, capture_output=True, text=True).stdout.strip()


@pytest.fixture
def clone(tmp_path):
    """A repo with strands-py/, a release tag, then a PR branch merged with a merge commit."""
    repo = tmp_path / "clone"
    repo.mkdir()
    _git(repo, "init", "-q", "-b", "main")
    (repo / "strands-py").mkdir()
    (repo / "strands-py" / "pyproject.toml").write_text("[project]\nname = 'x'\n")
    (repo / "strands-py" / "a.py").write_text("one\n")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "first")
    _git(repo, "tag", "python/v1.2.3")
    _git(repo, "checkout", "-q", "-b", "pr")
    (repo / "strands-py" / "a.py").write_text("two\n")
    _git(repo, "commit", "-q", "-am", "fix")
    _git(repo, "checkout", "-q", "main")
    _git(repo, "merge", "-q", "--no-ff", "-m", "merge pr", "pr")
    return repo


def _spec(**overrides):
    values = {
        "repo": "strands-agents/Harness-SDK",
        "start_sha": "abcdef1234567890",
        "start_date": datetime(2026, 12, 11, 16, 48, 37, tzinfo=timezone.utc),
        "package_dir": "strands-py",
        "version": "1.69.0",
    }
    values.update(overrides)
    return env.EnvironmentSpec(**values)


def test_pre_merge_sha_is_the_merge_commits_first_parent(clone):
    first = _git(clone, "rev-list", "--max-parents=0", "HEAD")

    assert env.pre_merge_sha(clone, _git(clone, "rev-parse", "HEAD")) == first


def test_export_tree_has_files_but_no_git(clone, tmp_path):
    tree = tmp_path / "tree"

    env.export_tree(clone, "HEAD^1", tree)

    assert (tree / "strands-py" / "a.py").read_text() == "one\n"
    assert not (tree / ".git").exists()


def test_package_version_reads_the_package_tag(clone):
    assert env.package_version(clone, "HEAD", "strands-py") == "1.2.3"
    assert env.package_version(clone, "HEAD", ".") == "0.0.0"


def test_find_package_dir_prefers_strands_py(tmp_path):
    (tmp_path / "strands-py").mkdir()
    (tmp_path / "strands-py" / "pyproject.toml").write_text("")
    (tmp_path / "pyproject.toml").write_text("")

    assert env.find_package_dir(tmp_path) == "strands-py"
    (tmp_path / "strands-py" / "pyproject.toml").unlink()
    assert env.find_package_dir(tmp_path) == "."
    (tmp_path / "pyproject.toml").unlink()
    with pytest.raises(FileNotFoundError):
        env.find_package_dir(tmp_path)


def test_spec_names_lowercase_tags_and_workdir():
    spec = _spec()

    assert spec.base_tag == "pr-datasets/strands-agents__harness-sdk:abcdef123456-base"
    assert spec.agent_tag == "pr-datasets/strands-agents__harness-sdk:abcdef123456-agent"
    assert spec.test_command == "cd /app/strands-py && hatch test -py 3.12"
    assert _spec(package_dir=".").workdir == "/app"


def test_base_dockerfile_pins_dependencies_by_date():
    dockerfile = env.base_dockerfile(_spec())

    assert "ENV UV_EXCLUDE_NEWER=2026-12-11T16:48:37+00:00" in dockerfile
    assert "SETUPTOOLS_SCM_PRETEND_VERSION=1.69.0" in dockerfile
    assert "WORKDIR /app/strands-py" in dockerfile
    assert "hatch env create hatch-test.py3.12" in dockerfile
    assert "core.hooksPath /dev/null" in dockerfile
    assert "HATCH_DATA_DIR=/opt/hatch" in dockerfile
    assert "HATCH_ENV_TYPE_VIRTUAL_UV_PATH=/usr/local/bin/uv" in dockerfile, "hatch's default installer is pip"
    assert "useradd -m runner && chown -R runner /app /opt/hatch" in dockerfile


def test_agent_dockerfile_removes_hidden_paths_and_history():
    dockerfile = env.agent_dockerfile(_spec(hidden_paths=["tests/test a.py", "tests/fixtures"]))

    assert dockerfile.startswith("FROM pr-datasets/strands-agents__harness-sdk:abcdef123456-base\n")
    assert "rm -rf -- 'tests/test a.py' tests/fixtures && rm -rf .git" in dockerfile
    assert "add -A --force" in dockerfile
    assert "rm -rf --" not in env.agent_dockerfile(_spec())


def test_root_may_commit_in_the_tree_the_base_image_gave_the_runner():
    """Without safe.directory git refuses with exit 128 ("dubious ownership"), as both images did on Docker."""
    assert "chown -R runner /app" in env.base_dockerfile(_spec())
    git_steps = env.agent_dockerfile(_spec()).count("git -C /app")
    assert git_steps == 4 and env.agent_dockerfile(_spec()).count("git -C /app -c safe.directory=/app") == git_steps


def test_run_blocks_denied_hosts_and_mounts_read_only(monkeypatch):
    calls = []
    monkeypatch.setattr(env.subprocess, "run", lambda args, **kwargs: calls.append(args))

    env.ContainerRuntime("finch").run("img", "echo hi", denied_hosts=("github.com",), mounts={Path("/p"): "/patch"})

    (args,) = calls
    assert args[:4] == ["finch", "run", "--rm", "--name"] and args[4].startswith("pr-datasets-")
    assert args[5:] == ["--add-host=github.com:0.0.0.0", "-v", "/p:/patch:ro", "img", "bash", "-lc", "echo hi"]


def test_denylist_covers_code_hosts():
    assert {"github.com", "api.github.com", "raw.githubusercontent.com", "huggingface.co"} <= set(env.DENIED_HOSTS)


class FakeRuntime:
    def __init__(self, exits):
        self.exits = list(exits)
        self.built: list[tuple[Path, str]] = []
        self.ran: list[tuple[str, str]] = []

    def build(self, context, tag):
        self.built.append((context, tag))

    def run(self, tag, command, timeout=None, **kwargs):
        self.ran.append((tag, command))
        return subprocess.CompletedProcess([], self.exits.pop(0), stdout="out", stderr="")


def test_check_environment_builds_both_images_at_the_pre_merge_commit(clone, tmp_path, monkeypatch):
    monkeypatch.setattr(env, "ensure_clone", lambda repo, clones: clone)
    merge_sha = _git(clone, "rev-parse", "HEAD")
    now = datetime(2026, 12, 1, tzinfo=timezone.utc)
    record = PullRequestRecord(
        repo="strands-agents/harness-sdk",
        number=7,
        url="u",
        title="t",
        body="",
        author=Author(login="a"),
        created_at=now,
        merged_at=now,
        base_ref="main",
        base_sha="stale-base",
        head_sha="head",
        merge_commit_sha=merge_sha,
    )
    runtime = FakeRuntime([0, 1])

    check = env.check_environment(record, tmp_path / "clones", tmp_path / "work", runtime)

    start = _git(clone, "rev-parse", "HEAD^1")
    out = tmp_path / "work" / "strands-agents__harness-sdk" / start[:12]
    assert check.start_sha == start
    assert (check.base_exit, check.agent_exit, check.tests_ran) == (0, 1, True)
    assert [ctx for ctx, _ in runtime.built] == [out / "base", out / "agent"]
    assert (out / "base" / "repo" / "strands-py" / "a.py").read_text() == "one\n"
    assert "python/v" not in (out / "base" / "Dockerfile").read_text()
    assert "PRETEND_VERSION=1.2.3" in (out / "base" / "Dockerfile").read_text()
    assert [cmd for _, cmd in runtime.ran] == ["cd /app/strands-py && hatch test -py 3.12"] * 2
    assert (out / "agent-tests.log").read_text() == "out"


def test_tests_ran_is_false_on_errors():
    check = env.EnvironmentCheck(repo="r", pr=1, start_sha="s", base_exit=0, agent_exit=2)

    assert not check.tests_ran


def test_run_resolves_mounts_and_removes_a_timed_out_container(tmp_path, monkeypatch):
    calls = []

    def fake_run(args, **kwargs):
        calls.append(args)
        if args[1] == "run":
            raise env.subprocess.TimeoutExpired(args, kwargs.get("timeout"))
        return env.subprocess.CompletedProcess(args, 0, "", "")

    monkeypatch.setattr(env.subprocess, "run", fake_run)
    monkeypatch.chdir(tmp_path)

    result = env.ContainerRuntime("docker").run("img", "true", mounts={env.Path("work/task"): "/task"}, timeout=1)

    assert result.returncode == env.TIMED_OUT
    run_args, rm_args = calls
    assert f"{(tmp_path / 'work' / 'task').resolve()}:/task:ro" in run_args
    name = run_args[run_args.index("--name") + 1]
    assert rm_args == ["docker", "rm", "-f", name]


def test_ensure_clone_fetches_once_and_survives_a_failed_fetch(tmp_path, monkeypatch):
    (tmp_path / "o__r").mkdir()
    calls = []

    def fake_run(args, **kwargs):
        calls.append(args)
        return env.subprocess.CompletedProcess(args, 128 if len(calls) == 1 else 0, "", "network down")

    monkeypatch.setattr(env.subprocess, "run", fake_run)
    monkeypatch.setattr(env, "_FETCHED", set())

    for _ in range(3):
        assert env.ensure_clone("o/r", tmp_path) == tmp_path / "o__r"

    assert len(calls) == 2, "the failed fetch is retried once, then the clone counts as fetched"


def test_denylist_blocks_the_host_that_serves_pr_diffs():
    assert {"patch-diff.githubusercontent.com", "gist.github.com", "githubusercontent.com"} <= set(env.DENIED_HOSTS)


def test_an_agent_image_that_hides_files_gets_its_own_tag():
    spec = env.EnvironmentSpec(repo="o/r", start_sha="a" * 40, start_date=datetime(2026, 12, 1, tzinfo=timezone.utc))
    hiding = spec.model_copy(update={"hidden_paths": ["tests/test_a.py"]})
    assert spec.base_tag == hiding.base_tag, "the grading image is the same"
    assert spec.agent_tag != hiding.agent_tag, "env-check's image (nothing hidden) can't replace a case's"
    assert hiding.agent_tag == hiding.model_copy(update={"hidden_paths": ["tests/test_a.py"]}).agent_tag


class FailingBuild(FakeRuntime):
    def build(self, context, tag):
        raise subprocess.CalledProcessError(1, ["docker", "build"])


def test_a_failed_build_is_reported_not_raised(clone, tmp_path, monkeypatch):
    monkeypatch.setattr(env, "ensure_clone", lambda repo, clones: clone)
    now = datetime(2026, 12, 1, tzinfo=timezone.utc)
    record = PullRequestRecord(
        repo="strands-agents/harness-sdk",
        number=7,
        url="u",
        title="t",
        body="",
        author=Author(login="a"),
        created_at=now,
        merged_at=now,
        base_ref="main",
        base_sha="b",
        head_sha="h",
        merge_commit_sha=_git(clone, "rev-parse", "HEAD"),
    )

    check = env.check_environment(record, tmp_path / "clones", tmp_path / "work", FailingBuild([]))

    assert (check.base_exit, check.agent_exit, check.tests_ran) == (env.BUILD_FAILED, env.BUILD_FAILED, False)
    assert check.error.startswith("image build failed")


def _merged(merge_sha, files=()):
    now = datetime(2026, 12, 1, tzinfo=timezone.utc)
    return PullRequestRecord(
        repo="strands-agents/harness-sdk",
        number=7,
        url="u",
        title="t",
        body="",
        author=Author(login="a"),
        created_at=now,
        merged_at=now,
        base_ref="main",
        base_sha="b",
        head_sha="h",
        merge_commit_sha=merge_sha,
        files=list(files),
    )


def test_pr_start_sha_skips_a_rebase_merge(clone):
    """Rebasing a two-commit PR onto main: the merge commit is the PR's last commit and its parent the first."""
    _git(clone, "checkout", "-q", "-b", "rebased", "HEAD^1")
    for name in ("a.py", "b.py"):
        (clone / "strands-py" / name).write_text(f"{name}\n")
        _git(clone, "add", "-A")
        _git(clone, "commit", "-q", "-m", name)
    last = _git(clone, "rev-parse", "HEAD")
    files = ["strands-py/a.py", "strands-py/b.py"]

    assert env.pr_start_sha(clone, _merged(last, files)) is None
    assert env.pr_start_sha(clone, _merged(last)) == _git(clone, "rev-parse", "HEAD^1"), "no file list to check"
    truncated = _merged(last, files).model_copy(update={"truncated": ["files"]})
    assert env.pr_start_sha(clone, truncated) is not None
    merge = _git(clone, "rev-parse", "main")
    assert env.pr_start_sha(clone, _merged(merge, ["strands-py/a.py"])) == _git(clone, "rev-parse", "main^1")
    assert env.pr_start_sha(clone, _merged(None)) is None


def test_check_environment_without_a_start_commit_builds_nothing(clone, tmp_path, monkeypatch):
    """No fallback to ``head_sha``: its first parent is a PR commit for any multi-commit PR."""
    monkeypatch.setattr(env, "ensure_clone", lambda repo, clones: clone)
    runtime = FakeRuntime([])

    check = env.check_environment(_merged(None), tmp_path / "clones", tmp_path / "work", runtime)

    assert (check.start_sha, check.base_exit, check.tests_ran) == ("", env.BUILD_FAILED, False)
    assert "no merge commit" in check.error and runtime.built == []


def test_parse_freeze_leaves_out_editable_installs():
    text = "# comment\nhatch==1.0\n-e file:///app/strands-py\nfoo @ file:///wheels/foo.whl\n\n"

    assert env.parse_freeze(text) == {"hatch": "1.0", "foo": "foo @ file:///wheels/foo.whl"}
