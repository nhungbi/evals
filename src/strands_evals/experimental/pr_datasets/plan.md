# Plan: PR-derived datasets for Strandly

Build a pipeline that turns merged strands PRs into three datasets for Strandly, each with its own grader. The decisions behind every step are in the Chorus doc [Dataset Generation/Labeling Ideas](https://chorus.aws.dev/doc/VwuqjJlB6RD6/Dataset-GenerationLabeling-Ideas) (Decisions section). Row numbers below point to its Reading table.

**Data source:** public `strands-agents` repos on GitHub only. No private or staging repos.

**Pilot scope:** two repos:
- `strands-agents/harness-sdk` (renamed from `sdk-python`; GitHub redirects the old name), the `strands-py` package only. It's a monorepo, so PRs that touch only other packages (`strands-ts`, `strands-rs`, `harness-*`, `site`) are skipped for now.
- `strands-agents/evals`. Its `pyproject.toml` has version ranges and no Python lock file, and it depends on `strands-agents>=1.67.0`, so date pinning also has to pin the SDK version it installs.

Other public repos come after the pilot works end to end.

## 1. The three task types

| Type | Agent starts at | Agent gets | Graded by |
| --- | --- | --- | --- |
| 1. Fix from issue | PR's pre-merge commit | Issue text, or a generated statement if no issue | Hidden fail-to-pass and pass-to-pass tests |
| 2. Review a snapshot | Head commit of a review round | The diff and PR as the reviewer saw it | Issue-matching judge against kept reviewer comments |
| 3. Address review comments | Head commit of a review round | The round's kept reviewer comments | Requirement judge (RRSJ), plus the resolution commit's tests when it has any |

Types 2 and 3 use the same review rounds and the same screened comments.

A port case is a type 1 case whose issue asks to port another SDK's change (the `port` tag). The agent's checkout of harness-sdk holds every SDK, so the change being ported is in the tree. Port cases are therefore their own task type (`FixCase.task`), scored apart from fixes and not kept off the test side for it (decided 2026-12-30).

## 2. Architecture

```mermaid
flowchart TD
    GH[(GitHub: merged PRs,<br/>issues, reviews, commits)] --> M[PR miner]
    M --> T[Tagger<br/>author type, author_association,<br/>merge date, related PRs]
    T --> S[Splitter<br/>date split, Strandly PRs to training,<br/>related PRs on one side]

    S --> F1[Fix-case builder]
    S --> R[Review-round extractor]

    R --> CS[Comment screener<br/>actionable, skip list, bots tagged]
    CS --> CL[Linker<br/>was it acted on?]
    CL --> CC[Criterion labeler<br/>FineCR's 14 criteria]
    CC --> CP[Compliance check<br/>Strandly comments only]

    CP --> R2[Review-case builder<br/>type 2]
    CP --> R3[Address-review builder<br/>type 3, plus push-back cases]

    F1 --> EB[Environment builder]
    R2 --> EB
    R3 --> EB

    EB --> D1[(Dataset 1:<br/>fix cases)]
    EB --> D2[(Dataset 2:<br/>review cases)]
    EB --> D3[(Dataset 3:<br/>address-review cases)]
```

### Fix-case builder (type 1)

```mermaid
flowchart TD
    PR[Merged PR] --> SPLIT[Split diff:<br/>source patch / test patch]
    SPLIT --> BUILD{Builds at<br/>pre-merge commit<br/>with date-pinned deps?}
    BUILD -- yes --> PM[Pre-merge-commit task]
    BUILD -- no --> C2T[Change2Task fallback:<br/>undo PR on a current build<br/>L1 reverse, L2 map, L3 agent]
    C2T --> LH[Leftover-hint check]
    PM --> VAL[Validate tests:<br/>fail-to-pass, pass-to-pass,<br/>3 reruns]
    LH --> VAL
    VAL --> STMT{Linked issue?}
    STMT -- yes --> ISSUE[Use issue text]
    STMT -- no --> GEN[Generate statement<br/>training set only]
    GEN --> LEAK[Statement leak check]
    ISSUE --> JUDGE[3 LLM judges:<br/>issue clarity, test scope;<br/>a flag becomes a tag]
    LEAK --> JUDGE
    JUDGE --> TAG[Tag B1 / B2 / B3,<br/>add interface hints for public API]
    TAG --> CASE[(Fix case)]
```

### Agent environment vs grading environment

```mermaid
sequenceDiagram
    participant B as Builder
    participant A as Agent container
    participant G as Grading container
    B->>A: Repo at start commit, rebuilt as one fresh commit
    B->>A: Hidden tests and fixtures removed, git hooks off
    B->>A: Metadata allowlist only, hashed case ID
    Note over A: Code-host denylist on,<br/>everything else open
    A->>A: Agent works, trajectory recorded
    A->>G: Agent's code patch only
    B->>G: Fresh container, real start commit
    G->>G: Drop edits to hidden test files, reset test config
    G->>G: Run hidden tests as unprivileged user, mutant check
    Note over G: Denylist still on
    G-->>B: Pass/fail (test set) or partial credit (training)
    A-->>B: Trajectory to answer-leakage evaluator (#761)
```

## 3. Components

Before building each one, check whether `strands_evals` already has a piece that does the job (Case, Experiment, Evaluator, deterministic evaluators, generators, the optimizer). The "Reuse" column lists what to look at first.

| # | Component | Does | Decision source | Reuse |
| --- | --- | --- | --- | --- |
| 1 | PR miner | Fetch merged PRs with commits, linked issues, reviews, inline and general comments, timeline | Rows 9, 10, 20 | Repo2RLEnv PR listing (row 9) |
| 2 | Tagger | Author type (human, Strandly on either account, other bot), `author_association`, merge date, related PRs | Decisions: bot comments, community vs internal | — |
| 3 | Splitter | Test set = PRs opened, first committed and merged after the model's training cutoff, none written by Strandly or with a commit Strandly wrote or co-authored, related PRs kept together | Decisions: train/test split, Strandly PRs | — |
| 4 | Environment builder | Date-pinned Python deps, repo lock files for Rust and JS, one fresh commit, hidden files removed, hooks off, metadata allowlist, code-host denylist | Rows 16, 19 | AgentCompass `_isolate_agent_repository` and `network_policy.py` (row 16) |
| 5 | Change2Task fallback | Undo the PR on a current build (L1, L2, L3) and run the three-state check; frozen images with recorded versions | Row 17 | Change2Task's method and parameters, written from the paper |
| 6 | Fix-case builder | Split diff, validate fail-to-pass and pass-to-pass with 3 reruns, statement, judges, B tags, interface hints | Rows 9, 16, 18 | Repo2RLEnv `pr_runtime` (row 9) |
| 7 | Statement generator | Problem statement for PRs with no linked issue; training set only | Row 18 | SWE-rebench V2 prompt (Appendix A.3.4) |
| 8 | Fix-case judges | 3 judges with the SWE-bench rubric (issue clarity, test scope), shown issue, patch and test patch; a question any judge flags tags the case, reported apart, not dropped | Rows 4, 18 | `strands_evals` judge evaluators |
| 9 | Fix grader | Fresh container, agent code only, unprivileged run, mutant check; pass/fail or partial credit | Rows 9, 16 | Repo2RLEnv grader (row 9) |
| 10 | Review-round extractor | Split PR history into rounds; skip rounds with diffs over 1,000 lines | Row 20 | — |
| 11 | Comment screener | Keep actionable comments, inline and general; Martian's skip list | Rows 12, 20 | — |
| 12 | Linker | Find the later commit that makes the requested change; evidence from the diff only | Row 20 | — |
| 13 | Criterion labeler | One of FineCR's 14 criteria per comment; flag defects for the LangChain-style score | Rows 13, 20 | — |
| 14 | Compliance check | For acted-on Strandly comments: fix effort, acted-on rate by severity, later reverts | Row 12 | — |
| 15 | Issue-matching judge | Two-stage: reviewer comments to issues, then raised or not, 3 orders, 2 of 3 | Row 20 | `strands_evals` evaluators |
| 16 | Right-or-wrong judge | Repo and diff access, reads the patch first; used for judge-checked precision and reference growth | Row 21 | `_judge_tools.py` |
| 17 | Judge test set | Adversarial copies of kept comments (negation, symbol swap, moved location) plus CRJudgeBench's public test set | Row 21 | — |
| 18 | Requirement judge (RRSJ) | Comments to yes/no requirements, checked on the developer's patch first, destructive-change flag, 3 runs | Row 20 | — |
| 19 | Push-back cases | Wrong comments for type 3; pass if no code change and a reply explains why | Kiro's idea | — |
| 20 | Answer-leakage evaluator | Audit trajectories for answer lookups | [evals#761](https://github.com/strands-agents/evals/issues/761) | Evaluator base class |
| 21 | Reports | Fix: pass rate overall, on clean cases, by tag and by author; ports on their own. Review: recall plus strict and judge-checked precision, all-actionable and defects-only, by criterion. Address-review: solved rate. Online: acted-on rate | Decisions: scoring | `Experiment` reports |

## 4. Case shapes

All three types use `strands_evals.Case`. Hidden material stays out of `input`.

| Field | Type 1: fix | Type 2: review | Type 3: address review |
| --- | --- | --- | --- |
| `input` | Statement, interface hint if any | PR title and description, diff at the round's head | PR title and description, kept comments (file, lines, diff hunk, text, earlier thread replies) |
| `expected_output` | — (graded by tests) | Kept reviewer issues | Requirement list |
| `metadata` (visible to graders only) | Repo, start commit, image ID, test patch, fail-to-pass, pass-to-pass, B tags, author, merge date, split | Repo, head commit, comment authors and association, criteria, defect flags, split | Repo, head commit, resolution patch, resolution tests, push-back flag, split |

The agent's environment gets only the metadata allowlist (row 16), never the full `metadata`.

## 5. Build steps

Each phase ends with something that runs on a few real PRs from both pilot repos.

**Phase 0: Set up**
1. Create a branch in `nhungbi/evals`.
2. Decide where the code lives (see open question 1) and add an empty package with this plan.
3. Check a container runtime is available where the pipeline will run (see open question 2).

**Phase 1: Mine and tag**
1. PR miner for `strands-agents/harness-sdk` and `strands-agents/evals`, saved as JSON per PR. For harness-sdk, keep only PRs that touch `strands-py/`.
2. Tagger: author type, `author_association`, merge date, related PRs.
3. Done when: 50 recent merged PRs from each repo are saved with tags, and Strandly's `github-actions[bot]` reviews are told apart from other Actions messages.

Status: done. `miner.py`, `tagger.py`, `store.py`, `records.py`, run with:

    python -m strands_evals.experimental.pr_datasets mine --repo strands-agents/evals --limit 50 --out DIR
    python -m strands_evals.experimental.pr_datasets mine --repo strands-agents/harness-sdk --limit 50 --path-prefix strands-py/ --out DIR

`github-actions[bot]` messages count as Strandly unless they start with a known CI heading (`tagger.CI_MESSAGE_PREFIXES`). On the 2026-12-28 run, that rule marked 7 Documentation Preview messages as CI and 471 messages as Strandly.

The tagger also sets `strandly_commits` on a PR with a commit by `strandly-the-agent` or with a `Co-authored-by` trailer naming Strandly, for the splitter. Of the mined PRs by people, evals #663 and harness-sdk #7367 have one, each through the trailer.

The GitHub client waits out rate limits the way GitHub's GraphQL docs say (`Retry-After`, else `x-ratelimit-reset`, else at least a minute) and retries dropped connections. A GraphQL error inside one PR keeps the rest of the page: the field GitHub nulled counts as truncated, and a PR it nulled whole is skipped.

**Phase 2: Environments**
1. Date-pinned dependency resolver for `strands-py` and `evals`, including the `strands-agents` version `evals` installs.
2. Agent-environment builder: one fresh commit, hidden files removed, hooks off, denylist.
3. Grading-environment builder: fresh container at the real start commit.
4. Done when: 10 pre-merge commits from each repo build and their existing tests run in both containers.

Status: code done in `environment.py`; the 10-per-repo container check still has to run on a machine with Docker or Finch:

    python -m strands_evals.experimental.pr_datasets env-check --store DIR --repo strands-agents/evals --limit 10 --work WORK [--runtime finch]
    python -m strands_evals.experimental.pr_datasets env-check --store DIR --repo strands-agents/harness-sdk --limit 10 --work WORK [--runtime finch]

How it works:
- **Start commit** is the merge commit's first parent, the base branch just before the PR landed. The PR's `baseRefOid` from GitHub is not that commit (on harness-sdk PR #7059 it was a different SHA). A PR is skipped when the diff from there to the merge commit misses a file the PR changed: after a rebase merge, the first parent is the PR's own second-to-last commit. All 100 pilot PRs are squash or merge commits.
- **Repo tree** comes from `git archive`, so it holds only files tracked at that commit and no `.git`.
- **Date pinning** sets `UV_EXCLUDE_NEWER` to the start commit's date; uv then skips any package uploaded later, including the `strands-agents` version evals installs. Hatch installs with pip unless an environment sets `installer = "uv"` (both pilot repos do), and pip ignores that variable, so the image also sets `HATCH_ENV_TYPE_VIRTUAL_UV_PATH`, which makes hatch use uv where `installer` is unset. Both packages read their version from git tags, so the version comes from the newest release tag reachable from the start commit (`python/v*` for strands-py, `v*` for evals) and is passed as `SETUPTOOLS_SCM_PRETEND_VERSION`. That generic form also applies to any dependency built from an sdist with setuptools-scm; the per-distribution `_FOR_<DIST>` form can't be used, because hatch-vcs doesn't pass the project name to setuptools-scm. Decided 2026-12-29 to leave it global: no dependency of either repo was found that builds from such an sdist. If one turns up, the fix is to tag the fresh commit with the release version before `hatch env create`, so setuptools-scm reads the version from git and no variable is needed.
- **Base image** (used for grading): the tree at `/app`, the `hatch-test` env created at build time, and one fresh commit with hooks off.
- **Agent image**: built from the base image; it removes the hidden paths and rebuilds `.git` as one fresh commit.
- **Denylist** maps the 28 code hosts from SWE-Bench Pro Verified, plus five GitHub hosts it leaves out (`patch-diff.githubusercontent.com`, which serves any PR's full diff, `githubusercontent.com`, gists and uploads), to `0.0.0.0` with `--add-host` at run time, in both images. Builds keep full network access. An agent image's tag includes a hash of the files it hides, so `env-check`, which hides nothing, can't replace a case's agent image.
- The metadata allowlist belongs to the case builder, so it moves to Phase 3.

Checked without containers (2026-12-28), by running the same steps on the host: evals at `cb1ca7e7` (PR #661) installed `strands-agents` 1.66.0, uploaded 2026-11-23 17:42 UTC, before the 19:33 commit, and its 4,825 tests passed. harness-sdk at `c9cd0897` (PR #7059) ran 10,910 strands-py tests, all passing.

**Phase 3: Fix cases, minimum version**
1. Split diff, validate fail-to-pass and pass-to-pass with 3 reruns.
2. Use linked-issue PRs only at first.
3. Metadata allowlist and hashed case ID for what the agent sees.
4. Fix grader with pass/fail and partial credit.
5. Done when: the reference fix scores 1.0 and a do-nothing agent scores 0 on every case (Repo2RLEnv's check, row 9), and one Strandly run is graded.

Status: code done in `fix_cases.py`, run with:

    python -m strands_evals.experimental.pr_datasets fix-cases --store DIR --repo REPO --limit 10 --work WORK --out CASES [--runtime finch | --inputs-only]

It takes the newest PRs with a same-repo linked issue, builds and validates a case for each, runs the reference-fix and empty-patch check, and saves the cases that pass it. For every PR it takes, it also saves what the builder extracted before the container (`FixInputs` in `CASES/inputs`: the start commit and environment, the source and test patches, the test modules to run, the changed interfaces, the statement and the quality tags) and where it stopped, so the dashboard can show it. `--inputs-only` stops there and needs no container runtime.

How it works:
- **Diff split:** the PR's diff from the pre-merge commit to the merge commit, limited to the package directory, split by path (as literal pathspecs, so `[`, `*` and `?` in a name match only that name). A test path is under a `tests`/`testing`/`tests_integ`/`e2e` directory, or a `test_*`, `*_test.py` or `conftest.py` file. That's tighter than SWE-rebench V2's substring rule, which would also catch `latest.py`. Changes outside the package directory are out of scope: a harness-sdk PR whose only source change is `shared/model-info.json` (which `strands-py/hatch_build.py` copies in at `hatch env create`, e.g. #7406, #7447) is skipped with that reason. Decided 2026-12-29 to keep these out: they are 2 of the 33 issue-linked pilot PRs, and including them would mean adding `shared/` to the scope and copying `model-info.json` in again before each test run, since a patch applied at grading time would leave the build's copy stale. `strands-py/tests_typing/test_*.py` modules are mypy checks with no test functions, so a PR that only changes them has no test pytest can run.
- **Problem statement:** title and body of each linked issue in the same repo. A PR without one gets a generated statement when `--statement-model` is given (Phase 4, training only), and is skipped otherwise.
- **Validation:** in the grading image, run the test modules the test patch touches with only the test patch, then 3 times with both patches. Fail-to-pass tests fail, error or are missing before (a skipped test doesn't count, nor does a test in a module skipped as a whole, which reports one entry for the module) and pass in all 3 runs; pass-to-pass tests pass throughout. A failure raised by an import counts as an error. A PR with no fail-to-pass test is dropped; when no test passes even with the fix (dependency drift, a collection error), the PR goes to the Change2Task fallback instead.
- **Hidden paths:** changed test files that already exist at the start commit are removed from the agent image (as SWE-Bench Pro Verified does).
- **Agent view:** `FixCase.agent_view()` is the metadata allowlist: a keyed `case_id` (`task_` + 12 hex characters of an HMAC-SHA-256 of repo and PR number) and the problem statement. The key stays with the grader (`PR_DATASETS_CASE_KEY`, else `~/.config/pr-datasets/case-id.key`, made on first use): the agent knows the repo, so an unkeyed hash would give the PR number back after trying a few thousand numbers. Review and address-review case IDs are keyed the same way. Repo, PR number, SHAs, patches and test names stay with the grader.
- **Grading:** a fresh grading container, the agent's patch minus any edits to test paths, files that decide how tests run (`conftest.py`, `pytest.ini`, `.pytest.ini`, `pytest.toml`, `.pytest.toml`, `tox.ini`, `setup.cfg`, `pyproject.toml`, `hatch.toml`) or files Python runs at startup (`sitecustomize.py`, `usercustomize.py`, `*.pth`; the editable install puts the source tree on `sys.path`, so a `src/sitecustomize.py` could load a plugin that reports failures as passes); paths read with `git apply --numstat`, so renames and quoted names count. A fix that needs a `pyproject.toml` change, such as a new dependency, therefore fails the reference check, then the test patch, then the test modules as the unprivileged `runner` user. `passed` (every fail-to-pass and pass-to-pass test passes) is the test-set score; `score` (share of fail-to-pass passing times share of pass-to-pass passing) is the training score.

Checked without containers (2026-12-28), by running the same commands on the host: evals #728 (4 fail-to-pass, 22 pass-to-pass), evals #717 (2, 16), harness-sdk #7203 (6, 293) and harness-sdk #7150 (2, 113) all became cases, and on each the reference fix scored 1.0 and an empty patch 0.0.

Not done yet:
- **Mutant check:** Repo2RLEnv scores faked passes 0 with a mutant check. I haven't read its source, so it isn't built. Until it is, source code the tests import can still change how pytest reports.
- **A graded Strandly run:** needs an agent harness that works in the agent image and returns a patch.
- **The container run itself:** needs Docker or Finch, as in Phase 2.

Noticed: the `[PORT]` issues in harness-sdk (e.g. #7150) describe a change already made in the TypeScript SDK and link to it, so the statement can point at the answer. The `port` tag marks them, and they're scored as their own task type (section 1).

**Phase 4: Fix-case quality**
1. Three fix-case judges, measured against SWE-bench Verified's 1,699 human labels.
2. B1, B2, B3 tags and interface hints for public API.
3. Statement generator plus leak check for PRs with no linked issue.
4. Answer-leakage evaluator (#761) on agent trajectories.

Status: code done, not yet run against a live model or the full SWE-bench Verified labels.
- `judges.py`: a panel of judges answers issue clarity and test scope as `strands.decisions` closed questions on SWE-bench Verified's 0-3 scales, seeing the statement, source patch and test patch. Each judge is any `DecisionModel`: `llm_judge(model_id)` wraps a Bedrock model as an `LLMDecisionModel` (what `--judge-model` uses) with strict tool schemas, except Bedrock's GPT models other than gpt-oss, whose strict mode rejects the decision schema (found 2026-12-30 with GPT-5.6 to 6.2), and System One backends (`DecisionsAPIDecisionModel`, `SageMakerDecisionModel`, `HttpDecisionModel`) plug in the same way and also report probabilities, which `JudgeVerdict.probabilities` keeps for threshold tuning. A case passes a judge at 0 or 1 on both; an `Uncertain` answer, or a call that fails (a malformed answer, throttling), fails it, with the error kept as the verdict's reason, so one bad call doesn't lose a case or stop the run. Verdicts carry no free-text reason, because `DecisionResult` has none; each keeps the judge's name (`judge`) and the backend's model ID (`model_id`). The task framing goes in `llm_judge`'s system prompt, and the three fields sit in tags named with a hash of their content, so an issue body can't close its tag. This is adapted from SWE-rebench V2's Verified-E, not the same: Verified-E asks issue clarity only, with a few-shot example per level and a written explanation first, scored against `underspecified` alone; here a second question covers test scope, and the answer is one forced tool call. A question any judge fails (2 or 3, or `Uncertain`) tags the case `underspecified` or `test-scope` (`flag_tags`), as SWE-bench Verified keeps the most severe of its three labels. The tag doesn't move the case off the test side; reports show tagged cases apart, as SWE-rebench V2 tags its B1-B3 tasks and compares them with clean ones (decided 2026-12-29: tag, don't drop). `FixCase.test_set_eligible` still needs every judge to have answered: a case with no verdicts or a failed call stays in training. `calibrate()` measures a judge setup against `ensembled_annotations_public.csv` from OpenAI's annotation release (1,699 rows; `underspecified` and `false_negative` columns, flawed at 2 or more), and also reports issue clarity against `underspecified` alone (`Calibration.issue_clarity`), the number comparable with the paper's. The SWE-bench rows (statement, patch, test patch) have to come from the SWE-bench test split, e.g. `princeton-nlp/SWE-bench` on Hugging Face. Calibration run (2026-12-30, a seeded sample of 200 labeled tasks, a flag at 2-3 or unsure as in `flag_tags`): people flag 68 as underspecified and 118 for tests that may reject valid fixes. With any judge's flag counting, the four-judge panel then in use (gpt-oss-120b, GLM-4.7, DeepSeek-V3.2, GPT-6 Luna) scores F1 0.29 on issue clarity and 0.77 on test scope; gpt-oss-120b, GPT-6 Luna and Claude Opus 5.5 score 0.44 and 0.81 (a paired bootstrap puts the clarity gain at +0.16, 95% interval +0.02 to +0.30), and all six judges tried (adding GPT-6.2 Astra) 0.50 and 0.80. A majority vote loses most clarity flags (F1 0.06 for the four-judge panel). Every judge flags fewer tasks as underspecified than people do: Opus 5.5, the best alone, finds 35% of them, and the four judges then in use each flag 3-5% of tasks (people, 34%).
- `quality.py`: deterministic B2, B3 and `port` tags, plus interface hints. B2 checks whether the test patch's added lines use a function, method or class the source patch adds, or whose parameter names, fields, bases or interface decorators (`@property`, `@dataclass`, ...) it changes (found with `ast`, including definitions under a top-level `if` or `try`) that the statement never names: a function or class by name, a method as `.name` or by name in `patch.object`/`setattr`-style calls, and a changed constructor as `Class(`. A method name can still match another object's method (`result.get(...)` hits a re-signed `Registry.get`); regexes can't tell the receiver's type. A stated name still counts when the tests pass it a new keyword the statement doesn't give. Public unstated names become the hint the agent sees (`agent_view()["interfaces"]`): a new definition with its full signature and a class's annotated fields, a changed one with its parameter and field names only, since a new default value or return type would be the fix itself (SWE-rebench V2 A.3.7 also counts only changed arguments); a private one adds `B2-private`, which reports show apart like the judges' flags. B3 is a URL (not a loopback one), a code-host link without a scheme, or an issue reference (`#N`, `owner/repo#N`) outside fenced code: wider than the paper's B3, which needs the linked content to be essential (prose such as "step #2" matches too), and it only splits reports. `port` marks `[PORT]`/TS→Py statements, which point at the other SDK's change ("port of" or "port from" alone isn't enough, since issues use it for network ports); such cases are their own task type, scored apart from fixes (section 1). B1 needs agent runs, so it isn't set.
- `statements.py`: SWE-rebench V2's generator prompt, adapted (its goal line and rules kept; Root Cause, Risk & Validation, style constraints and the REPO input dropped), for PRs with no linked issue (`--statement-model`), and a deterministic leak check (whole changed file names, names starting with `_` that the patch defines, added code lines of 25+ characters, each listed once; a public method of a private class is often a plain word such as `load`, so it isn't checked). A leaking statement drops the case; generated-statement cases are training only.
- `leakage.py`: option A of #761, `AnswerLeakageEvaluator`, a strands-evals evaluator over a Session: a call that names a denied code host (or a subdomain of one) or the task's repo and PR is a `web` lookup, leaving out the file text of write and edit tools (`content`, `old_str`, `new_str`, ...), where a GitHub link is just code; a git command whose subcommand (the first word after `git` and its options) is `fetch`, `pull`, `ls-remote` or `reflog`, `git log --all`, checking out `origin/...`, and `gh api/pr/issue/repo/search` are `future_commit` lookups, so a commit message or a `git grep` pattern that says "fetch" isn't. Installing or downloading the repo's own released package (`pip`/`pip3.12` `install`/`download`/`wheel`, `uv add`, `uv tool install`, `uv run --with`, `uvx`, under any PEP 503 spelling of the name), reading it from `pypi.org` or `files.pythonhosted.org`, or overriding the date pin (`--exclude-newer`, `UV_EXCLUDE_NEWER=`) is a `package` lookup, since a later release holds the fix and PyPI isn't blocked. Option B (LLM judge) isn't built. If #761 lands in core evals, this should move there.

On the four Phase 3 cases, the deterministic tags were: evals #728 none; evals #717 B3; harness-sdk #7203 B3 and port; harness-sdk #7150 B3 and port. None needed an interface hint.

**Phase 5: Change2Task fallback**
1. L1 patch reversal on a current build, then the three-state check.
2. L2 mapping, then L3 agent reconstruction.
3. Leftover-hint check.
4. Frozen images with recorded versions.

Status: code done; L1 and L2 written from the paper; L3 is a hook with no agent behind it yet. Run it with `fix-cases --change2task [--modern-ref REF]`.

`change2task.py` implements Change2Task's method (Qi et al., arXiv 2607.28591) with its published parameters (fidelity weights and gates, up to four L3 attempts), written from the paper's Methodology section.
- **Modern base:** `--modern-ref` (default `origin/HEAD`), resolved once per run so every task shares it. A PR whose merge commit the modern base doesn't contain is skipped, since there is nothing to undo.
- **L1:** `git apply --reverse`, which changes nothing unless every hunk applies.
- **L2:** for each pair of removed and added blocks in a hunk, find the added block exactly, then with indentation normalized; replace it only if it occurs once, reindenting the removed block. A moved file is found by name when exactly one tracked file with that name sits under a same-named parent directory; symlinks and paths outside the repo are never edited. Test files in the patch aren't mapped. Pure additions or deletions, new or deleted files, and import-only changes (Python, TypeScript/JavaScript, Java, Go and Rust imports, including parenthesized import blocks) put the whole PR outside L2, and nothing is written unless every pair maps. The paper says import-only changes are skipped; here they leave the PR to L3 instead of being dropped from the mapped patch.
- **L3:** `Reconstructor` hook that edits a scratch repo of the modern base, given every earlier level's feedback; up to 4 attempts.
- **Qualification:** non-empty patch, `git diff --check`, changed `.py`/`.json`/`.toml` files reparse.
- **Scope:** no test files (the fix-case rule and `is_change2task_test_file`, which adds test directories such as `spec/` and `__tests__/` and test file names in Go, Rust, TypeScript/JavaScript and Java), lock files, dependency manifests, `.git` or `.github`, no empty, absolute or `..` paths, and nothing outside the allowed globs. Change2Task's other protected paths (`paper/`, `evaluation*/` and so on) describe its own repo and are left out. As in Change2Task, the PR's docs (`.md`, `.rst`, `.adoc`) are left out of the change to undo, and a PR whose remaining source change touches an out-of-scope path is skipped up front. A candidate's changed files are listed without rename detection, so deleting a protected file and adding a copy elsewhere is caught. The modern tree is kept per modern SHA, so a run on a newer base doesn't reuse an older tree.
- **Size gates and fidelity:** the published weights and gates. Symbols are the names defined on changed lines or named by hunk headers (git's enclosing definition), for the definition keywords of Python, TypeScript, Java, Go and Rust. Change2Task takes the PR's check counts from the benchmark; here the source target count is the test functions (`test_*`, at module level or in a `Test*` class) the PR adds or whose body changed, compared with `ast` (a PR that changes none is skipped), and the source regression count is set to the modern one, since the pre-merge commit didn't run.
- **Lifecycle:** the PR's test modules as they are on the modern base, 2 runs on the task state and 4 on the healthy/restored tree (the restoration patch is the inverse of the task patch, so healthy and restored are the same tree). A target check passes in every healthy run and fails by assertion in every task-state run; an error, including an import failure, doesn't count, since the paper treats a run that can't start as inconclusive. A regression check passes everywhere. Change2Task maps its checks from the benchmark and repeats them to detect unstable outcomes; here they're found in the test modules, so a flaky test drops out instead.
- **Agent tree:** the task state with the PR's test modules removed. The test patch adds them back, so grading and the reference/empty-patch check are unchanged.
- **Leftover hints (Kiro's addition):** lines anywhere in the task state that name a function or class the restoration adds (4+ characters, not dunder, and not already found anywhere in the repo at the pre-merge commit, since names like `close` match everywhere) or reference the PR (`#N`, `/pull/N`). A hit tags the case `leftover-hint`, which keeps it out of the test set.
- **Tags and interface hints:** B2/B3 tags read the PR's own test change, not the whole modern test modules the test patch re-adds. Interfaces are compared between the task state and the modern base, so a hint shows today's name, path and signature (for example `Greeter.greet` after a function moved into a class).
- **Package moves:** the PR's diff is split with the package directory at its pre-merge commit. When that was the root and the modern base has the package under a directory (harness-sdk moved into `strands-py/` at `babc25c4`), the PR's diff is taken again with git's `--src-prefix`/`--dst-prefix` under that directory, keeping only the paths the move commit (the first after the PR that adds `<dir>/pyproject.toml`) deleted at the root and added under it. Root files the move left in place (`README.md`, `CONTRIBUTING.md`, `.github/`) are left out; a file the PR deleted follows its top directory. Other moves are skipped with a reason.
- **Frozen images:** both image IDs and `uv pip freeze` of the test environment are kept on the case's `EnvironmentSpec`. Grading runs the image by its recorded ID, so a later rebuild of the same tag can't change what a saved case grades on; each L3 attempt's image tag carries a hash of its task patch.
- **Hidden test files:** the PR's test modules and its other changed test files (conftest, fixtures, helpers) that exist on the modern base are removed from the task state and re-added by the test patch.
- **Differences from the paper, besides those above:**
  - Targets aren't limited to the tests the PR touched. The paper maps each of the PR's checks to one the current runner executes; here any test in the PR's test modules that fails on the task state is a target, so an over-broad task patch can be accepted with extra fail-to-pass tests. Mapping the PR's test names onto JUnit IDs would close this.
  - The allowed paths are the whole package, not the PR's source files. This doesn't matter for L1 and L2; an L3 agent may edit any source file.
  - L2's patch is not validated again when it equals L1's (the same patch gets the same verdict), and full fidelity is checked after the lifecycle rather than before, since the check counts come from the runs; the size gates run before.
  - The L3 hook returns why an attempt failed, if it did, and that becomes the next attempt's feedback.

Checked:
- Unit tests for each contract: the fidelity formula on a worked example, each gate and its bound, symbols across five languages, the scope rules, L1, and L2's exact and indentation-normalized matches, a block found twice or not at all, pure additions and deletions, import-only changes (Python, Go, Rust), file additions and deletions, test files, moved and ambiguous files, symlinks, CRLF and a missing final newline.
- Host run (no containers, before the rewrite from the paper), forcing the fallback with today's main as the modern base: evals #728 and #717 and harness-sdk #7203 and #7150 all became L1 cases, and on each the reference fix scored 1.0 and an empty patch 0.0.
- Which level would apply, after the rewrite, on the 63 mined PRs that reach L1 with `origin/HEAD` on 2026-12-29 as the modern base (31 evals, 32 harness-sdk): L1 reverse-applies for 45 and L2 maps 7, 2 of them where L1 can't (evals #680, harness-sdk #7154). Of the other 16 that L1 can't undo, L2 rejects 9 for a pure addition or deletion, 4 for an import-only change and 3 for a file addition or deletion. So older PRs will mostly need L3. On harness-sdk #7309, L1 gives a candidate with 5 files, 14 hunks and 121 changed lines that passes scope and the size gates, and L2 rejects it for a pure addition or deletion in `strands-py/src/strands/agent/agent.py`, as before the rewrite.

Not done yet:
- An L3 agent behind the hook.
- Tasks share a modern commit but not an image: each task's image is built from its own task state. Sharing one image and applying the task patch at run time would save Change2Task's 38.9% setup time.
- Change2Task's semantic review (two LLM judges on each pair) isn't built; the fix-case judges see the statement, restoration patch and tests instead.

**Phase 6: Review comments**
1. Review-round extractor.
2. Screener with the skip list, linker, criterion labeler.
3. Compliance check for Strandly comments.
4. Done when: the comments kept for 20 PRs look right on a manual skim.

Status: code done; rounds and eligibility run on real data; the LLM steps are tested with fakes only, so the manual skim is still to do. Run it with `review-labels --store DIR --repo REPO --work WORK --out DIR [--model MODEL_ID]`. Without `--model` it stops after rounds, eligibility and the linker's candidates, which are chosen by rule (each eligible comment's `link`, with no status until the linker answers).

FineCR publishes its method and criteria (Table 2) but no code or prompts, so `review_comments.py` follows the paper's text. The screener question also carries Martian's skip list, worded from its released `prompts.py` (MIT).
- **Rounds:** each feedback item (review body, inline comment, discussion comment) goes on the commit its author saw: GitHub's reviewed commit for a review and the original commit for an inline comment, even when that commit was later force-pushed out of the PR. A discussion comment goes on the newest head seen before it, by the head's commit time (a force-pushed head's from git) or its first feedback, whichever is earlier; one older than every head goes on the earliest. An inline reply carries every earlier comment in its thread (GitHub points every reply at the thread's first comment). One round per such commit, ordered by its first feedback. The round's candidates for resolving its comments are the later commits, or for a force-pushed head the heads reviewed after it plus the final head. Each candidate's change is its diff from the state before it. When the PR merged main in or was rebased in between, main's changes up to the candidate's fork point are merged into that earlier state first (`rebased_base`, with `git merge-tree`), so the diff shows only the PR's own change; if that merge conflicts, the PR's own merge-from-main commit is the base instead, so its conflict resolutions are left out; when that merge doesn't follow the earlier state directly (a force-pushed head), the earlier state's tree is replayed onto the merge (`git merge-tree --merge-base`), so the PR's own changes in between still show. Candidates must be committed after the comment (FineCR 3.5; a force-pushed head by its git commit time), and must change a file that can resolve it (`fix_files`): one of the PR's files, or an inline comment's own file even when the merged PR no longer changes it (such as one it reverted). A step that changes nothing the PR touches would take a candidate slot from a real fix. FineCR takes every later commit as a candidate; this filter is Kiro's. Until 2026-12-30 an inline comment's candidates were limited to its own file and the PR's test files; on evals #687 round 0 that hid the fix to a PEP 257 comment's "for this and elsewhere in the code" (b215d452, in two other files), and left it out of the developer's fix. Inline comments use their line at the commit the reviewer saw (`original_line`). Rounds whose diff from the fork point is over 1,000 lines are skipped (FineCR).
- **Eligible:** FineCR drops the PR author's comments and every bot. Here the PR author's comments and bots other than Strandly are dropped. Strandly is kept and tagged, per the bot-comments decision. Strandly's own reports of a fix it pushed ("Fixed in abc123", "@dev Done in ...", "This is fixed at ...", "Pushed abc123", "Checked in ...") speak for the author's side, which EC2 drops, so they are dropped by rule; 92 of the Strandly comments in rounds open this way (24 in used rounds that no other rule drops). Reviewer re-checks ("I checked this on abc123. ...") are left to the screener, since one may still raise a problem.
- **Screener:** one yes/no `strands.decisions` question with FineCR's EC1 definition (requests, questions pointing to an issue, nits and suggestion blocks count; read the whole comment) and Martian's skip list. It also drops a summary whose every finding repeats another comment in the round (Kiro's rule, 2026-12-29): on the two-PR run, Strandly's "**Assessment**" summaries restated its inline comments and doubled the answer key of evals #711 round 0 and several harness-sdk #7150 rounds. A summary with a point of its own is kept. It also drops a comment that only asks the author to act on other comments ("@strandly-the-agent Address the findings", harness-sdk #7155), which used to reach the labeler and fit no criterion, and a comment that only asks for something done to the pull request rather than to its files (`PR_REQUESTS`: rebasing, merging main in, squashing, the merge strategy, editing the PR title or description, linking an issue or PR from the PR, rerunning CI; Kiro's rule, 2026-12-30): no reviewer can see such a request in the diff and no patch can meet it. Review and address cases leave out the same requests inside other comments (below). An `Uncertain` answer counts as not actionable, as FineCR does with failed calls.
- **Labeler:** one of the 14 criteria, with each criterion's definition and reviewer question from Table 2, or "none of these". FineCR drops such a comment; here it stays with no criterion (Kiro's change, 2026-12-30), counted in overall scores and left out of the per-criterion ones: on evals #687 round 0, three of nine human requests fit none (remove an example, remove an explanatory sentence, shorten a docstring), and b215d452 did the last. A second question sets the defect flag for the defects-only score.
- **Linker:** candidates as above. For an inline comment it sees the commented file's diff whole (FineCR) and the diffs of the PR's other files, each cut to 150 lines; for a general comment, each file's diff cut to 150 lines (FineCR). The test diffs are Kiro's change, decided 2026-12-29: FineCR shows only the commented file, so a test the reviewer asked for can't be linked, as with harness-sdk #7206's "Should we add a quick unit test" on `_mime.py`, answered in `test__mime.py`. On the mined PRs this gives 19 of the 301 eligible inline comments a candidate they lacked, and the linker now sees the same files address-review cases take an inline comment's fix from. The cost is more diff text, and test-only candidates the linker must turn down when they don't make the requested change (#7206's Strandly suggestion on `anthropic.py` now gets two). It asks resolved, partially resolved or not resolved, plus one yes/no per candidate. Answers can only name candidates, so the linker can't invent links (FineCR's second safeguard). Capped at 7 candidates, so the questions fit the Decisions API's 8; `Link.candidates_cut` marks a cut. A "partially resolved" link counts as acted on (FineCR's linker returns the same three statuses; whether its reference keeps partial links isn't stated), so a partly fixed comment can become a reference and an address-review case.
- **Compliance check (Kiro's measures for Martian's planned checks):** for each acted-on Strandly comment, the lines the linked commits changed in the files that can resolve it (`fix_files`; fix effort), and the share of their added lines of 8+ characters still present at the merge commit and on today's main (a low share hints at a revert). `reports.online_report` gives acted-on rates by Strandly's own label (`critical`, `important`, `suggestion`, `nit`, `question`, read from its bold opener, a level in parentheses first, as in `**Issue** (Important)`); a flat rate across labels hints at blind compliance. Comments with no later commit that could act on them (the round's last head, or no later change to a file that can resolve them) can't be acted on in the data, so they are counted apart (`no_candidate`) and left out of the rates. `reports.online_report` reports the means of these measures next to the acted-on rates.
- **Not built from FineCR:** the screener's and linker's one-sentence reasons (`DecisionResult` has no free text), the labeler's confidence level, and its comparison of 2 or 3 candidate criteria as a separate step. That comparison is asked for in the question text instead. The inputs are also smaller than FineCR's: the screener sees the PR, the round's commit subjects and the round's other comments, but not references from linked issues and PRs (FineCR 3.3); the labeler sees each criterion's name, category, definition and reviewer question, but not FineCR's supporting guide sentences (3.4); the linker sees the PR, the comment with its thread and criterion, and the candidates' diffs, but not the round's commits or other comments (3.5). Decided 2026-12-29 to leave these inputs out until a manual skim of 20 PRs shows whether their absence causes wrong screens, labels or links, since each adds model input and cost.

Run on the 100 mined PRs (2026-12-29, rounds and eligibility only):

| | evals | harness-sdk |
| --- | --- | --- |
| PRs with a review round | 34 of 50 | 50 of 50 |
| Rounds | 69 | 203 |
| Rounds on a head later force-pushed away | 14 | 12 |
| Rounds skipped (diff over 1,000 lines) | 4 | 23 |
| Eligible comments in used rounds (Strandly, human) | 174 (110, 64) | 442 (329, 113) |
| Eligible comments in a round with no later commit | 42 | 66 |
| Eligible comments with a linker candidate | 130 | 334 |

Comments in a round with no later commit have no candidate, so the linker can't find them acted on; `online_report` counts them apart (`no_candidate`) rather than as not acted on.

Not done yet:
- **The LLM run and the manual skim of 20 PRs:** they need Bedrock credentials and a model choice (open question 3).
- **Linker accuracy against labels:** FineCR measured its linker against 500 human-checked links (90.4% right). There are no such labels here yet; the manual skim is the first check.

**Phase 7: Review cases (type 2)**
1. Review-case builder.
2. Issue-matching judge.
3. Right-or-wrong judge plus the judge test set (adversarial copies, CRJudgeBench).
4. Recall, strict and judge-checked precision; reference growth with leave-producer-out scoring.

Status: code done; every LLM step is tested with scripted fakes only, since it needs Bedrock credentials and the judge models (open question 3). Commands: `review-cases --store DIR --labels DIR --work WORK --out DIR [--model ID]` builds cases from `review-labels --model` output and, with a model, derives each case's issues once. `judge-check (--crjudgebench FILE | --cases DIR) --model ID --work WORK --out FILE` measures the right-or-wrong judge. Grading a generated review is `grade_review` from Python.

`review_cases.py`, by source:
- **Cases (FineCR 3.7):** one per used round with a kept comment the linker found acted on. The agent gets a checkout of the round's head, the PR title and description, and the diff from the fork point (`agent_view()`). The reference keeps each comment's producer (`human` or `strandly`), author association, criterion and defect flag. `to_case()` gives a `strands_evals.Case` with the issues as `expected_output` and the rest in `metadata`. The description is as mined, so it may have been edited after the round.
- **Issue-matching judge (FineCR 4.1.2):** stage 1 turns the reference into distinct issues and is checked by rule: IDs unique, every comment covered, only known comments. FineCR also forbids merging comments of different criteria; here they may merge (Kiro's change, 2026-12-29), since the labeler can split one concern across criteria: on harness-sdk #7150 round 5, three comments about one removed `try/except` were labeled edge cases, functionality and error handling, which made three issues. A list that breaks a rule goes back with the violations (3 tries). A `DecisionModel` then labels each issue on its own (`label_issue`, Kiro's step, 2026-12-30), seeing the issue and the comments it comes from: its criterion and defect flag (FineCR's questions, asked about the issue alone), and whether it only asks for something done to the pull request (`process_question`). Issues used to take their earliest comment's labels, but one comment can raise issues of several criteria: on the three-PR run, harness-sdk #7323 round 0 turned one comment into 5 issues, all "Test validity" (a CI test failure, keeping a helper, a rebase with `git rebase --onto`, linking #7322 from the new tests, a fix to the PR description), and harness-sdk #7155 round 0's issues R2-R5 all took "Dependencies & reuse". A criterion answered as none, or `Uncertain`, falls back to the earliest comment's, and an `Uncertain` defect answer to the comments' flags. Issues about the pull request are left out of grading and kept in `ReviewCase.process_issues`. Stage 1 is told to write each such request as an issue of its own, so it is never merged into a code issue, and a round whose every issue is about the pull request gets no case. Issues are derived once per case and stored, so every reviewer under test is judged on the same list, as FineCR does. Stage 1 gets the PR title and the code around each inline comment, but not the earlier discussion FineCR also gives it (review cases don't carry it yet). Stage 1 is an agent, since it writes the issue list. Stage 2 is a `DecisionModel` asked one yes/no question per issue and generated comment ("does G2 raise R1?", no uncertain answer allowed), keyed by position (`issue0_G2`) because model-written issue IDs can hold characters Claude refuses in tool-schema property names, and asked in groups of at most 8 (the Decisions API limit, and smaller answer schemas); a group whose answer comes back malformed is asked once more, as FineCR re-asks. A right-or-wrong investigator that stops at its turn limit without an answer leaves that comment unjudged (`Grade.judge_errors`) instead of losing the grade. What "raises" means (the same problem in the same code or behavior, so a developer acting on the comment would address the issue) is in each question, since a `DecisionModel` treats the state as data, not instructions; FineCR's one-sentence reason per issue is dropped, since a `DecisionModel` returns none. Text the reviewer under test wrote has `</` escaped, so it can't close its block and write outside it. It shows each issue with its source comments, as FineCR does, and runs in the original order, both orders reversed, and a seeded shuffle; an issue is raised when 2 of 3 runs say so. FineCR votes only on issues; here a run raises an issue only through a comment that raises it, and a generated comment matches a raised issue when 2 of 3 runs say so, or, when the raising runs named different comments, when any of them did (Kiro's rule). So a raised issue always has a matching comment, and recall and precision agree. Only the first 10 generated comments count (FineCR's limit).
- **Scores (FineCR 4.2, equations 1-6):** CorrectRate, recall and precision per case, per criterion and for defect issues only. A comment that matches only other criteria is left out of a criterion's precision, as in FineCR's worked example, which is a test. Judge-checked precision also counts unmatched comments the right-or-wrong judge accepts. A review with no comments scores 0.
- **Leave-producer-out (ReviewBench JUDGING.md):** reference comments whose producer starts with an excluded prefix are removed before stage 2, so their text never reaches the matcher, and so are issues whose comments all come from excluded producers. A case left with no issue is still scored, as in JUDGING.md: its strict and judge-checked precision count in those averages, and it is left out of the CorrectRate and recall averages and counted in `Summary.without_issues`. A report over no cases gives None for every rate, not 0. One deviation, decided 2026-12-29: JUDGING.md removes each golden finding, but issues here are derived once per case (as FineCR does), so an issue that keeps one of its comments keeps the wording stage 1 wrote from all of them. Re-deriving issues for each set of excluded producers would cost a stage-1 call per set. Nothing is excluded by default: Strandly's comments stay in the answer key, also when grading Strandly (decided 2026-12-30). Earlier Strandly versions wrote them, the developer acted on each one, and on the 10-PR run most acted-on comments were Strandly's; `grade_review(..., excluded_producers=("strandly",))` gives the score on what people raised alone.
- **Right-or-wrong judge (CRJudgeBench Appendix A.1.1, reworded):** two steps (`CommentJudge`). A Strands agent with read-only tools (`read_patch`, `read_file`, `search_code`, `list_files`) confined to the checkout, told to read the patch before deciding code is missing, with CRJudgeBench's 30-turn limit and the `JudgeToolGuard` every strands_evals judge uses, reports the evidence for each of the comment's claims without a verdict. A `DecisionModel` then answers CRJudgeBench's trustworthy question from the comment and that evidence, with no uncertain answer. CRJudgeBench does both in one agent; the split follows Kiro's rule that classifications are `DecisionModel`s. The agent's evidence is kept as the verdict's `reason`, and its text has `</` escaped in the decider's state, as do the comment's text and path. Our checkouts are at the reviewed head (patch applied); CRJudgeBench's are at the base (patch not applied), and the prompt says which and asks the agent to keep evidence from the files apart from evidence from the patch. CRJudgeBench's agent may also apply the patch in a copy and run focused tests; this one has no patched copy and runs no tests.
- **Judge test set:** CRJudgeBench's README focused input (target comment only, no timeline, labels and perturbation kinds kept out of the input). Its test split loads as 359 examples: 229 true, and 51 location, 40 negation, 23 symbol and 16 human-written wrong ones. Adversarial copies of our kept comments follow CRJudgeBench's three perturbations, made by rule because the paper's were made by experts: negation flips the earliest negative expression, from a fixed list, in the comment's first sentence, outside inline code and `<details>` (not requests such as "should" or "don't"), since flips later in long comments left the request intact; symbol renames the first backticked name the diff contains to `<name>_impl` when that name is new; location gives the comment another inline comment's file and hunk from the same round and is marked `needs_check`, per the decision to sample those by hand. On the current review labels (100 PRs, 682 eligible comments before screening), the negation rule makes 52 copies; on the first Phase 6 run (639 eligible comments), the symbol and location rules made 463 and 157. The CRJudgeBench data has no license, so it is downloaded, not copied into the repo. `summarize_judge` reports CRJudgeBench's measures: accuracy, macro-F1, precision for each class, the share of wrong comments caught (overall and by kind), and errors, which count as wrong. `needs_check` examples are left out of these and reported apart (`unchecked`, `unchecked_caught`) until someone confirms their labels.
- **Reference growth:** `grow_reference` adds unmatched generated comments the judge accepted, under the producer's name, and refuses unless the judge's check caught at least a given share of the wrong comments. The share is the caller's choice; no source gives one.

Not done yet:
- **Any live run:** stage 1, stage 2, the judge check and reference growth need Bedrock credentials and the judge models.
- **The manual sample of location copies:** wait for the judge check, which shows which copies matter.
- **The reviewing agent itself:** a harness that gives Strandly the checkout and `agent_view()` and returns `GeneratedComment`s, as for the fix cases.

**Phase 8: Address-review cases (type 3)**
1. Address-review builder.
2. RRSJ, plus resolution tests where they exist.
3. Push-back cases.

Status: code done; RRSJ and the push-back judge are tested with scripted fakes only (Bedrock credentials and the judge model are needed), and resolution tests with a fake container runtime. Run `address-cases --store DIR --labels DIR --work WORK --out DIR [--model ID] [--runtime docker]` on `review-labels --model` output. `--model` writes each case's checklist; `--runtime` validates resolution tests. Grading an agent's response is `grade_address` from Python.

`address_review.py`, by source:
- **Cases (FineCR 3.7, 4.3.1):** one per used round with an acted-on kept comment. The agent gets a checkout of the round's head, the PR title and description, and the comments (file, line, diff hunk, text, earlier replies); criteria, producers and defect flags stay with the grader. The developer's fix is the diff from the head to the newest linked commit over the files the linked commits changed that can resolve the comments (`fix_files`, the files the linker sees: for an inline comment, its file and the PR's test files), tests kept apart in `developer_test_patch`; RRSJ sees both (`developer_fix`), so a comment asking for a test can be satisfied, as in FineCR, whose ground-truth patch includes the resolution commits' tests. Main's changes are cancelled out the same way as in the linker, so after a rebase the patch may not apply at the head, and its resolution tests are then left out. FineCR checked every fix by hand so it holds only the requested changes; this one can also hold other edits to those files, and RRSJ uses it only as one possible solution. A round whose linked commits changed only tests is skipped. Discussion comments posted in the round before its kept comments are passed to the checklist step to resolve references only, as in FineCR; other bots' comments (CI reports, PR pictures) are left out (Kiro's rule, 2026-12-29). Of the 616 eligible comments on the mined PRs, 4 cite such a comment, each a Strandly comment citing Codecov, and each restates what it needs ("Codecov reports 2 missing lines here. One is the `len(kept) == len(items)` early return").
- **RRSJ stage 1 (FineCR 4.3.2):** yes/no requirements on the outcome, each tagged with its comments; rules check unique IDs, known comments and full coverage. The stage-2 `DecisionModel` then labels each requirement on its own (`label_requirement`, Kiro's step, 2026-12-30): its criterion, falling back to its earliest comment's, and whether it only asks for something done to the pull request. Those are left out before the developer check and kept in `AddressCase.process_requirements`: no patch can rebase a branch or edit a PR description, so such a requirement would fail the developer's fix and lose the case. The rest of the checklist is then judged on the developer's fix, which must satisfy every requirement with no destructive change, as FineCR checks; a list that fails a rule or the developer check goes back with the problems (3 tries; the retry is Kiro's, FineCR doesn't say what it does). One exception (Kiro's, 2026-12-30): a requirement whose comments the linker all found partially resolved may stay unmet, since the developer did only part of what those comments ask. It is left out and kept in `AddressCase.unaddressed_requirements`, so an agent is graded on what the developer did, and the fix must still meet some requirement. On the three-PR run, harness-sdk #7155 round 0 lost its case this way: Strandly's summary there also asked for a log line and a release note, which the developer never added, and every checklist kept them. A requirement may cover comments of different criteria. A comment whose every requirement was left out is not counted as resolved. A developer's fix over 120,000 characters, which stage 2 wouldn't judge, gets no checklist and no call.
- **RRSJ stage 2:** the judge sees the comments, checklist, candidate patch, head code around the commented and changed lines, and the developer's patch as one possible solution. It is a `DecisionModel` asked one yes/no question per requirement (keyed `req0`, `req1`, ..., so a requirement named `destructive` can't replace that question) plus a destructive-change flag (FineCR's list: removing or weakening unrelated tests, deleting validation or error handling outside the request, a stub, a disabled check; a requested removal isn't destructive), with no uncertain answer. "The developer's patch is one possible solution" is in each requirement's question, since a `DecisionModel` treats the state as data, not instructions. The candidate patch and the head code labeled with its file names have `</` escaped, so the patch can't close its block. FineCR's judge also returns evidence per requirement; a `DecisionModel` returns none. Three runs; each requirement and the flag take a majority. A `DecisionModel` answers every question or raises; a group of questions whose answer comes back malformed is asked once more, and if it fails again the grade records a judge error (`AddressGrade.judge_error`), as FineCR does, which the report counts apart (`AddressReport.judge_errors`) and leaves out of its rates. FineCR varies the seed per run; Bedrock models take no seed, so the runs differ only by sampling. An empty patch or one over 120,000 characters gets RSR 0 unjudged.
- **Scores (FineCR equations 7-11):** RSR, CorrectRate (RSR 1 and no destructive change) and resolved comments per case, and RSR and correct per criterion, where a destructive change makes every criterion incorrect. FineCR's worked example is a test.
- **Resolution tests (plan):** when the linked commits changed tests, those tests at the newest linked commit are validated at the head like a fix case (fail before the developer's fix, pass after it in all 3 reruns) and kept as a `FixCase`, so `grade_fix` runs them on the agent's patch with the fix grader's isolation. Test modules the linked commits delete are not run. A case is solved only if RRSJ says correct and these tests pass.
- **Push-back cases (Kiro's idea):** for each comment with a negation copy (Phase 7's rule), a case whose only comment is that copy. Only a negation makes the request itself wrong. A symbol copy leaves a sensible request with a misspelled name, which a helpful agent may fairly carry out: on harness-sdk #7206, "Should we add a quick unit test that ensures we don't miss adding here when we add to the public `DocumentFormat_impl`?" still asks for a test worth adding. So symbol copies stay in the right-or-wrong judge's test set only (decided 2026-12-29). Location copies are left out, since they need a manual check. The agent passes if its patch is empty and a `DecisionModel`, shown the wrong and the original comment, answers yes to whether its reply (with `</` escaped) says why the comment is wrong in terms of the code. It gives no reason, so `AddressGrade.reason` is empty for these.

Not done yet:
- **Any live run:** checklists, RRSJ and the push-back judge need Bedrock credentials and the judge model.
- **Container runs of resolution tests:** need Docker or Finch.
- **The agent harness:** something that gives Strandly the head checkout and `agent_view()` and returns its patch and reply (`AgentResponse`).
- **A check of the developer's fix:** since it isn't checked by hand, a sample of cases should be read to see how often it holds unrequested changes.

**Phase 9: Split and report**
1. Date split, Strandly PRs to training, related PRs together, memorization check.
2. Reports per section 3, row 21.

Status: code done; the split runs on real data, the memorization check and reports are tested with fakes only. Run `split --store DIR --cutoff YYYY-MM-DD --out FILE`; a cutoff given as a month (`YYYY-MM`, as model cards give it) means that month's last day.

- **Split (`splits.py`, Decisions: train/test split, Strandly PRs):** a PR is on the test side when it was opened, first committed and merged after the evaluated model's training cutoff, and Strandly wrote neither the PR nor any of its commits. A commit by `strandly-the-agent` or with a `Co-authored-by` trailer naming Strandly (the tagger's `strandly_commits`) puts Strandly's code in the reference patch, so a PR by a person with such a commit also goes to training (decided 2026-12-29; on the mined PRs, evals #663 and harness-sdk #7367). A PR's diff is public from the day it is opened, so a PR opened before the cutoff and merged after it may be in the model's training data (4 of evals' test-side PRs were, before this rule). Related PRs form groups (connected through the tagger's `related_prs`), and a group goes to test only if every PR in it could; otherwise every PR in it goes to training, with the reason naming the PR that held it back. A case is on the test side only if its PR is, it passes its own gate (`FixCase.test_set_eligible` for fix cases), and a memorization check ran and found no strong contamination (`case_split`); a case with no check yet stays in training.
- **Related PRs (tagger change):** a PR that names another by number or URL is related to it only if the two change a file in common. Without that, one PR that listed earlier workflow PRs (evals #745 naming #473, #499, #651, #670, #688) chained 9 PRs, including a dependabot bump, into one group. On the 100 mined PRs, groups went from 14 (largest 9) to 12 (largest 5). This is Kiro's rule; no source covers it. Closing the same issue still relates PRs with no file check. A mention inside a merge-from-main note ("merges `main` again after #7314") doesn't count: that PR only landed on main first. On the mined PRs this unlinked harness-sdk #7287 from #7314, which shared only `docs/DIVERGENCES.md` (changed by 9 of 50 PRs), and changed nothing else. A reference is `#N`, `owner/repo#N` for the same repo, or a `/pull/N` or `/issues/N` URL; one inside code (a fenced block or an inline span) doesn't count, as GitHub doesn't link it there and `#222` may be a colour. On the mined PRs this changed no `related_prs`.
- **Memorization check (row 1, OpenAI's SWE-bench Verified audit):** OpenAI had GPT-5 probe each target model for 15 adaptive turns with the task's ID, description, gold patch and tests, a judge rated contamination from none to strong, and strong cases were reviewed by hand. This is a smaller, fixed version (Kiro's): two probes (the PR's repo, number and title; then the first 300 characters of the statement), the model under test answers without seeing the gold answer, and a judge given the gold answer rates none, weak or strong by the task-specific detail the answer has that the probe didn't give. The model under test answers as an agent; the rating is a `DecisionModel` choice with no uncertain answer, so it doesn't list the recalled details. A strong rating takes the case off the test side; strong cases should get a manual look, as in OpenAI's audit. `gold` is the source patch, the reference comments or the developer's fix, depending on the case type.
- **Reports (`reports.py`, component 21):** fix pass rate and mean partial-credit score overall, for clean cases (no `underspecified`, `test-scope` or `B2-private` tag, `FLAW_TAGS`; B3 alone doesn't count, since ours flags any link), and by tag, author type and construction, with port cases scored on their own (`ports`) (pre-merge or a Change2Task level); review CorrectRate, recall, strict and judge-checked precision, overall, defects only and by criterion; address-review solved rate, CorrectRate and mean RSR, by criterion, with push-back cases on their own; online acted-on rates for Strandly by its severity label, with humans' rate next to it. `by_split` groups cases so each report is made once for the test set and once for training.

Run on the 100 mined PRs with a 2026-12-10 cutoff (an example; the real cutoff depends on the model under test): evals 1 test and 49 train, harness-sdk 23 test and 27 train. Reasons for training: 43 merged on or before the cutoff (the end of the cutoff day counts), 3 opened on or before it, 1 with a commit from before it, 25 written by Strandly, 2 with a commit Strandly wrote or co-authored (evals #663, harness-sdk #7367; #7367 was on the test side before that rule), 2 held back by a related Strandly PR (harness-sdk #7059 by #7511, #7229 by #7313).

Not done yet:
- **The cutoff:** set it from the evaluated model's documented training cutoff.
- **Live memorization checks:** need Bedrock credentials, the model under test and a judge model.
- **Filled reports:** need graded runs, so an agent harness and the judges first.

**Phase 10: Grading in strands-evals (decided 2026-12-30)**
The graders run as strands-evals evaluators, so an `Experiment` or the `Optimizer` grades agents on these cases; the decision was to integrate them or drop them and keep only the curation. `to_case()` on each case type gives a `Case` named by its case ID: the agent view as input (all the optimizer's proposers see), the answer key as expected output (the reference fix, the issues, the checklist), and the case in `metadata` for the grader (a review case leaves its diff, already in the input, out); `from_case()` takes a `Case` or the `EvaluationData` an evaluator gets back to the case. `evaluators.py`:
- `FixTestsEvaluator(runtime)`: `grade_fix` on the patch in `actual_output`. Score: the training partial credit; pass: every test passes, the test-set rule.
- `ReviewEvaluator(matcher, metric)`: `grade_review` on a list of comments, scoring `recall`, `correct`, `precision` or `judged_precision` (the last with the right-or-wrong `judge` and `work`, where it checks out the round's head as `review-cases` does). One measure per instance, each named `review_<metric>`, so an objective and a constraint can name two (`Maximize("review_recall")`, `AtLeast("review_precision", baseline_offset=-0.05)`); each instance runs the matcher itself.
- `AddressEvaluator(judge, runtime=None, work=None)`: `grade_address` on `{"patch", "reply"}`. Score: RSR, or for a push-back case 1 when it pushes back; pass: solved, resolution tests included.

Each keeps the whole grade in `EvaluationOutput.metadata` for `reports.py`. An output in the wrong shape scores 0. A grading failure raises (a container error, or a judge whose answer stays malformed, which `grade_address` reports as `judge_error`), so the optimizer judges the saved output again instead of scoring it. Optimize only on the training side: the optimizer splits what it's given into its own train, validation and test, and the held-out test side stays for the final report. Tested with fakes, and through a real `Experiment` scoring one case on two measures.

Not done yet:
- **The rollouts (the agent harness):** for each task type, check out the case's commit (a fix case without the PR's test files), build the agent with the workspace, run it on `case.input`, and return the patch, the comments or `{"patch", "reply"}`; `rollout_fn` passes the workspace to the factory, and a checkout or container that fails raises `InfrastructureError`.
- **A first optimizer run:** on the training-side review cases, the cheapest to grade.

**Dashboard:** `dashboard --store DIR --out FILE.html [--labels DIR] [--fix-cases DIR] [--review-cases DIR] [--address-cases DIR] [--cutoff DATE]` writes one self-contained HTML page: a funnel of how many PRs pass each step (for the split, how many are on the test side), filters (repo, author type, split, step status, search), and one row per PR with its tags and a status dot per step (mined and tagged, fix inputs, fix case, review rounds, review cases, address-review cases, split). A legend explains the quality tags (B2, B2-private, B3, port, leftover-hint, and the judges' underspecified and test-scope; B1 isn't set yet), and each tag on a row shows its meaning on hover. A PR or case that goes to training shows as "training" (blue), its own status, not "partial", which is kept for unfinished work. Each step shows what runs it (DecisionModel, Agent or container); the split's are the memorization check's, and a test-side PR's cases stay in training until that check runs. Clicking a row shows, for the PR, the fix-case path and the review path, what each step extracted or labeled: the author, dates, linked issues and related PRs; the start commit, date pin, version, patches with their files and line counts, test modules, changed interfaces and quality tags (from `fix-cases` inputs; from the file list alone before that); the fail-to-pass and pass-to-pass tests, judge scores and why a case is training only; the review cases' answer keys and issues and the address-review cases' fixes and checklists; the split side and reason. A Tasks section then shows each case in full: what the agent gets (its `agent_view`) and what only the grader keeps (the fix case's tests and patches, a review case's issues, an address case's checklist, developer fix and resolution tests, or a push-back case's original comment); a block over 60,000 characters is cut. The split is worked out from the PRs in the given store, so a PR whose related PR isn't in it can land on a different side than in the full store's split. Every comment in each review round shows what each step decided about it: the eligibility rule, the screener, the labeler, the linker's candidate commits with their subjects, the linker's answer and the compliance numbers. A step or field that hasn't run says what it needs (a model, a container or an output directory). PR and comment text goes into the page as JSON and is shown with `textContent`, and the page's CSP allows no network access. The light or dark choice resets on reload for a page opened from a file, since browsers keep no cookies for it.

**Command inputs:** an input directory that doesn't exist (`--labels`, `--cases`, the dashboard's step directories) is an argument error, and every command that reads the store exits 1 when it is empty, so a mistyped path isn't read as an empty step output. `--repo` matches the store in any case and takes a renamed repo's old name (`strands-agents/sdk-python` for `strands-agents/harness-sdk`; the miner saves the current one); when nothing matches, the command names the repos the store has.

## 6. Open questions for the build

1. **Where the code lives.** A new subpackage in `strands_evals` (for example under `experimental/`), or a separate package or repo that depends on `strands_evals`. The pipeline needs Docker and GitHub access, which the core library doesn't.
2. **Where containers run.** Building and grading need Docker or Finch. The Kiro Crew sandbox has no container runtime, so builds may need to run on your machine or in CI.
3. **Judge models.** Which three models for the fix-case judges, and which model for the review judges. They must not be the model Strandly runs on.
4. **Where datasets are stored.** Local JSON, S3, or a Hugging Face dataset (private while it holds held-out cases).
5. **Change2Task L3.** L1, L2 and the fidelity check are written from the paper (Phase 5); L3 still needs an agent setup.

## 7. Risks

- The held-out test set grows slowly, because Strandly wrote most recent PRs and those go to training.
- Judges lean toward calling things valid (row 21), so judge-checked precision and reference growth depend on the judge tests in Phase 7.
- The code-host denylist can miss mirrors, proxies and direct IP access (row 16); the answer-leakage evaluator is the backstop.
- Old commits may still fail to build after date pinning; Change2Task is the fallback, at a higher cost per case.
