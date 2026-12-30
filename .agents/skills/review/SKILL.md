---
name: review
description: 'Review a branch, PR, or uncommitted diff against REVIEW.md and public-repo hygiene rules before opening, merging, or syncing a release.'
argument-hint: '[target] [--fix]'
---

# Review

Review a change against [REVIEW.md](../../../REVIEW.md) and [AGENTS.md](../../../AGENTS.md) before opening a PR, merging, or syncing a release to a public repository. Catch internal leaks, security flaws, durability/lifecycle bugs, provider boundary violations, and bloat while keeping diffs small.

$ARGUMENTS

## Arguments

```text
review [target] [--fix]
```

- `target`: branch diff, PR number or URL, file path, or `uncommitted`. Default: uncommitted changes if present, otherwise `origin/main...HEAD`.
- `--fix`: apply accepted `blocker`, `major`, and `cut` fixes, re-run the full verification gate, and report the diff size delta. Without `--fix`, review only.

## Process

### 1. Recover Context

1. Read `REVIEW.md` and `AGENTS.md` at the repository root. `REVIEW.md` is the single source of truth.
2. Inspect the full scope:
   - `git diff --stat <base>...HEAD` (separate `src/`, `tests/`, `.github/`, and docs)
   - `git log <base>..HEAD --oneline` (audit commit messages and trailers too)
   - Surrounding callers and schema/migration code so every finding rests on real code.

### 2. Mandatory Public-Repo Leak Audit (Blocker Pass)

Audit the entire diff, added/modified files, commit messages, and PR title/body as an external open-source reader:

1. Check for private hostnames, personal machine names, LAN/VPN IPs, or personal absolute home paths (`/home/<user>`, `/Users/<user>`).
2. Check for private dotfiles, local note or scratch directories, internal skills/automation paths, employer/customer names, or private issue/chat/ticket references.
3. Check for real secrets, tokens, session IDs, transcripts, or unredacted host logs.
4. Check for AI attribution trailers/footers or narrated build/plan references.

Any leak is a `blocker` and must be removed before merge or release.

### 3. Triage Architecture, Security, and Durability

1. **Group touched files by layer:** `cli.py`, `client.py`/`daemon.py` (IPC & skew), `supervisor.py` (mailbox/lifecycle/arm), `store.py`/`maintenance.py`/`usage_report.py` (SQLite & retention), `providers/` (ACP client & adapters), `.github/workflows/`, tests, and docs.
2. **Security & isolation:** Verify `0700`/`0600` permissions, env-var stripping, fail-closed permission/sandbox flags, bounded frame/stderr/output reads, parameterized SQL (`?` placeholders, `# noqa: S608` only on internal allowlists), and SHA-pinned least-privilege workflows (`uvx zizmor .github/workflows/`).
3. **Provider boundaries:** Flag provider-specific branching or ACP protocol details leaking into `supervisor.py`, `store.py`, or `daemon.py`.
4. **Durability & compatibility:** Trace crash recovery (`ambiguous` vs `failed`), subprocess-group draining on cancel/stop/timeout, SQLite migrations on existing state directories, and daemon version-skew handling when workers are busy.

### 4. Audit Code, Tests, and Copy

- Check normal, failure, timeout, and cancellation paths.
- Flag dead code, unused flags/keys, speculative fallbacks without a named released writer, and drive-by edits as `cut`.
- For each new or changed test, name the production break that would make it fail and verify it tests real boundaries (SQLite, sockets, subprocess pipes) rather than mocking internal methods.
- Verify docs (`README.md`, `AGENTS.md`, `REVIEW.md`) stay concise and describe current behavior.

### 5. Avoid Reviewer Failure Modes

- Structural, leak, security, and durability defects count even when tests pass.
- Do not bloat the diff with speculative guards or redundant tests.
- Cut before adding. Passing a clean diff with `PASS` is a win.

## Output

Start with the baseline `git diff --stat` summary (`src/`, `tests/`, `.github/`, docs) and the public-leak audit verdict (`CLEAN` or findings).

If no real issues or cuts remain, report `PASS` and note any behavior that warrants live multi-provider E2E verification.

Otherwise, list numbered findings with:
- Severity: `blocker`, `major`, or `cut`
- Exact `file:line` (or commit/PR field)
- Concrete trigger and consequence (or why it leaks / is unnecessary)
- Smallest concrete fix

## Fix Mode (`--fix`)

When `--fix` is requested:
1. Apply only verified `blocker`, `major`, and `cut` items.
2. Run:
   - `uv run ruff format --check .`
   - `uv run ruff check .`
   - `uv run ty check --error-on-warning`
   - `uv audit --preview-features audit-command`
   - `uv run pytest -q`
   - `uv build`
   - `uvx zizmor .github/workflows/` (if workflows changed)
3. Report what changed, what was cut, and the resulting `git diff --stat`.
