# Review Guidelines

Daemond is an open-source, zero-dependency Python 3.13+ supervisor for durable Claude, Codex, and Antigravity (`agy`) workers over stdio ACP. Reviews enforce strict public-repo hygiene, host security, durable SQLite/IPC invariants, clean provider boundaries, and lean diffs.

## Public Repository Hygiene and No Internal Leakage

Treat every file, comment, test fixture, commit message, and PR description as public open-source output. Any internal leakage is a **blocker**:

- **Zero private environment or infrastructure leakage.** Never commit personal machine or host names, private LAN/VPN IPs, user home paths (`/home/<user>`, `/Users/<user>`), private dotfiles or local note directories, internal automation/cron references, or internal URLs.
- **Zero private organizational or project leakage.** Never reference employer names, customer names, internal repositories, private Slack/chat threads, Linear/Jira ticket IDs, incident IDs, or unreleased internal roadmaps.
- **Zero credentials or real session data.** Never commit API keys, OAuth tokens, real session transcripts, rollout dumps, or SQLite databases. Test fixtures must use clearly synthetic dummy values.
- **No process narration or AI attribution.** Do not reference local plan docs, handoffs, or agent skills in commits or PR descriptions, and do not add AI co-author or generated-by footers.

## Scope and Dependencies

- **Pure supervisor and ACP runtime scope.** Keep Daemond focused on durable worker mailboxes, stdio ACP lifecycle, SQLite event/inbox/usage persistence, daemon IPC, and CLI ergonomics. Reject orchestration frameworks, prompt-engineering libraries, or non-ACP provider transports.
- **Zero runtime dependencies.** `dependencies = []` in `pyproject.toml` is a hard contract. Use the Python 3.13+ standard library only.
- **Lean dev toolchain.** Keep dev tooling minimal (`uv`, `ruff`, `ty`, `pytest`, `pytest-asyncio`). Do not reintroduce `mypy`, `bandit`, `pip-audit`, or redundant wrappers when `ruff`, `ty`, and `uv audit` already cover the check.

## Security and Isolation

- **Keep permissions tight.** State directories must be `0700`; Unix sockets, lock files, and auth/lock files created by Daemond must be `0600`. Verify symlink handling (`--bare` auth symlinks, socket cleanup) cannot clobber arbitrary user files.
- **Strip provider credentials and dispatcher env vars.** Never allow `ANTHROPIC_API_KEY`, `OPENAI_API_KEY`, `CODEX_API_KEY`, `GEMINI_API_KEY`, `GOOGLE_API_KEY`, or parent dispatcher session vars to leak into worker subprocesses, SQLite error fields, or logs.
- **Honor permission and sandbox flags.** `--permission-mode dontAsk`, Codex `--sandbox` / `--approval-policy`, and unsupported-flag rejections for `agy` must fail closed. Never silently widen permissions or ignore an unsupported safety flag.
- **Bound untrusted subprocess IO and SQL.** Enforce `MAX_FRAME_BYTES` / `MAX_EVENT_BYTES` / bounded stderr and arm output captures. All SQL queries must parameterize user/provider data with `?` placeholders; any dynamic SQL clause must come strictly from internal allowlists and carry `# noqa: S608`.
- **Harden GitHub Actions.** Pin every `uses:` to a full 40-character commit SHA with `# vX.Y.Z`, set top-level `permissions: {}` and `persist-credentials: false` on every checkout, pass `github.event.inputs.*` via `env:` (never inline in `run:`), keep write/OIDC/attestation permissions out of any job that runs `uv sync`, `pytest`, or `uv build`, and keep `uvx zizmor .github/workflows/` clean.

## Architecture, Durability, and Lifecycle

- **Preserve mailbox and crash invariants.** Inbox rows commit durably before provider I/O. If delivery fails after submission begins without durable acknowledgement, record `ambiguous` rather than risking silent double delivery. Preserve append-only event IDs and non-destructive `recv --after` cursors.
- **Keep provider quirks inside `src/daemond/providers/`.** Provider profiles, ACP capability quirks, bare-profile setup, and adapter binary resolution belong in `providers/acp.py` and `providers/acp_client.py`. Flag provider-specific branching creeping into `supervisor.py`, `store.py`, or `daemon.py`.
- **Drain subprocess groups and cancel tasks cleanly.** Always terminate/drain spawned ACP process groups and `--arm` subprocesses on stop, timeout, cancellation, and daemon shutdown so orphan processes do not leak.
- **Schema and daemon compatibility.** Trace existing SQLite databases upgrading from prior releases (idempotent `ALTER TABLE` / migration checks under locks) and verify daemon version-skew checks (`daemon.json`, minimum feature versions, busy-worker restart guard) do not silently drop new CLI options.
- **No silent drops on failure.** Provider exits, RPC errors, and version skew must transition workers/messages deterministically and surface actionable errors instead of hanging `wait` forever.

## Lean Diffs and Tests

- **No dead code or speculative machinery.** Every new flag, config key, helper, export, and migration branch must have a live caller or a named released-version compatibility reason.
- **No drive-bys.** Keep untouched code and formatting byte-identical unless required by the task.
- **Real-boundary tests.** Test real SQLite stores, real Unix sockets, and real subprocess pipes (with fake ACP scripts) rather than mocking internal supervisor or store methods. Every new test must fail if the corresponding production behavior breaks.
- **Timeless docs.** `README.md` describes current behavior concisely; put release and migration notes in PR descriptions or GitHub Releases.
