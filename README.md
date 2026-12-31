# daemond

Your coding agent can shell out to `claude -p` or `codex exec`, but once a run starts it cannot check in on it, steer it, or pick the conversation back up. `daemond` gives your main coding agent one CLI for running Claude, Codex, and Antigravity as persistent background subagents over the Agent Client Protocol (ACP).

Each worker keeps its inbox, output events, usage counters, and provider session ID in SQLite behind a local Unix socket daemon, so your agent can follow output, send follow-ups, fork a session, switch models, or cold-resume a worker after its process stops.

```text
daemond CLI
    |
    | Unix socket (0600)
    v
local daemon --> SQLite inbox, events, usage
    |-- claude --> stdio ACP --> claude-agent-acp (reuses installed claude CLI)
    |-- codex  --> stdio ACP --> codex-acp (reuses installed codex CLI)
    `-- agy    --> stdio ACP --> agy acp --dangerously-skip-permissions
```

Zero runtime dependencies (Python 3.13+ standard library only). Daemond runs against your installed subscription-backed CLIs and strips `ANTHROPIC_API_KEY`, `OPENAI_API_KEY`, `CODEX_API_KEY`, `GEMINI_API_KEY`, and `GOOGLE_API_KEY` from every worker environment.

Docs: [adrianlyjak.github.io/daemond](https://adrianlyjak.github.io/daemond/)

## Install

Install with [`uv`](https://docs.astral.sh/uv/):

```bash
uv tool install daemond
```

Or from a local checkout:

```bash
uv tool install .
```

### Provider setup

Each provider uses its existing local CLI login:

- `claude`: install `@agentclientprotocol/claude-agent-acp` on `PATH` (or under `~/.local/share/daemond/acp`, or set `DAEMOND_CLAUDE_ACP_BIN`). Daemond passes `CLAUDE_CODE_EXECUTABLE` so it reuses your installed `claude` CLI.
- `codex`: install `@agentclientprotocol/codex-acp` on `PATH` (or under `~/.local/share/daemond/acp`, or set `DAEMOND_CODEX_ACP_BIN`). Daemond passes `CODEX_PATH` so it reuses your installed `codex` CLI.
- `agy`: built into the `agy` binary (`agy acp`). Override with `DAEMOND_AGY_BIN`.

## Quickstart

The first command starts a local daemon for the state directory on demand. Every command prints JSON.

```bash
daemond spawn --name researcher --provider codex --cwd "$PWD" "Read the repository and report the main risk."
daemond recv researcher --follow --timeout 2m
daemond send researcher "Check the migration path too."
daemond wait researcher --timeout 5m
daemond fork researcher --name alt-plan "Try the alternate migration plan."
daemond set-model researcher --model gpt-6-luna --reasoning-effort low
daemond status
daemond usage --since 2h --table
daemond stop researcher
```

Pass `-` as the prompt for `spawn` or message for `send` to read from stdin. Use `--state-dir <dir>` for an isolated daemon and database:

```bash
daemond --state-dir /tmp/daemond-demo spawn --name demo --provider codex --cwd "$PWD" "Reply with READY."
```

## Core commands

| Command | What it does |
| --- | --- |
| `spawn` | Create a durable named worker and start its first turn (`--max-active`, `--stop-on-finish`, `--wait [--timeout]`). Names are permanent; `send` resumes a stopped worker. |
| `send` | Deliver a message (`--mode auto\|steer\|next\|interrupt`). Commits to SQLite before provider I/O. |
| `recv` | Read append-only events (`--after CURSOR`, `--follow`, `--timeout`). Never consumes events. |
| `wait` | Block until one or more workers reach a terminal turn state (`completed`, `failed`, `interrupted`, `stopped`). |
| `status` | List active workers (`--tag`, `--prefix`, `--all`, `--limit`, `--state`) or inspect one worker's full record, inbox, attribution, and context tokens. |
| `history` | Inspect a worker's recorded events, attribution, and token usage. |
| `fork` | Branch an idle or stopped worker's ACP session via `session/fork` into a new worker (optionally with a new `--cwd` or `--model`). |
| `set-model` | Change an idle or stopped worker's `--model` and `--reasoning-effort` in place over ACP while keeping history. |
| `arm` | Register a callback command to run when a worker finishes, fails, stops, or hits `--deadline` (default `2h`). Also available inline at the end of `spawn` or `fork` via `--arm <cmd> [args...]`. |
| `budget` | Set, list, or clear estimated API-USD spend caps per `--tag` or `--prefix` (optionally `--provider`). Refusals exit with status `3` (`budget_exceeded`). |
| `stop` | Close the provider subprocess (`session/close`) while keeping the worker and provider session ID in SQLite for cold resume. |
| `usage` | Read-only token and cost rollup over `daemond.sqlite3` (`--prefix`, `--tag`, `--provider`, `--since`, `--until`, `--table`). |
| `prune` | Preview or apply diagnostic payload retention (`--keep-days`, `--apply`, `--vacuum`). |
| `daemon` | Inspect or control the local supervisor (`daemon status`, `daemon restart [--force]`, `daemon stop`). |

## Delivery, durability, and isolation

- **Mailbox semantics:** Every input is committed in SQLite before provider I/O. If the supervisor exits after submission begins but before provider acknowledgement is durable, Daemond records `ambiguous` rather than risking double delivery.
- **Message modes:** `auto` uses mid-turn ACP `_session/steering` on Claude and Codex, and queues in SQLite on `agy`. `steer` requires an active steering-capable turn; `next` always queues; `interrupt` cancels the active turn and starts the replacement on the same warm session.
- **Idle timeout and cold resume:** An inactive provider subprocess stops automatically after 5 minutes (`DAEMOND_IDLE_TIMEOUT_SECONDS`, `0` disables). The worker row and provider session ID remain in SQLite, so the next `send` cold-resumes via `session/resume` or `session/load`.
- **Safe upgrades:** A running daemon writes its version to `daemon.json`. On CLI upgrade, the CLI restarts an idle stale daemon automatically, and refuses to interrupt mid-turn workers unless you run `daemond daemon restart --force`.
- **Completion hooks (`arm`):** Runs a command once (60s timeout) with `DAEMOND_ARM_ID`, `DAEMOND_WORKER`, `DAEMOND_WORKER_ID`, `DAEMOND_OUTCOME`, `DAEMOND_QUEUED`, `DAEMOND_EVENT_ID`, and optional `DAEMOND_TAG` and `DAEMOND_ERROR`.
- **Stage-runner flags on `spawn`:** `--max-active N` (requires `--tag`) fails fast with exit code `4` (`limit_exceeded`) if `N` workers under that tag are already `idle` or `running`. `--stop-on-finish` stops a worker once its turn completes with nothing queued, freeing its slot before `--arm` fires `DAEMOND_OUTCOME=completed`. `--wait [--timeout DUR]` blocks until turn end (stopping on timeout) and includes `outcome`, `timed_out`, `final_message`, and `usage` in the response.
- **Spend caps (`budget`):** Caps persist in SQLite across daemon restarts, use the same estimated API-USD accounting as `usage` (including bare workers and in-flight Codex rollouts), let already-running turns finish, and refuse new `spawn`, `fork`, or new-turn `send` with exit code `3` (`budget_exceeded`).
- **Retention:** Once a day, Daemond replaces `provider.raw` and `assistant.delta` payloads older than 30 days (`DAEMOND_RETENTION_DAYS`, `0` disables) on stopped workers and deletes expired settled arm rows while preserving final assistant messages, cursors, and usage.

## Provider options

- `--bare`: runs a lean worker without user MCP servers, skills, plugins, or extra rules while keeping local file and shell tools working (inherited on `fork`, preserved across cold resume).
- `--system-prompt <text>` / `--system-prompt-file <path>`: appends system instructions across `session/new`, `session/resume`, and `session/load` (`-` reads stdin).
- `--model` / `--reasoning-effort`: applied via ACP `session/set_config_option` (with `session/set_model` fallback for combined `agy` model IDs like `gemini-4-neon-high`).
- `--tag <tag>`: immutable attribution tag stored on the worker and exported as `DAEMOND_ATTRIBUTION_TAG` alongside `DAEMOND_WORKER_ID`.
- **Permissions and sandboxes:** Claude defaults to `bypassPermissions` and supports `--permission-mode dontAsk` (denies `session/request_permission` client-side) plus automatic `/compact` at `--compact-tokens` (default `400000`, `0` disables). Codex defaults to `agent-full-access` and maps `--sandbox` / `--approval-policy`. `agy` runs `agy acp --dangerously-skip-permissions` and rejects Claude/Codex permission flags.

## Development

```bash
uv sync --all-extras
uv run ruff format --check .
uv run ruff check .
uv run ty check --error-on-warning
uv audit --preview-features audit-command
uv run pytest -q
uv build
```

## License

MIT. See [LICENSE](LICENSE).
