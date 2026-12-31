# Agent Guidance

- **Toolchain:** Python 3.13+ managed with `uv`. Keep runtime `dependencies = []` (stdlib only). Dev tools are `ruff`, `ty`, `pytest`, and `pytest-asyncio`.
- **Verification gate:** Run `uv run ruff format --check .`, `uv run ruff check .`, `uv run ty check --error-on-warning`, `uv audit --preview-features audit-command`, `uv run pytest -q`, and `uv build`. When editing `.github/workflows/`, also run `uvx zizmor .github/workflows/`.
- **Type checking:** `ty` is the sole type checker and covers both `src/` and `tests/` with `--error-on-warning`. Do not add `mypy` or `pyright` configs or `# type: ignore` workarounds where proper typing works.
- **Public repository hygiene (strict):** Everything committed to this repository, its commit messages, and its PR descriptions is public-facing. Never commit or mention internal/personal hostnames, local machine names, private LAN/VPN IPs, personal absolute home paths, private dotfiles or local note directories, internal issue/chat/ticket IDs, employer or customer names, credentials, or AI attribution footers. Treat every diff as publishable to an external open-source audience.
- **Architecture boundaries:**
  - `src/daemond/store.py` owns SQLite persistence, schema migrations, and retention pruning.
  - `src/daemond/supervisor.py` owns durable mailbox semantics, turn lifecycle, arm hooks, idle reaping, and worker coordination.
  - `src/daemond/providers/` owns ACP JSON-RPC framing (`acp_client.py`) and provider-specific profiles/quirks (`acp.py`). Keep provider-specific flags, bare profiles, and ACP workarounds out of `supervisor.py` and `store.py`.
  - `src/daemond/daemon.py` and `src/daemond/client.py` own Unix socket IPC, daemon locking, and version-skew checks.
- **Tests:** Exercise real SQLite stores, supervisor state transitions, and stdio subprocesses (using lightweight fake ACP servers over real pipes) rather than mocking internal methods. Keep live provider tests opt-in (`DAEMOND_LIVE_ACP=1`).
- **Pre-PR review:** Read [REVIEW.md](REVIEW.md) and run the repo-local review skill (`.agents/skills/review/SKILL.md`) against your branch diff before opening or updating a PR.
- **Releases:** Releases bump `pyproject.toml` + `uv.lock`, push a `vX.Y.Z` tag, and publish attested wheel/sdist artifacts through `.github/workflows/release.yml`.
