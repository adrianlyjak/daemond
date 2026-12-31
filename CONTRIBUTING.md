# Contributing

Daemond is a zero-runtime-dependency Python 3.13+ CLI and local supervisor managed with `uv`.

## Development Setup

```bash
uv sync --all-extras
```

Run the full local verification gate before opening a pull request:

```bash
uv run ruff format --check .
uv run ruff check .
uv run ty check --error-on-warning
uv audit --preview-features audit-command
uv run pytest -q
uv build
```

If you change `.github/workflows/`, also audit the workflow files with `uvx zizmor .github/workflows/`.

## Guidelines

- Keep runtime dependencies empty (`dependencies = []` in `pyproject.toml`); stick to the Python standard library.
- Read [REVIEW.md](REVIEW.md) before opening a PR.
- Keep pull requests focused, small, and tested against real failure modes (mock at process/IO boundaries only).
- Never include secrets, personal paths, private hostnames, or internal tooling references in code, tests, docs, commits, or PR descriptions.
