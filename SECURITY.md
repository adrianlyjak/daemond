# Security Policy

## Scope

Daemond runs as a local daemon owned by a single user over a Unix domain socket (`0600`) inside a private state directory (`0700`), launching local ACP provider subprocesses using the host user's installed CLIs.

Security-sensitive boundaries include:

- Isolation of the Unix socket, lock file, SQLite database, and bare auth symlinks (`0700` dirs, `0600` files)
- Stripping provider API keys (`ANTHROPIC_API_KEY`, `OPENAI_API_KEY`, `CODEX_API_KEY`, `GEMINI_API_KEY`, `GOOGLE_API_KEY`) and dispatcher session variables from worker environments
- Enforcing explicit permission modes (such as `--permission-mode dontAsk`) and sandbox/approval settings
- Handling untrusted or malformed JSON-RPC stdout/stderr from ACP subprocesses and bounded frame decoding (`MAX_FRAME_BYTES`)
- Preventing unintended command execution or privilege/path confusion in `--arm`, `--bare`, and `--system-prompt-file`

## Reporting a Vulnerability

Please do not open a public GitHub issue for security vulnerabilities. Report vulnerabilities privately via GitHub Security Advisories on this repository so they can be verified and patched before public disclosure.

Include a clear description of the boundary crossed, reproduction steps, and affected Daemond version.
