from __future__ import annotations

import argparse
import asyncio
import fcntl
import json
import os
import shutil
import sys
from pathlib import Path
from typing import Any, NoReturn

from . import __version__
from .client import Client, ClientError, default_state_dir
from .daemon import AlreadyRunning, serve
from .models import (
    JsonObject,
    Provider,
    ReasoningEffort,
    WorkerState,
    capture_caller_path,
    dispatcher_from_environment,
    resolve_executable_path,
    validated_config,
)
from .providers.acp import (
    DEFAULT_APPROVAL_POLICY,
    DEFAULT_COMPACT_TOKENS,
    DEFAULT_SANDBOX,
    find_acp_command,
)
from .supervisor import DEFAULT_ARM_DEADLINE_SECONDS


def _stdin_text(value: str | None) -> str | None:
    if value != "-":
        return value
    text = sys.stdin.read()
    if not text.strip():
        raise ValueError("stdin must not be empty or whitespace-only")
    return text


def _resolve_system_prompt(
    text: str | None, file_path: str | None, *, prompt_uses_stdin: bool
) -> str | None:
    if text is not None and file_path is not None:
        raise ValueError("--system-prompt and --system-prompt-file are mutually exclusive")
    if file_path is not None:
        if file_path == "-":
            if prompt_uses_stdin:
                raise ValueError("cannot read both --system-prompt-file and prompt from stdin")
            return _stdin_text("-")
        path = Path(file_path).expanduser()
        if not path.is_absolute():
            path = Path.cwd() / path
        if not path.exists():
            raise FileNotFoundError(f"system prompt file not found: {path}")
        if path.is_dir():
            raise ValueError(f"system prompt path is a directory: {path}")
        resolved = path.read_text(encoding="utf-8")
        if not resolved.strip():
            raise ValueError(f"system prompt file must not be empty or whitespace-only: {path}")
        return resolved
    if text is not None:
        if text == "-":
            if prompt_uses_stdin:
                raise ValueError("cannot read both --system-prompt and prompt from stdin")
            return _stdin_text("-")
        if not text.strip():
            raise ValueError("--system-prompt must not be empty or whitespace-only")
        return text
    return None


def _duration(value: str) -> float:
    suffixes = {"ms": 0.001, "s": 1.0, "m": 60.0, "h": 3600.0}
    for suffix, multiplier in suffixes.items():
        if value.endswith(suffix):
            try:
                return float(value[: -len(suffix)]) * multiplier
            except ValueError as error:
                raise argparse.ArgumentTypeError(f"invalid duration: {value}") from error
    try:
        return float(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError(f"invalid duration: {value}") from error


def _resolve_arm_payload(arm_argv: list[str], *, deadline: float) -> JsonObject:
    if not 0 < deadline < float("inf"):
        raise ValueError("arm deadline must be positive and finite")
    executable = shutil.which(arm_argv[0])
    if executable is None:
        raise ValueError(f"arm command not found: {arm_argv[0]}")
    payload: JsonObject = {
        "argv": [resolve_executable_path(executable), *arm_argv[1:]],
        "cwd": os.getcwd(),
        "deadline": deadline,
    }
    if caller_path := capture_caller_path():
        payload["path"] = caller_path
    return payload


def _build_parsers() -> tuple[argparse.ArgumentParser, dict[str, argparse.ArgumentParser]]:
    parser = argparse.ArgumentParser(prog="daemond")
    parser.add_argument("--version", action="version", version=__version__)
    parser.add_argument("--state-dir", type=Path, default=default_state_dir())
    subparsers = parser.add_subparsers(dest="command", required=True)

    spawn = subparsers.add_parser(
        "spawn",
        usage=(
            "%(prog)s [-h] --name NAME --provider {claude,codex,agy} [options] "
            "[prompt] [--arm <cmd> [args...]]"
        ),
        epilog=(
            "To arm the worker in one step, place --arm <cmd> [args...] last:\n"
            '  daemond spawn --name researcher --provider codex --cwd "$PWD" '
            '"Check risk." --arm ./wake-me.sh'
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    spawn.add_argument("--name", required=True)
    spawn.add_argument("--provider", required=True, choices=("claude", "codex", "agy"))
    spawn.add_argument("--cwd", default=".")
    spawn.add_argument("--model")
    system_prompt_group = spawn.add_mutually_exclusive_group()
    system_prompt_group.add_argument(
        "--system-prompt",
        help="append text to the provider's system prompt, or - to read stdin",
    )
    system_prompt_group.add_argument(
        "--system-prompt-file",
        metavar="PATH",
        help=(
            "read text to append to the provider's system prompt from PATH "
            "(relative to caller CWD), or - to read stdin"
        ),
    )
    spawn.add_argument("--permission-mode")
    spawn.add_argument(
        "--bare",
        action="store_true",
        help=(
            "exclude MCP servers, user skills, plugins, and extra rules/settings "
            "while keeping core local file and shell tools"
        ),
    )
    spawn.add_argument(
        "--trust-workspace",
        action="store_true",
        help=(
            "record Claude's or agy's workspace trust for this worker's directory "
            "instead of stopping at the prompt"
        ),
    )
    spawn.add_argument(
        "--compact-tokens",
        type=int,
        help=(
            "claude only: send /compact when a turn ends with the context past this many "
            f"tokens (default: {DEFAULT_COMPACT_TOKENS}, 0 disables)"
        ),
    )
    spawn.add_argument("--sandbox", help=f"Codex sandbox (default: {DEFAULT_SANDBOX})")
    spawn.add_argument(
        "--approval-policy", help=f"Codex approval policy (default: {DEFAULT_APPROVAL_POLICY})"
    )
    spawn.add_argument(
        "--reasoning-effort",
        choices=tuple(item.value for item in ReasoningEffort),
        help=(
            "reasoning effort for this worker: codex accepts minimal..xhigh, "
            "claude and agy accept low..max"
        ),
    )
    spawn.add_argument(
        "--tag",
        dest="attribution_tag",
        help=(
            "attribution tag kept for this worker's lifetime and reported in "
            "status and history; a later send never changes it"
        ),
    )
    spawn.add_argument(
        "--max-active",
        type=int,
        help=(
            "require fewer than N active (idle or running) workers under --tag, "
            "exiting 4 (limit_exceeded) if full"
        ),
    )
    spawn.add_argument(
        "--stop-on-finish",
        action="store_true",
        help=(
            "automatically stop the worker once its turn finishes with nothing queued, "
            "freeing its slot before firing --arm with DAEMOND_OUTCOME=completed"
        ),
    )
    spawn.add_argument(
        "--wait",
        action="store_true",
        help=(
            "block until the first turn completes and include outcome, final_message, "
            "and usage in the JSON result"
        ),
    )
    spawn.add_argument(
        "--timeout",
        type=_duration,
        help="with --wait, stop the worker and return timed_out after this duration",
    )
    spawn.add_argument(
        "--arm-deadline",
        type=_duration,
        metavar="DEADLINE",
        help=(
            "with --arm, fire the arm if the worker is still running after this duration "
            "(default: 2h)"
        ),
    )
    spawn.add_argument(
        "--arm",
        metavar="<cmd> [args...]",
        help=(
            "arm the spawned worker; consumes all remaining arguments as the command to run "
            "when the worker finishes, stops, or hits --arm-deadline"
        ),
    )
    spawn.add_argument("prompt", nargs="?", help="initial prompt, or - to read stdin")
    spawn.set_defaults(arm_argv=[], arm_requested=False)

    fork = subparsers.add_parser(
        "fork",
        usage=("%(prog)s [-h] source --name NAME [options] [prompt] [--arm <cmd> [args...]]"),
        epilog=(
            "To arm the forked worker in one step, place --arm <cmd> [args...] last:\n"
            '  daemond fork researcher --name branch-1 "Try the alt plan." --arm ./wake-me.sh'
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        help="fork an existing worker into a new worker using ACP session/fork",
    )
    fork.add_argument("source", help="source worker name or id to fork from")
    fork.add_argument("--name", required=True, help="name for the forked worker")
    fork.add_argument("--cwd", help="override workspace directory (defaults to source workspace)")
    fork.add_argument("--model", help="override model for the forked worker")
    fork.add_argument(
        "--reasoning-effort",
        choices=tuple(item.value for item in ReasoningEffort),
        help=(
            "override reasoning effort for the forked worker: codex accepts minimal..xhigh, "
            "claude and agy accept low..max"
        ),
    )
    fork_sp_group = fork.add_mutually_exclusive_group()
    fork_sp_group.add_argument(
        "--system-prompt",
        help=(
            "agy only: append additional text to the forked session's system prompt "
            "(adds after the source prompt), or - to read stdin"
        ),
    )
    fork_sp_group.add_argument(
        "--system-prompt-file",
        metavar="PATH",
        help=(
            "agy only: read additional system prompt text from PATH "
            "(relative to caller CWD), or - to read stdin"
        ),
    )
    fork.add_argument(
        "--tag",
        dest="attribution_tag",
        help="attribution tag for the forked worker (not inherited from source)",
    )
    fork.add_argument(
        "--arm-deadline",
        type=_duration,
        metavar="DEADLINE",
        help=(
            "with --arm, fire the arm if the worker is still running after this duration "
            "(default: 2h)"
        ),
    )
    fork.add_argument(
        "--arm",
        metavar="<cmd> [args...]",
        help=(
            "arm the forked worker; consumes all remaining arguments as the command to run "
            "when the worker finishes, stops, or hits --arm-deadline"
        ),
    )
    fork.add_argument("prompt", nargs="?", help="optional initial prompt, or - to read stdin")
    fork.set_defaults(arm_argv=[], arm_requested=False)

    set_model = subparsers.add_parser(
        "set-model",
        help="change an idle or stopped worker's model (and optional reasoning effort) in place",
    )
    set_model.add_argument("worker", help="worker name or id")
    set_model.add_argument("--model", required=True, help="model identifier for the provider")
    set_model.add_argument(
        "--reasoning-effort",
        choices=tuple(item.value for item in ReasoningEffort),
        help="optional reasoning effort (omitting keeps the worker's stored effort)",
    )

    send = subparsers.add_parser("send")
    send.add_argument("worker")
    send.add_argument("message", help="message, or - to read stdin")
    send.add_argument("--mode", choices=("auto", "steer", "next", "interrupt"), default="auto")

    recv = subparsers.add_parser("recv")
    recv.add_argument("worker")
    recv.add_argument("--after", type=int, default=0)
    recv.add_argument("--follow", action="store_true")
    recv.add_argument("--timeout", type=_duration)
    recv.add_argument("--limit", type=int, default=1000)

    status = subparsers.add_parser("status")
    status.add_argument("worker", nargs="?")
    status.add_argument("--state", choices=tuple(item.value for item in WorkerState))
    status.add_argument("--tag", help="filter listed workers by attribution tag")
    status.add_argument("--prefix", help="filter listed workers by name prefix")
    status.add_argument("--all", action="store_true", help="include terminal workers")
    status.add_argument("--limit", type=int, help="maximum number of workers to return")

    history = subparsers.add_parser("history")
    history.add_argument("worker")
    history.add_argument("--after", type=int, default=0)
    history.add_argument("--limit", type=int, default=200)

    wait = subparsers.add_parser("wait")
    wait.add_argument("workers", nargs="+")
    mode = wait.add_mutually_exclusive_group()
    mode.add_argument("--any", action="store_true", dest="wait_any")
    mode.add_argument("--all", action="store_false", dest="wait_any")
    wait.set_defaults(wait_any=False)
    wait.add_argument("--timeout", type=_duration)
    wait.add_argument("--after", type=int)

    arm = subparsers.add_parser(
        "arm",
        usage=(
            "%(prog)s [-h] [--deadline DEADLINE] worker -- <cmd> [args...]\n"
            "       %(prog)s --list [--all] [--limit LIMIT]\n"
            "       %(prog)s --cancel WORKER"
        ),
        description=(
            "Run a command once when a worker stops making progress on its own "
            "(completes with nothing queued, fails, stops, is interrupted, or hits its deadline)."
        ),
        epilog=(
            "Pass the command to execute after '--', for example:\n"
            "  daemond arm researcher --deadline 2h -- ./wake-me.sh"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        help="run a command when a worker finishes, stops, or hits a deadline",
    )
    arm.add_argument(
        "--list",
        action="store_true",
        dest="list_arms",
        help="list live armed entries (add --all to include settled history)",
    )
    arm.add_argument(
        "--all",
        action="store_true",
        dest="all_arms",
        help="with --list, include settled arms (done, cancelled, failed)",
    )
    arm.add_argument(
        "--limit",
        type=int,
        help="with --list, maximum number of arms to return",
    )
    arm.add_argument("--cancel", metavar="WORKER", help="cancel the active arm for WORKER")
    arm.add_argument(
        "--deadline",
        type=_duration,
        default=DEFAULT_ARM_DEADLINE_SECONDS,
        help="fire the arm if the worker is still running after this duration (default: 2h)",
    )
    arm.add_argument(
        "worker",
        nargs="?",
        help="worker name or id to arm (followed by: -- <cmd> [args...])",
    )
    arm.set_defaults(argv=[], arm_separator=False)

    stop = subparsers.add_parser("stop")
    stop.add_argument("worker")

    budget_cmd = subparsers.add_parser(
        "budget",
        help="manage estimated API-USD spend caps per tag or name prefix",
    )
    budget_actions = budget_cmd.add_subparsers(dest="budget_command", required=True)
    for action_name, action_help, required in (
        ("set", "set or update a spend cap in USD", True),
        ("list", "list configured spend caps", False),
        ("clear", "remove a configured spend cap", True),
    ):
        sub = budget_actions.add_parser(action_name, help=action_help)
        selector = sub.add_mutually_exclusive_group(required=required)
        selector.add_argument("--tag", help="match workers with this attribution tag")
        selector.add_argument("--prefix", help="match workers whose name starts with PREFIX")
        sub.add_argument("--provider", choices=("claude", "codex", "agy"))
        if action_name == "set":
            sub.add_argument(
                "--usd",
                type=float,
                required=True,
                help="maximum estimated API-equivalent USD spend",
            )

    prune = subparsers.add_parser(
        "prune", help="preview or prune old diagnostic payloads and settled arms"
    )
    prune.add_argument("--keep-days", type=int, default=30)
    prune.add_argument("--apply", action="store_true", help="apply pruning (default: preview)")
    prune.add_argument(
        "--vacuum",
        action="store_true",
        help="reclaim disk space; requires --apply and stopped daemon",
    )

    usage_cmd = subparsers.add_parser(
        "usage",
        help="roll up tokens, API-equivalent USD, and Codex weekly quota points across workers",
    )
    usage_cmd.add_argument("workers", nargs="*", help="optional worker names or ids")
    usage_cmd.add_argument(
        "--prefix",
        action="append",
        default=[],
        help="match workers whose name starts with PREFIX (repeatable)",
    )
    usage_cmd.add_argument("--tag", help="filter by attribution tag")
    usage_cmd.add_argument("--provider", choices=("claude", "codex", "agy"))
    usage_cmd.add_argument(
        "--since",
        help="include usage since ISO-8601 timestamp or relative duration (e.g. 2h, 30m, 7d)",
    )
    usage_cmd.add_argument("--until", help="include usage up to ISO-8601 timestamp")
    usage_cmd.add_argument(
        "--no-rollout",
        action="store_true",
        help="skip reading local Codex rollout JSONL files for in-flight tokens and rate limits",
    )
    usage_cmd.add_argument(
        "--codex-usd-per-point",
        type=float,
        default=20.0,
        help="API-equivalent USD per 1.0 Codex weekly percentage point (default: 20.0)",
    )
    usage_cmd.add_argument(
        "--json",
        action="store_true",
        help="emit JSON output (default)",
    )
    usage_cmd.add_argument(
        "--table",
        action="store_true",
        help="emit a compact human-readable table instead of JSON",
    )

    daemon = subparsers.add_parser(
        "daemon", help="inspect or restart the supervisor serving this state directory"
    )
    daemon_actions = daemon.add_subparsers(dest="daemon_command", required=True)
    daemon_actions.add_parser("status", help="report the running daemon's version and pid")
    restart = daemon_actions.add_parser("restart", help="stop the daemon and start a fresh one")
    restart.add_argument(
        "--force",
        action="store_true",
        help="restart even though a running worker would lose its turn",
    )
    daemon_actions.add_parser("stop", help="stop the daemon; the next command starts a new one")

    subparsers.add_parser("serve")
    return parser, {"spawn": spawn, "fork": fork, "arm": arm}


def build_parser() -> argparse.ArgumentParser:
    return _build_parsers()[0]


async def _run(args: argparse.Namespace) -> Any:
    if args.command == "usage":
        from .usage_report import query_usage

        return query_usage(
            args.state_dir / "daemond.sqlite3",
            workers=args.workers,
            prefixes=args.prefix,
            tag=args.tag,
            provider=args.provider,
            since=args.since,
            until=args.until,
            include_rollout=not args.no_rollout,
            codex_usd_per_point=args.codex_usd_per_point,
        )
    if args.command == "prune":
        from .maintenance import prune
        from .store import Store

        database = args.state_dir / "daemond.sqlite3"
        if not database.is_file():
            raise FileNotFoundError(f"Daemond database not found: {database}")
        if args.vacuum:
            if not args.apply:
                raise ValueError("--vacuum requires --apply")
            with (args.state_dir / "daemon.lock").open("a+") as lock:
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError as error:
                    raise ValueError("Stop the daemon before using --vacuum") from error
                store = Store(database)
                result = await prune(store, keep_days=args.keep_days, apply=True)
                await asyncio.to_thread(store.vacuum)
                result["vacuumed"] = True
                return result
        return await prune(Store(database), keep_days=args.keep_days, apply=args.apply)
    if args.command == "serve":
        try:
            await serve(args.state_dir)
        except AlreadyRunning:
            return {"already_running": True}
        return {"stopped": True}

    client = Client(args.state_dir)
    if args.command == "daemon":
        if args.daemon_command == "status":
            return {
                "running": client.daemon_running(),
                "version": client.daemon_version(),
                "client_version": __version__,
                "pid": (client.daemon_info() or {}).get("pid"),
                "busy_workers": client.busy_workers(),
            }
        if args.daemon_command == "restart":
            return await client.restart_daemon(force=args.force)
        return {"stopped": await client.stop_daemon()}
    if args.command == "spawn":
        system_prompt = _resolve_system_prompt(
            args.system_prompt,
            args.system_prompt_file,
            prompt_uses_stdin=args.prompt == "-",
        )
        prompt = _stdin_text(args.prompt)
        arm_requested = bool(args.arm_requested or args.arm is not None)
        arm_argv = list(args.arm_argv) if args.arm_requested else ([args.arm] if args.arm else [])
        if args.arm_deadline is not None and not arm_requested:
            raise ValueError("--arm-deadline requires --arm")
        arm_payload: JsonObject | None = None
        if arm_requested:
            if not arm_argv:
                raise ValueError(
                    "usage: daemond spawn ... [--arm-deadline 2h] [prompt] --arm <cmd> [args...]"
                )
            arm_deadline = (
                DEFAULT_ARM_DEADLINE_SECONDS if args.arm_deadline is None else args.arm_deadline
            )
            arm_payload = _resolve_arm_payload(arm_argv, deadline=arm_deadline)
        config = {
            key: value
            for key, value in {
                "model": args.model,
                "system_prompt": system_prompt,
                "permission_mode": args.permission_mode,
                "sandbox": args.sandbox,
                "approval_policy": args.approval_policy,
                "reasoning_effort": args.reasoning_effort,
                "compact_tokens": args.compact_tokens,
            }.items()
            if value is not None
        }
        if args.bare:
            config["bare"] = True
        if args.trust_workspace:
            config["trust_workspace"] = True
        if args.stop_on_finish:
            config["stop_on_finish"] = True
        if args.timeout is not None and not args.wait:
            raise ValueError("--timeout requires --wait")
        if args.wait and prompt is None:
            raise ValueError("--wait requires a prompt")
        if args.max_active is not None:
            if args.max_active < 1:
                raise ValueError("--max-active must be a positive integer")
            if not args.attribution_tag or not args.attribution_tag.strip():
                raise ValueError("--max-active requires --tag")
        provider_kind = Provider(args.provider)
        config = validated_config(provider_kind, config)
        # Resolve host binaries on the caller's PATH: the shared daemon may
        # have been started from a shell without ~/.local/bin or fnm on it.
        if caller_path := capture_caller_path():
            config["path"] = caller_path
        if provider_kind is Provider.AGY:
            agy_bin = shutil.which("agy")
            config["agy_path"] = resolve_executable_path(agy_bin) if agy_bin else "agy"
        elif provider_kind is Provider.CLAUDE and (claude_bin := shutil.which("claude")):
            config["claude_path"] = resolve_executable_path(claude_bin)
        elif provider_kind is Provider.CODEX and (codex_bin := shutil.which("codex")):
            config["codex_path"] = resolve_executable_path(codex_bin)
        if acp_command := find_acp_command(provider_kind, config):
            head = acp_command[0]
            if target := (head if os.path.dirname(head) else shutil.which(head)):
                acp_command = [resolve_executable_path(target), *acp_command[1:]]
            config["acp_command"] = acp_command
        # Read here, not in the daemon: the daemon is long-lived and shared,
        # while this process is the one the dispatching session started.
        dispatcher_session_id, dispatcher_session_kind = dispatcher_from_environment()
        params: JsonObject = {
            "name": args.name,
            "provider": args.provider,
            "workspace": args.cwd,
            "config": config,
            "prompt": prompt,
            "attribution_tag": args.attribution_tag,
            "dispatcher_session_id": dispatcher_session_id,
            "dispatcher_session_kind": dispatcher_session_kind,
        }
        if arm_payload is not None:
            params["arm"] = arm_payload
        if args.max_active is not None:
            params["max_active"] = args.max_active
        if args.wait:
            params["wait"] = True
            if args.timeout is not None:
                params["timeout"] = args.timeout
        return await client.request("spawn", params)
    if args.command == "fork":
        system_prompt = _resolve_system_prompt(
            args.system_prompt,
            args.system_prompt_file,
            prompt_uses_stdin=args.prompt == "-",
        )
        if system_prompt is not None and "\0" in system_prompt:
            raise ValueError("system_prompt must be a non-empty string without NUL bytes")
        if args.model is not None and (not args.model.strip() or "\0" in args.model):
            raise ValueError("model must be a non-empty string without NUL bytes")
        prompt = _stdin_text(args.prompt)
        arm_requested = bool(args.arm_requested or args.arm is not None)
        arm_argv = list(args.arm_argv) if args.arm_requested else ([args.arm] if args.arm else [])
        if args.arm_deadline is not None and not arm_requested:
            raise ValueError("--arm-deadline requires --arm")
        arm_payload = None
        if arm_requested:
            if not arm_argv:
                raise ValueError(
                    "usage: daemond fork <source> --name NAME ... "
                    "[--arm-deadline 2h] [prompt] --arm <cmd> [args...]"
                )
            arm_deadline = (
                DEFAULT_ARM_DEADLINE_SECONDS if args.arm_deadline is None else args.arm_deadline
            )
            arm_payload = _resolve_arm_payload(arm_argv, deadline=arm_deadline)
        config_overrides: JsonObject = {
            key: value
            for key, value in {
                "model": args.model,
                "reasoning_effort": args.reasoning_effort,
                "system_prompt": system_prompt,
            }.items()
            if value is not None
        }
        dispatcher_session_id, dispatcher_session_kind = dispatcher_from_environment()
        fork_params: JsonObject = {
            "source": args.source,
            "name": args.name,
            "workspace": (
                str(Path(args.cwd).expanduser().resolve()) if args.cwd is not None else None
            ),
            "config_overrides": config_overrides,
            "prompt": prompt,
            "attribution_tag": args.attribution_tag,
            "dispatcher_session_id": dispatcher_session_id,
            "dispatcher_session_kind": dispatcher_session_kind,
        }
        if arm_payload is not None:
            fork_params["arm"] = arm_payload
        return await client.request("fork", fork_params)
    if args.command == "set-model":
        if not args.model.strip() or "\0" in args.model:
            raise ValueError("model must be a non-empty string without NUL bytes")
        set_model_params: JsonObject = {"reference": args.worker, "model": args.model}
        if args.reasoning_effort is not None:
            set_model_params["reasoning_effort"] = args.reasoning_effort
        return await client.request("set_model", set_model_params)
    if args.command == "send":
        return await client.request(
            "send", {"reference": args.worker, "body": _stdin_text(args.message), "mode": args.mode}
        )
    if args.command == "recv":
        return await client.request(
            "recv",
            {
                "reference": args.worker,
                "after": args.after,
                "follow": args.follow,
                "timeout": args.timeout,
                "limit": args.limit,
            },
        )
    if args.command == "status":
        params = {"reference": args.worker, "state": args.state}
        if args.all:
            params["include_all"] = True
        if args.limit is not None:
            params["limit"] = args.limit
        if args.tag is not None:
            params["tag"] = args.tag
        if args.prefix is not None:
            params["prefix"] = args.prefix
        return await client.request("status", params)
    if args.command == "history":
        return await client.request(
            "history",
            {"reference": args.worker, "after": args.after, "limit": args.limit},
        )
    if args.command == "wait":
        return await client.request(
            "wait",
            {
                "references": args.workers,
                "wait_any": args.wait_any,
                "timeout": args.timeout,
                "after": args.after,
            },
        )
    if args.command == "arm":
        arm_argv = args.argv
        has_separator = bool(args.arm_separator)
        if args.list_arms:
            if args.worker or args.cancel or arm_argv or has_separator:
                raise ValueError("arm --list does not take a worker or command")
            if args.limit is not None and args.limit < 1:
                raise ValueError("--limit must be positive")
            arm_list_params: JsonObject = {}
            if args.all_arms:
                arm_list_params["include_all"] = True
            if args.limit is not None:
                arm_list_params["limit"] = args.limit
            if arm_list_params:
                return await client.request("arms", arm_list_params)
            return await client.request("arms")
        if args.all_arms or args.limit is not None:
            raise ValueError("--all and --limit require --list")
        if args.cancel:
            if args.worker or arm_argv or has_separator:
                raise ValueError("arm --cancel takes only a worker name")
            return await client.request("disarm", {"reference": args.cancel})
        if not args.worker or not arm_argv:
            raise ValueError("usage: daemond arm <worker> [--deadline 2h] -- <cmd> [args...]")
        return await client.request(
            "arm",
            {"reference": args.worker, **_resolve_arm_payload(arm_argv, deadline=args.deadline)},
        )
    if args.command == "stop":
        return await client.request("stop", {"reference": args.worker})
    if args.command == "budget":
        budget_params: JsonObject = {}
        if args.tag is not None:
            budget_params["selector_kind"] = "tag"
            budget_params["selector_value"] = args.tag
        elif args.prefix is not None:
            budget_params["selector_kind"] = "prefix"
            budget_params["selector_value"] = args.prefix
        if args.provider is not None:
            budget_params["provider"] = args.provider
        if args.budget_command == "set":
            budget_params["max_usd"] = args.usd
        return await client.request(f"budget_{args.budget_command}", budget_params)
    raise AssertionError(args.command)


def _emit(value: Any) -> None:
    print(json.dumps({"ok": True, "result": value}, separators=(",", ":"), sort_keys=True))


def _delivery_error(result: Any) -> JsonObject | None:
    """Return the error of a delivery that definitely failed.

    Only ``failed`` counts. An ``ambiguous`` delivery started pasting and cannot be
    proven either way, so retrying it on the caller's behalf would duplicate input.
    """

    message = result.get("message", result) if isinstance(result, dict) else None
    if not isinstance(message, dict) or message.get("result") != "failed":
        return None
    error = message.get("error")
    return error if isinstance(error, dict) else {}


_ERROR_EXIT_CODES: dict[str, int] = {"budget_exceeded": 3, "limit_exceeded": 4}


def _fail(code: str, message: str) -> NoReturn:
    print(
        json.dumps(
            {"ok": False, "error": {"code": code, "message": message}},
            separators=(",", ":"),
            sort_keys=True,
        ),
        file=sys.stderr,
    )
    raise SystemExit(_ERROR_EXIT_CODES.get(code, 1))


def _option_arity(parser: argparse.ArgumentParser) -> dict[str, int]:
    arity: dict[str, int] = {}
    for action in parser._actions:
        if not action.option_strings:
            continue
        takes = 0 if action.nargs == 0 else 1
        for option in action.option_strings:
            arity[option] = takes
    return arity


def _extract_arm_tail(token: str, remainder: list[str]) -> list[str]:
    if token.startswith("--arm="):
        first = token.split("=", 1)[1]
        if not first:
            return []
        return [first, *remainder]
    tail = list(remainder)
    if tail and tail[0] == "--":
        tail = tail[1:]
    return tail


def _split_arm(
    raw: list[str],
    start: int,
    subparser: argparse.ArgumentParser,
    *,
    max_positionals: int = 1,
) -> tuple[list[str], bool, list[str]]:
    arity = _option_arity(subparser)
    index = start
    positionals_seen = 0
    while index < len(raw):
        arg = raw[index]
        if arg == "--":
            # '--' starts positional arguments; only a '--arm' token immediately
            # following the final positional starts the arm command tail.
            remaining = max(1, max_positionals - positionals_seen)
            arm_pos = index + 1 + remaining
            if arm_pos < len(raw) and (
                raw[arm_pos] == "--arm" or raw[arm_pos].startswith("--arm=")
            ):
                return (
                    raw[:arm_pos],
                    True,
                    _extract_arm_tail(raw[arm_pos], raw[arm_pos + 1 :]),
                )
            return raw, False, []
        if arg == "--arm" or arg.startswith("--arm="):
            return raw[:index], True, _extract_arm_tail(arg, raw[index + 1 :])
        if arg in arity:
            index += 1 + arity[arg]
            continue
        if arg == "-" or not arg.startswith("-"):
            positionals_seen += 1
        index += 1
    return raw, False, []


def _normalize_fork_args(tokens: list[str], fork_parser: argparse.ArgumentParser) -> list[str]:
    """Place options before positionals so ``fork src --name dst prompt`` works on Python <3.13."""
    arity = _option_arity(fork_parser)
    options: list[str] = []
    positionals: list[str] = []
    saw_separator = False
    index = 0
    while index < len(tokens):
        arg = tokens[index]
        if arg == "--":
            saw_separator = True
            positionals.extend(tokens[index + 1 :])
            break
        if arg in arity:
            takes = arity[arg]
            if takes and index + takes >= len(tokens):
                return tokens
            options.extend(tokens[index : index + 1 + takes])
            index += 1 + takes
            continue
        if arg != "-" and arg.startswith("-"):
            options.append(arg)
            index += 1
            continue
        positionals.append(arg)
        index += 1
    if not positionals:
        return tokens
    if saw_separator or any(p != "-" and p.startswith("-") for p in positionals):
        return [*options, "--", *positionals]
    return [*options, *positionals]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    raw = list(sys.argv[1:] if argv is None else argv)
    command_index: int | None = None
    index = 0
    while index < len(raw):
        arg = raw[index]
        if arg == "--state-dir":
            index += 2
        elif arg.startswith("--state-dir=") or arg == "--version":
            index += 1
        else:
            command_index = index
            break
    parser, subparsers = _build_parsers()
    if command_index is not None and raw[command_index] == "arm":
        try:
            separator = raw.index("--", command_index + 1)
        except ValueError:
            separator = len(raw)
        args = parser.parse_args(raw[:separator])
        args.arm_separator = separator < len(raw)
        args.argv = raw[separator + 1 :] if separator < len(raw) else []
        return args
    if command_index is not None and raw[command_index] in ("spawn", "fork"):
        cmd = raw[command_index]
        before, arm_requested, arm_argv = _split_arm(
            raw,
            command_index + 1,
            subparsers[cmd],
            max_positionals=1 if cmd == "spawn" else 2,
        )
        if cmd == "fork":
            before = [
                *before[: command_index + 1],
                *_normalize_fork_args(before[command_index + 1 :], subparsers["fork"]),
            ]
        args = parser.parse_args(before)
        args.arm_requested = arm_requested
        args.arm_argv = arm_argv
        return args
    return parser.parse_args(raw)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        result = asyncio.run(_run(args))
    except ClientError as error:
        _fail(error.code, str(error))
    except (KeyError, ValueError, OSError) as error:
        _fail(type(error).__name__, str(error))
    if (failure := _delivery_error(result)) is not None:
        _fail(str(failure.get("code") or "delivery_failed"), str(failure.get("message") or result))
    if args.command == "usage" and getattr(args, "table", False):
        from .usage_report import format_usage_table

        print(format_usage_table(result))
        return 0
    _emit(result)
    return 0
