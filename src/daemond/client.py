from __future__ import annotations

import asyncio
import contextlib
import fcntl
import json
import os
import re
import signal
import subprocess
import sys
import uuid
from pathlib import Path
from typing import Any

from . import __version__
from .daemon import daemon_info_path
from .models import WorkerState
from .protocol import MAX_FRAME_BYTES, decode_frame, encode_frame
from .store import Store

_VERSION_RE = re.compile(r"^(\d+)\.(\d+)\.(\d+)")
# Minimum daemon release that implements each backwards-incompatible operation/config key.
_MIN_VERSION_SYSTEM_PROMPT = (0, 8, 0)
_MIN_VERSION_FORK_SET_MODEL = (0, 9, 0)
_MIN_VERSION_BARE = (0, 10, 0)
_MIN_VERSION_BUDGET = (0, 13, 0)


def _parse_release_tuple(version: str | None) -> tuple[int, int, int] | None:
    if not isinstance(version, str):
        return None
    match = _VERSION_RE.match(version.strip())
    if not match:
        return None
    return int(match.group(1)), int(match.group(2)), int(match.group(3))


def _daemon_supports(running_version: str | None, minimum: tuple[int, int, int]) -> bool:
    parsed = _parse_release_tuple(running_version)
    return parsed is not None and parsed >= minimum


def default_state_dir() -> Path:
    xdg_state = os.environ.get("XDG_STATE_HOME")
    base = Path(xdg_state) if xdg_state else Path.home() / ".local" / "state"
    return base / "daemond"


class ClientError(RuntimeError):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


class DaemonBusy(ClientError):
    """A restart would have killed a turn nobody asked to interrupt."""

    def __init__(self, message: str, workers: list[str]):
        super().__init__("daemon_busy", message)
        self.workers = workers


class Client:
    def __init__(self, state_dir: Path | str | None = None, *, start_timeout: float = 10.0):
        self.state_dir = Path(state_dir) if state_dir is not None else default_state_dir()
        self.socket_path = self.state_dir / "daemond.sock"
        self.info_path = daemon_info_path(self.state_dir)
        self.start_timeout = start_timeout
        self._version_resolved = False

    async def request(
        self, operation: str, params: dict[str, Any] | None = None, *, start: bool = True
    ) -> Any:
        if start and not self._version_resolved:
            self._version_resolved = True
            await self.resolve_version_skew()
        if self.socket_path.exists() and self.daemon_version() != __version__:
            running_version = self.daemon_version()
            skew_reason: str | None = None
            if operation == "spawn" and isinstance(params, dict):
                config = params.get("config")
                if isinstance(config, dict):
                    if "system_prompt" in config and not _daemon_supports(
                        running_version, _MIN_VERSION_SYSTEM_PROMPT
                    ):
                        skew_reason = "apply system_prompt"
                    elif config.get("bare") and not _daemon_supports(
                        running_version, _MIN_VERSION_BARE
                    ):
                        skew_reason = "apply bare"
                    elif config.get("stop_on_finish") and not _daemon_supports(
                        running_version, _MIN_VERSION_BUDGET
                    ):
                        skew_reason = "apply stop_on_finish"
                if (
                    skew_reason is None
                    and (params.get("max_active") is not None or params.get("wait"))
                    and not _daemon_supports(running_version, _MIN_VERSION_BUDGET)
                ):
                    skew_reason = "handle spawn options"
            elif (
                operation == "status"
                and isinstance(params, dict)
                and (params.get("tag") is not None or params.get("prefix") is not None)
                and not _daemon_supports(running_version, _MIN_VERSION_BUDGET)
            ):
                skew_reason = "filter status by tag or prefix"
            elif (
                operation in ("fork", "set_model")
                and not _daemon_supports(running_version, _MIN_VERSION_FORK_SET_MODEL)
            ) or (
                operation in ("budget_set", "budget_list", "budget_clear")
                and not _daemon_supports(running_version, _MIN_VERSION_BUDGET)
            ):
                skew_reason = f"handle {operation}"
            if skew_reason is not None:
                running = running_version or "an older version"
                raise ClientError(
                    "daemon_version_skew",
                    f"the running daemon is {running}, this CLI is {__version__}, and cannot "
                    f"{skew_reason}; run 'daemond daemon restart' (or --force) first",
                )
        try:
            return await self._request(operation, params or {})
        except (FileNotFoundError, ConnectionRefusedError, ConnectionResetError):
            if not start:
                raise
        await self._start_daemon()
        return await self._request(operation, params or {})

    def daemon_info(self) -> dict[str, Any] | None:
        """What the running daemon recorded about itself, if anything."""

        try:
            value = json.loads(self.info_path.read_text(encoding="utf-8"))
        except (FileNotFoundError, OSError, json.JSONDecodeError):
            return None
        return value if isinstance(value, dict) else None

    def daemon_running(self) -> bool:
        """Whether a daemon holds the state directory's exclusive lock."""

        try:
            lock_file = (self.state_dir / "daemon.lock").open("r")
        except FileNotFoundError:
            return False
        with lock_file:
            try:
                fcntl.flock(lock_file, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                return True
            fcntl.flock(lock_file, fcntl.LOCK_UN)
        return False

    def daemon_version(self) -> str | None:
        """The version the running daemon serves, or None if it is too old to say."""

        if not self.socket_path.exists():
            return None
        info = self.daemon_info()
        version = info.get("version") if info else None
        return str(version) if isinstance(version, str) else None

    def busy_workers(self) -> list[str]:
        """Workers a daemon restart would interrupt.

        Every provider runs as a stdio ACP subprocess owned by the daemon, so
        closing the supervisor ends any in-flight turn.

        The store is read directly rather than asked over the socket: the
        daemon this is deciding about is by definition the one whose protocol
        cannot be relied on.
        """

        database = self.state_dir / "daemond.sqlite3"
        if not database.exists():
            return []
        rows = Store(database).worker_status_rows(state=WorkerState.RUNNING)
        return [str(row["name"]) for row in rows]

    async def resolve_version_skew(self) -> bool:
        """Restart a daemon left over from an older install, when that is safe.

        An upgrade replaces the CLI but not the daemon already serving the
        state directory, and the daemon is where every operation actually
        runs, so the new CLI otherwise talks to old code until someone
        notices. Returns True if a restart happened.

        A restart that cannot be done safely is reported and skipped rather
        than forced: the stale daemon still answers everything whose
        parameters did not change, which is most of them, and losing a running
        turn to a background upgrade would be a worse trade than staying old
        for a while longer.
        """

        if not self.socket_path.exists() or self.daemon_version() == __version__:
            return False
        running = self.daemon_version() or "an older version"
        try:
            await self.restart_daemon()
        except DaemonBusy as busy:
            print(
                f"daemond: the running daemon is {running}, this CLI is {__version__}. "
                f"Not restarting it while {', '.join(busy.workers)} "
                f"{'is' if len(busy.workers) == 1 else 'are'} mid-turn. "
                f"Run 'daemond daemon restart --force' to restart anyway.",
                file=sys.stderr,
            )
            return False
        print(
            f"daemond: restarted the daemon, {running} to {__version__}.",
            file=sys.stderr,
        )
        return True

    async def restart_daemon(self, *, force: bool = False) -> dict[str, Any]:
        """Stop the daemon serving this state directory and start a fresh one."""

        previous = self.daemon_info() or {}
        if self.socket_path.exists() and not force and (busy := self.busy_workers()):
            raise DaemonBusy(
                "restarting would end the active turn of "
                f"{', '.join(busy)}; retry when idle or pass force",
                busy,
            )
        await self.stop_daemon()
        await self._start_daemon()
        return {
            "restarted": True,
            "previous_version": previous.get("version"),
            "version": __version__,
        }

    async def stop_daemon(self, *, timeout: float = 10.0) -> bool:
        """Ask the running daemon to exit, then make sure it did."""

        running = self.daemon_running()
        if running:
            loop = asyncio.get_running_loop()
            started = loop.time()
            raw_pid = (self.daemon_info() or {}).get("pid")
            pid = raw_pid if isinstance(raw_pid, int) and raw_pid > 1 else None

            async def wait_for_exit() -> bool:
                deadline = loop.time() + timeout
                while self.daemon_running():
                    remaining = deadline - loop.time()
                    if remaining <= 0:
                        return False
                    await asyncio.sleep(min(0.05, remaining))
                return True

            with contextlib.suppress(ClientError, OSError, ConnectionError):
                await self.request("shutdown", {}, start=False)
            if not await wait_for_exit():
                # A daemon too old for shutdown, or wedged before handling it,
                # can still answer a signal.
                if pid is not None:
                    with contextlib.suppress(OSError):
                        os.kill(pid, signal.SIGTERM)
                if not await wait_for_exit():
                    raise ClientError(
                        "daemon_stop_timeout",
                        f"daemond daemon (pid {pid}) still holds daemon.lock "
                        f"after {loop.time() - started:.2f}s",
                    )
        with contextlib.suppress(FileNotFoundError):
            self.socket_path.unlink()
        with contextlib.suppress(FileNotFoundError):
            self.info_path.unlink()
        return running

    async def _request(self, operation: str, params: dict[str, Any]) -> Any:
        reader, writer = await asyncio.open_unix_connection(self.socket_path, limit=MAX_FRAME_BYTES)
        request_id = str(uuid.uuid4())
        writer.write(encode_frame({"id": request_id, "operation": operation, "params": params}))
        await writer.drain()
        try:
            raw = await reader.readline()
        except ValueError as read_error:
            raise ClientError(
                "response_too_large",
                f"daemon response exceeds the {MAX_FRAME_BYTES}-byte frame limit",
            ) from read_error
        finally:
            writer.close()
            await writer.wait_closed()
        if not raw:
            raise ConnectionResetError("daemond daemon closed the connection")
        response = decode_frame(raw)
        if response.get("id") != request_id:
            raise ClientError("protocol_error", "daemon returned a mismatched request id")
        if not response.get("ok"):
            error = response.get("error", {})
            raise ClientError(
                str(error.get("code", "error")), str(error.get("message", "request failed"))
            )
        return response.get("result")

    async def _start_daemon(self) -> None:
        self.state_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
        log_path = self.state_dir / "daemon.log"
        with log_path.open("ab") as log_file:
            log_start = log_file.tell()
            child = subprocess.Popen(  # noqa: ASYNC220, S603
                [sys.executable, "-m", "daemond", "--state-dir", str(self.state_dir), "serve"],
                stdin=subprocess.DEVNULL,
                stdout=log_file,
                stderr=log_file,
                start_new_session=True,
                close_fds=True,
            )

        def log_tail() -> str:
            with log_path.open("rb") as log_file:
                log_file.seek(0, os.SEEK_END)
                log_file.seek(max(log_start, log_file.tell() - 2048))
                output = log_file.read().decode("utf-8", errors="replace")
            return "\n".join(output.splitlines()[-20:])

        deadline = asyncio.get_running_loop().time() + self.start_timeout
        last_error: BaseException | None = None
        while asyncio.get_running_loop().time() < deadline:
            try:
                await self._request("ping", {})
                return
            except (
                FileNotFoundError,
                ConnectionRefusedError,
                ConnectionResetError,
                ClientError,
            ) as error:
                last_error = error
            exit_code = child.poll()
            if exit_code is not None and exit_code != 0:
                raise ClientError(
                    "daemon_start_failed",
                    f"daemond daemon (pid {child.pid}) exited with status {exit_code}; "
                    f"see {log_path}\n{log_tail()}",
                )
            await asyncio.sleep(0.05)
        if child.poll() is None:
            status = f"child pid {child.pid} is still running"
        elif self.daemon_running():
            status = f"child pid {child.pid} exited; another daemon holds daemon.lock"
        else:
            status = f"child pid {child.pid} exited; no daemon holds daemon.lock"
        raise ClientError(
            "daemon_start_timeout",
            f"daemond daemon did not start: {status}; {last_error}; see {log_path}\n{log_tail()}",
        )
