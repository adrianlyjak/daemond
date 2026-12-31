from __future__ import annotations

import asyncio
import contextlib
import fcntl
import inspect
import json
import math
import os
import signal
import sys
from pathlib import Path
from typing import Any

from . import __version__
from .maintenance import maintain, retention_days_from_env
from .models import DaemondError, JsonObject
from .protocol import MAX_FRAME_BYTES, decode_frame, encode_frame
from .store import Store
from .supervisor import DEFAULT_IDLE_TIMEOUT_SECONDS, Supervisor


class AlreadyRunning(RuntimeError):
    pass


DAEMON_INFO_NAME = "daemon.json"


def daemon_info_path(state_dir: Path) -> Path:
    """Where a running daemon records the version it serves.

    A client reads this before it connects, so it can tell a stale daemon from
    a current one without a round trip. A daemon older than this file wrote
    nothing, and that absence is itself the answer.
    """

    return state_dir / DAEMON_INFO_NAME


def idle_timeout_from_env() -> float:
    """DAEMOND_IDLE_TIMEOUT_SECONDS: seconds of inactivity before a worker's
    provider process is stopped. Default 300 (5 minutes); 0 disables it."""
    raw = os.environ.get("DAEMOND_IDLE_TIMEOUT_SECONDS")
    if raw is None:
        return DEFAULT_IDLE_TIMEOUT_SECONDS
    try:
        value = float(raw)
    except ValueError:
        value = float("nan")
    if not math.isfinite(value) or value < 0:
        print(
            f"daemond: ignoring invalid DAEMOND_IDLE_TIMEOUT_SECONDS={raw!r}, "
            f"using default {DEFAULT_IDLE_TIMEOUT_SECONDS:g}",
            file=sys.stderr,
        )
        return DEFAULT_IDLE_TIMEOUT_SECONDS
    return value


class Daemon:
    def __init__(self, state_dir: Path, supervisor: Supervisor | None = None):
        self.state_dir = state_dir
        self.socket_path = state_dir / "daemond.sock"
        self.lock_path = state_dir / "daemon.lock"
        self.info_path = daemon_info_path(state_dir)
        self.supervisor = supervisor or Supervisor(
            Store(state_dir / "daemond.sqlite3"),
            idle_timeout=idle_timeout_from_env(),
            state_dir=state_dir,
        )
        self._server: asyncio.AbstractServer | None = None
        self._lock_file: Any = None
        self._stopping = asyncio.Event()

    async def serve(self) -> None:
        self.state_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
        os.chmod(self.state_dir, 0o700)
        self._lock_file = self.lock_path.open("a+")
        try:
            fcntl.flock(self._lock_file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            self._lock_file.close()
            raise AlreadyRunning("an daemond daemon already owns this state directory") from error
        self._lock_file.seek(0)
        self._lock_file.truncate()
        self._lock_file.write(str(os.getpid()))
        self._lock_file.flush()
        if self.socket_path.exists() or self.socket_path.is_symlink():
            self.socket_path.unlink()
        await self.supervisor.initialize()
        self._server = await asyncio.start_unix_server(
            self._handle, path=self.socket_path, limit=MAX_FRAME_BYTES
        )
        os.chmod(self.socket_path, 0o600)
        self._write_info()
        retention_days = retention_days_from_env()
        maintenance = (
            asyncio.create_task(maintain(self.supervisor.store, retention_days))
            if retention_days
            else None
        )
        loop = asyncio.get_running_loop()
        for sig in (signal.SIGINT, signal.SIGTERM):
            with contextlib.suppress(NotImplementedError):
                loop.add_signal_handler(sig, self._stopping.set)
        try:
            async with self._server:
                await self._stopping.wait()
        finally:
            if maintenance is not None:
                maintenance.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await maintenance
            self._server.close()
            await self._server.wait_closed()
            await self.supervisor.close()
            with contextlib.suppress(FileNotFoundError):
                self.socket_path.unlink()
            with contextlib.suppress(FileNotFoundError):
                self.info_path.unlink()
            fcntl.flock(self._lock_file, fcntl.LOCK_UN)
            self._lock_file.close()

    def _write_info(self) -> None:
        payload = {"version": __version__, "pid": os.getpid()}
        temporary = self.info_path.with_suffix(".tmp")
        temporary.write_text(json.dumps(payload, sort_keys=True), encoding="utf-8")
        temporary.chmod(0o600)
        temporary.replace(self.info_path)

    async def _handle(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        request_id: Any = None
        try:
            raw = await reader.readline()
            if not raw:
                return
            if len(raw) > MAX_FRAME_BYTES:
                raise ValueError("request exceeds maximum frame size")
            request = decode_frame(raw)
            request_id = request.get("id")
            operation = request.get("operation")
            params = request.get("params", {})
            if not isinstance(operation, str) or not isinstance(params, dict):
                raise ValueError("request requires string operation and object params")
            result = await self.dispatch(operation, params)
            response = {"id": request_id, "ok": True, "result": result}
        except BaseException as error:
            if isinstance(error, (asyncio.CancelledError, KeyboardInterrupt, SystemExit)):
                raise
            response = {
                "id": request_id,
                "ok": False,
                "error": {
                    "code": error.code if isinstance(error, DaemondError) else type(error).__name__,
                    "message": str(error),
                },
            }
        frame = encode_frame(response)
        if len(frame) > MAX_FRAME_BYTES:
            frame = encode_frame(
                {
                    "id": request_id,
                    "ok": False,
                    "error": {
                        "code": "response_too_large",
                        "message": f"response exceeds the {MAX_FRAME_BYTES}-byte frame limit",
                    },
                }
            )
        writer.write(frame)
        with contextlib.suppress(ConnectionError):
            await writer.drain()
        writer.close()
        await writer.wait_closed()

    async def dispatch(self, operation: str, params: JsonObject) -> Any:
        if operation == "ping":
            return {"pid": os.getpid(), "version": __version__}
        if operation == "shutdown":
            self._stopping.set()
            return {"stopping": True}
        method: Any = {
            "spawn": self.supervisor.spawn,
            "fork": self.supervisor.fork,
            "set_model": self.supervisor.set_model,
            "send": self.supervisor.send,
            "recv": self.supervisor.recv,
            "status": self.supervisor.status,
            "history": self.supervisor.history,
            "wait": self.supervisor.wait,
            "arm": self.supervisor.arm,
            "arms": self.supervisor.arms,
            "disarm": self.supervisor.disarm,
            "stop": self.supervisor.stop,
            "budget_set": self.supervisor.budget_set,
            "budget_list": self.supervisor.budget_list,
            "budget_clear": self.supervisor.budget_clear,
        }.get(operation)
        if method is None:
            raise ValueError(f"unknown operation: {operation}")
        result = await method(**self._checked(method, operation, params))
        if operation in ("send", "stop"):
            return result.to_dict()
        return result

    @staticmethod
    def _checked(method: Any, operation: str, params: JsonObject) -> JsonObject:
        """Name a parameter this daemon is too old to understand.

        Every operation splats its params into a supervisor method, so a client
        newer than the daemon otherwise gets a bare TypeError naming a keyword
        and nothing about why. Checking the signature first says which side is
        behind, without swallowing a TypeError raised by the call itself.
        """

        accepted = inspect.signature(method).parameters
        if any(parameter.kind is inspect.Parameter.VAR_KEYWORD for parameter in accepted.values()):
            return params
        unknown = sorted(set(params) - set(accepted))
        if unknown:
            raise ValueError(
                f"daemon {__version__} does not accept {', '.join(unknown)} for {operation}; "
                f"it is older than the client that sent it. Run 'daemond daemon restart'."
            )
        return params


async def serve(state_dir: Path) -> None:
    await Daemon(state_dir).serve()
