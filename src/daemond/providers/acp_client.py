"""Bidirectional ACP (Agent Client Protocol) JSON-RPC 2.0 client over stdio."""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import signal
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

JsonObject = dict[str, Any]
ServerRequestHandler = Callable[[str, JsonObject], Awaitable[JsonObject]]

_READ_CHUNK_BYTES = 64 * 1024
_MAX_STDOUT_FRAME_BYTES = 32 * 1024 * 1024
_STDERR_LINE_LIMIT = 16 * 1024


class AcpProtocolError(RuntimeError):
    """Transport or framing error on an ACP stdio connection."""


class AcpResponseError(AcpProtocolError):
    """JSON-RPC error envelope returned by the ACP server."""

    def __init__(self, method: str, error: object) -> None:
        super().__init__(f"{method}: {error}")
        self.method = method
        self.error = error
        self.code: int | None = None
        self.message: str | None = None
        self.data: Any = None
        if isinstance(error, dict):
            code = error.get("code")
            message = error.get("message")
            self.code = code if isinstance(code, int) else None
            self.message = message if isinstance(message, str) else None
            self.data = error.get("data")


def _pgid_alive(pgid: int) -> bool:
    """O(1) check whether any owned process remains in process group ``pgid``."""

    try:
        os.killpg(pgid, 0)
        return True
    except (ProcessLookupError, PermissionError):
        return False


async def drain_process_group(pgid: int, *, timeout: float = 5.0) -> None:
    """Terminate and wait until every process in ``pgid`` has exited."""

    if pgid <= 1 or pgid == os.getpgrp():
        return
    with contextlib.suppress(ProcessLookupError, PermissionError):
        os.killpg(pgid, signal.SIGTERM)
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    while _pgid_alive(pgid):
        if loop.time() >= deadline:
            with contextlib.suppress(ProcessLookupError, PermissionError):
                os.killpg(pgid, signal.SIGKILL)
            kill_deadline = loop.time() + 1.0
            while _pgid_alive(pgid) and loop.time() < kill_deadline:  # noqa: ASYNC110
                await asyncio.sleep(0.05)
            return
        await asyncio.sleep(0.05)


class AcpClient:
    """Asyncio JSON-RPC 2.0 client for one stdio ACP subprocess."""

    def __init__(
        self,
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
        *,
        process: asyncio.subprocess.Process | None = None,
        stderr: asyncio.StreamReader | None = None,
        request_handler: ServerRequestHandler | None = None,
    ) -> None:
        self._reader = reader
        self._writer = writer
        self._process = process
        self._stderr = stderr
        self._request_handler = request_handler
        self._pending: dict[int, asyncio.Future[JsonObject]] = {}
        self._events: asyncio.Queue[JsonObject | BaseException | asyncio.Future[None]] = (
            asyncio.Queue()
        )
        self._pending_barriers: set[asyncio.Future[None]] = set()
        self._consumer_done = asyncio.Event()
        self._terminal_error: BaseException | None = None
        self._next_id = 1
        self._write_lock = asyncio.Lock()
        self._reader_task = asyncio.create_task(self._reader_loop(), name="acp-stdio-reader")
        self._stderr_task = (
            asyncio.create_task(self._stderr_loop(), name="acp-stderr-reader")
            if stderr is not None
            else None
        )

    @classmethod
    async def launch(
        cls,
        command: Sequence[str],
        *,
        cwd: Path,
        env: Mapping[str, str],
        request_handler: ServerRequestHandler | None = None,
    ) -> AcpClient:
        process = await asyncio.create_subprocess_exec(
            *command,
            cwd=cwd,
            env=dict(env),
            start_new_session=True,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        if process.stdin is None or process.stdout is None:
            raise RuntimeError("ACP subprocess did not attach stdio pipes")
        return cls(
            process.stdout,
            process.stdin,
            process=process,
            stderr=process.stderr,
            request_handler=request_handler,
        )

    @property
    def pid(self) -> int | None:
        return self._process.pid if self._process is not None else None

    @property
    def running(self) -> bool:
        return self._reader_task is not None and not self._reader_task.done()

    async def send_request(
        self, method: str, params: JsonObject
    ) -> tuple[int, asyncio.Future[JsonObject]]:
        """Write and flush a JSON-RPC request and return its response future."""

        if self._reader_task.done():
            raise self._terminal_error or AcpProtocolError("ACP connection closed")
        loop = asyncio.get_running_loop()
        request_id = self._next_id
        self._next_id += 1
        future: asyncio.Future[JsonObject] = loop.create_future()
        self._pending[request_id] = future
        try:
            async with self._write_lock:
                await self._write(
                    {
                        "jsonrpc": "2.0",
                        "id": request_id,
                        "method": method,
                        "params": params,
                    }
                )
        except BaseException:
            self._pending.pop(request_id, None)
            future.cancel()
            raise
        return request_id, future

    async def await_response(
        self, method: str, request_id: int, future: asyncio.Future[JsonObject]
    ) -> JsonObject:
        """Wait for a previously sent request's response, racing against EOF."""

        try:
            await asyncio.wait((future, self._reader_task), return_when=asyncio.FIRST_COMPLETED)
            if not future.done():
                raise self._terminal_error or AcpProtocolError("ACP connection closed")
            response = await future
        finally:
            self._pending.pop(request_id, None)
            if not future.done():
                future.cancel()
        if error := response.get("error"):
            raise AcpResponseError(method, error)
        result = response.get("result")
        if result is None:
            return {}
        if not isinstance(result, dict):
            raise AcpProtocolError(f"{method}: response result was not an object")
        return result

    async def request(
        self, method: str, params: JsonObject, *, timeout: float | None = None
    ) -> JsonObject:
        request_id, future = await self.send_request(method, params)
        if timeout is None:
            return await self.await_response(method, request_id, future)
        async with asyncio.timeout(timeout):
            return await self.await_response(method, request_id, future)

    async def notify(self, method: str, params: JsonObject | None = None) -> None:
        message: JsonObject = {"jsonrpc": "2.0", "method": method}
        if params is not None:
            message["params"] = params
        async with self._write_lock:
            await self._write(message)

    async def respond(self, request_id: int | str, result: JsonObject) -> None:
        async with self._write_lock:
            await self._write({"jsonrpc": "2.0", "id": request_id, "result": result})

    async def respond_error(
        self,
        request_id: int | str,
        *,
        code: int,
        message: str,
        data: JsonObject | None = None,
    ) -> None:
        error: JsonObject = {"code": code, "message": message}
        if data is not None:
            error["data"] = data
        async with self._write_lock:
            await self._write({"jsonrpc": "2.0", "id": request_id, "error": error})

    def _release_barriers(self) -> None:
        for barrier in list(self._pending_barriers):
            if not barrier.done():
                barrier.set_result(None)
        self._pending_barriers.clear()

    async def sync_events(self, *, timeout: float = 5.0) -> None:
        """Wait until the event consumer has drained all frames queued before this call."""

        if self._consumer_done.is_set():
            return
        barrier: asyncio.Future[None] = asyncio.get_running_loop().create_future()
        self._pending_barriers.add(barrier)
        self._events.put_nowait(barrier)
        try:
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(barrier, timeout=timeout)
        finally:
            self._pending_barriers.discard(barrier)

    async def iter_events(self) -> AsyncIterator[JsonObject]:
        try:
            while True:
                event = await self._events.get()
                if isinstance(event, asyncio.Future):
                    if not event.done():
                        event.set_result(None)
                    self._pending_barriers.discard(event)
                    continue
                if isinstance(event, BaseException):
                    if event is self._terminal_error:
                        self._events.put_nowait(event)
                    raise event
                yield event
        finally:
            self._consumer_done.set()
            self._release_barriers()

    async def close(self, *, drain_timeout: float = 5.0) -> None:
        if self._reader_task is not None:
            self._reader_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._reader_task
        if self._stderr_task is not None:
            self._stderr_task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await self._stderr_task
        self._consumer_done.set()
        self._release_barriers()
        for future in self._pending.values():
            if not future.done():
                future.set_exception(AcpProtocolError("ACP connection closed"))
        self._pending.clear()
        self._writer.close()
        with contextlib.suppress(Exception):
            await self._writer.wait_closed()
        process, self._process = self._process, None
        if process is not None:
            pgid = process.pid
            if process.returncode is None:
                with contextlib.suppress(ProcessLookupError, PermissionError):
                    if pgid != os.getpgrp():
                        os.killpg(pgid, signal.SIGTERM)
                    else:
                        process.terminate()
                with contextlib.suppress(TimeoutError):
                    await asyncio.wait_for(process.wait(), timeout=min(3.0, drain_timeout))
                if process.returncode is None:
                    with contextlib.suppress(ProcessLookupError, PermissionError):
                        if pgid != os.getpgrp():
                            os.killpg(pgid, signal.SIGKILL)
                        else:
                            process.kill()
                    with contextlib.suppress(TimeoutError):
                        await asyncio.wait_for(process.wait(), timeout=1.0)
            await drain_process_group(pgid, timeout=drain_timeout)

    async def _write(self, message: JsonObject) -> None:
        if self._writer.is_closing():
            raise AcpProtocolError("ACP stdin is closed")
        self._writer.write(json.dumps(message, separators=(",", ":")).encode("utf-8") + b"\n")
        await self._writer.drain()

    async def _reader_loop(self) -> None:
        terminal_error: BaseException = AcpProtocolError("ACP stdout closed")
        try:
            async for line in self._read_frames():
                stripped = line.strip()
                if not stripped:
                    continue
                try:
                    message = json.loads(stripped)
                except json.JSONDecodeError as error:
                    preview = stripped[:_STDERR_LINE_LIMIT].decode("utf-8", errors="replace")
                    await self._events.put(
                        {
                            "method": "daemond/acpStdoutDiagnostic",
                            "params": {"text": f"non-JSON stdout ({error}): {preview}"},
                        }
                    )
                    continue
                if not isinstance(message, dict):
                    preview = stripped[:_STDERR_LINE_LIMIT].decode("utf-8", errors="replace")
                    await self._events.put(
                        {
                            "method": "daemond/acpStdoutDiagnostic",
                            "params": {"text": f"non-object JSON stdout: {preview}"},
                        }
                    )
                    continue
                request_id = message.get("id")
                if (
                    isinstance(request_id, (int, str))
                    and "method" not in message
                    and ("result" in message or "error" in message)
                ):
                    response_id: int | None = None
                    if isinstance(request_id, int):
                        response_id = request_id
                    else:
                        with contextlib.suppress(ValueError):
                            response_id = int(request_id)
                    future = self._pending.get(response_id) if response_id is not None else None
                    if future is not None and not future.done():
                        future.set_result(message)
                    continue
                method = message.get("method")
                if isinstance(request_id, (int, str)) and isinstance(method, str):
                    await self._events.put(message)
                    await self._dispatch_server_request(request_id, method, message.get("params"))
                    continue
                await self._events.put(message)
        except asyncio.CancelledError:
            raise
        except BaseException as error:
            terminal_error = error
        finally:
            self._terminal_error = terminal_error
            for future in self._pending.values():
                if not future.done():
                    future.set_exception(terminal_error)
            await self._events.put(terminal_error)

    async def _dispatch_server_request(
        self, request_id: int | str, method: str, params: Any
    ) -> None:
        if self._request_handler is None:
            await self.respond_error(
                request_id,
                code=-32601,
                message="Unsupported server request",
                data={"method": method},
            )
            return
        try:
            result = await self._request_handler(
                method, dict(params) if isinstance(params, Mapping) else {}
            )
        except NotImplementedError:
            await self.respond_error(
                request_id,
                code=-32601,
                message="Unsupported server request",
                data={"method": method},
            )
        except Exception as error:
            await self.respond_error(
                request_id,
                code=-32603,
                message=str(error),
                data={"method": method},
            )
        else:
            await self.respond(request_id, result)

    async def _read_frames(self) -> AsyncIterator[bytes]:
        buffer = bytearray()
        while chunk := await self._reader.read(_READ_CHUNK_BYTES):
            buffer.extend(chunk)
            while (newline := buffer.find(b"\n")) >= 0:
                frame = bytes(buffer[:newline])
                del buffer[: newline + 1]
                yield frame
            if len(buffer) > _MAX_STDOUT_FRAME_BYTES:
                raise AcpProtocolError(f"ACP stdout frame exceeded {_MAX_STDOUT_FRAME_BYTES} bytes")
        if buffer:
            yield bytes(buffer)

    async def _stderr_loop(self) -> None:
        if self._stderr is None:
            return
        pending = bytearray()
        truncated = False

        async def record_line() -> None:
            text = pending.decode("utf-8", errors="replace")
            if truncated:
                text += "...[truncated]"
            await self._events.put(
                {
                    "method": "daemond/acpStderr",
                    "params": {"text": text},
                }
            )

        while chunk := await self._stderr.read(8 * 1024):
            parts = chunk.split(b"\n")
            for index, part in enumerate(parts):
                remaining = _STDERR_LINE_LIMIT - len(pending)
                pending.extend(part[:remaining])
                truncated |= len(part) > remaining
                if index < len(parts) - 1:
                    pending.extend(b"\n")
                    await record_line()
                    pending.clear()
                    truncated = False
        if pending or truncated:
            await record_line()
