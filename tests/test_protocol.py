from __future__ import annotations

import asyncio

import pytest

from daemond.daemon import Daemon
from daemond.protocol import MAX_FRAME_BYTES, decode_frame, encode_frame


@pytest.mark.asyncio
async def test_unix_server_accepts_large_valid_frame_and_preserves_request_id(tmp_path) -> None:
    daemon = Daemon(tmp_path / "state")
    socket_path = tmp_path / "protocol.sock"
    server = await asyncio.start_unix_server(
        daemon._handle, path=socket_path, limit=MAX_FRAME_BYTES
    )
    try:
        reader, writer = await asyncio.open_unix_connection(socket_path, limit=MAX_FRAME_BYTES)
        request_id = "large-request-id"
        frame = encode_frame(
            {
                "id": request_id,
                "operation": "ping",
                "params": {"padding": "x" * 70_000},
            }
        )
        assert len(frame) > 64 * 1024
        writer.write(frame)
        await writer.drain()

        response = decode_frame(await reader.readline())

        assert response["id"] == request_id
        assert response["ok"] is True
        writer.close()
        await writer.wait_closed()
    finally:
        server.close()
        await server.wait_closed()
        await daemon.supervisor.close()


@pytest.mark.asyncio
async def test_daemon_replaces_oversized_response_with_error(monkeypatch, tmp_path) -> None:
    daemon = Daemon(tmp_path / "state")
    socket_path = tmp_path / "protocol.sock"

    async def oversized_dispatch(operation, params):
        del operation, params
        return {"padding": "x" * MAX_FRAME_BYTES}

    monkeypatch.setattr(daemon, "dispatch", oversized_dispatch)
    server = await asyncio.start_unix_server(
        daemon._handle, path=socket_path, limit=MAX_FRAME_BYTES
    )
    try:
        reader, writer = await asyncio.open_unix_connection(socket_path, limit=MAX_FRAME_BYTES)
        writer.write(encode_frame({"id": "oversized-response", "operation": "ping", "params": {}}))
        await writer.drain()

        raw = await reader.readline()
        response = decode_frame(raw)

        assert len(raw) <= MAX_FRAME_BYTES
        assert response == {
            "id": "oversized-response",
            "ok": False,
            "error": {
                "code": "response_too_large",
                "message": f"response exceeds the {MAX_FRAME_BYTES}-byte frame limit",
            },
        }
        writer.close()
        await writer.wait_closed()
    finally:
        server.close()
        await server.wait_closed()
        await daemon.supervisor.close()
