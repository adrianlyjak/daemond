from __future__ import annotations

import asyncio
import json
import sys

import pytest

from daemond.client import Client, ClientError
from daemond.daemon import Daemon
from daemond.protocol import MAX_FRAME_BYTES, decode_frame, encode_frame


def test_json_frame_is_one_stable_newline_delimited_object() -> None:
    encoded = encode_frame({"operation": "status", "id": "request-1", "params": {}})

    assert encoded.endswith(b"\n")
    assert encoded.count(b"\n") == 1
    assert decode_frame(encoded) == {
        "id": "request-1",
        "operation": "status",
        "params": {},
    }


def test_json_frame_rejects_non_objects_and_oversized_input() -> None:
    with pytest.raises(ValueError, match="JSON object"):
        decode_frame(b"[]\n")
    with pytest.raises(ValueError, match="maximum frame size"):
        decode_frame(b"{" + b" " * MAX_FRAME_BYTES + b"}")


@pytest.mark.asyncio
async def test_unix_protocol_returns_success_and_structured_error_envelopes(tmp_path) -> None:
    daemon = Daemon(tmp_path)
    server = await asyncio.start_unix_server(daemon._handle, path=daemon.socket_path)
    client = Client(tmp_path)
    try:
        ping = await client.request("ping", start=False)
        assert isinstance(ping["pid"], int)

        with pytest.raises(ClientError) as raised:
            await client.request("does-not-exist", start=False)
        assert raised.value.code == "ValueError"
        assert str(raised.value) == "unknown operation: does-not-exist"
    finally:
        server.close()
        await server.wait_closed()


@pytest.mark.asyncio
async def test_spawn_taken_name_returns_coded_error_through_daemon_client_and_cli(tmp_path) -> None:
    daemon = Daemon(tmp_path)
    server = await asyncio.start_unix_server(daemon._handle, path=daemon.socket_path)
    daemon._write_info()
    client = Client(tmp_path)
    params = {"name": "reviewer", "provider": "codex", "workspace": str(tmp_path)}
    try:
        first = await client.request("spawn", params, start=False)
        with pytest.raises(ClientError) as raised:
            await client.request("spawn", params, start=False)
        assert raised.value.code == "name_taken"
        assert first["worker"]["id"] in str(raised.value)

        process = await asyncio.create_subprocess_exec(
            sys.executable,
            "-m",
            "daemond",
            "--state-dir",
            str(tmp_path),
            "spawn",
            "--name",
            "reviewer",
            "--provider",
            "codex",
            "--cwd",
            str(tmp_path),
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        stdout, stderr = await asyncio.wait_for(process.communicate(), timeout=10)
        assert process.returncode == 1, stderr.decode()
        assert stdout == b""
        assert json.loads(stderr) == {
            "ok": False,
            "error": {"code": "name_taken", "message": str(raised.value)},
        }
    finally:
        server.close()
        await server.wait_closed()
        await daemon.supervisor.close()


@pytest.mark.asyncio
async def test_client_translates_response_frame_overflow(monkeypatch, tmp_path) -> None:
    async def send_oversized_response(reader, writer) -> None:
        await reader.readline()
        writer.write(b"x" * 128 + b"\n")
        await writer.drain()
        writer.close()
        await writer.wait_closed()

    monkeypatch.setattr("daemond.client.MAX_FRAME_BYTES", 64)
    socket_path = tmp_path / "daemond.sock"
    server = await asyncio.start_unix_server(send_oversized_response, path=socket_path)
    try:
        with pytest.raises(ClientError) as raised:
            await Client(tmp_path).request("ping", start=False)

        assert raised.value.code == "response_too_large"
        assert str(raised.value) == "daemon response exceeds the 64-byte frame limit"
    finally:
        server.close()
        await server.wait_closed()
