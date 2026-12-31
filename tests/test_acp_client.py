from __future__ import annotations

import asyncio
import contextlib
import sys
from pathlib import Path
from typing import Any

import pytest

from daemond.providers.acp_client import AcpClient, AcpProtocolError, AcpResponseError


def _write_server(path: Path, body: str) -> Path:
    path.write_text(body, encoding="utf-8")
    return path


@pytest.mark.asyncio
async def test_acp_client_interleaved_notifications_and_server_requests(tmp_path: Path) -> None:
    server = _write_server(
        tmp_path / "server.py",
        """
import json, sys

for raw in sys.stdin:
    msg = json.loads(raw)
    if "method" not in msg:
        # Response to server-initiated request
        sys.stdout.write(json.dumps({
            "jsonrpc": "2.0",
            "method": "server/observed",
            "params": {"reply": msg.get("result")},
        }) + "\\n")
        sys.stdout.flush()
        continue
    mid = msg.get("id")
    method = msg["method"]
    if method == "initialize":
        resp = {"jsonrpc": "2.0", "id": mid, "result": {"protocolVersion": 1}}
        sys.stdout.write(json.dumps(resp) + "\\n")
        sys.stdout.flush()
    elif method == "session/prompt":
        upd = {
            "sessionUpdate": "agent_message_chunk",
            "content": {"type": "text", "text": "hi"},
        }
        sys.stdout.write(json.dumps({
            "jsonrpc": "2.0",
            "method": "session/update",
            "params": {"update": upd},
        }) + "\\n")
        sys.stdout.write(json.dumps({
            "jsonrpc": "2.0",
            "id": 99,
            "method": "session/request_permission",
            "params": {"options": [{"optionId": "allow-1", "kind": "allow_once"}]},
        }) + "\\n")
        done = {"jsonrpc": "2.0", "id": mid, "result": {"stopReason": "end_turn"}}
        sys.stdout.write(json.dumps(done) + "\\n")
        sys.stdout.flush()
""",
    )

    seen_requests: list[tuple[str, dict[str, Any]]] = []

    async def handle_server_request(method: str, params: dict[str, Any]) -> dict[str, Any]:
        seen_requests.append((method, params))
        return {"outcome": {"outcome": "selected", "optionId": "allow-1"}}

    client = await AcpClient.launch(
        [sys.executable, "-u", str(server)],
        cwd=tmp_path,
        env={},
        request_handler=handle_server_request,
    )
    events: list[dict[str, Any]] = []

    async def collect() -> None:
        with contextlib.suppress(AcpProtocolError):
            async for event in client.iter_events():
                events.append(event)  # noqa: PERF401

    collector = asyncio.create_task(collect())
    try:
        init = await client.request("initialize", {"protocolVersion": 1}, timeout=5.0)
        assert init == {"protocolVersion": 1}

        req_id, future = await client.send_request("session/prompt", {"sessionId": "s1"})
        result = await client.await_response("session/prompt", req_id, future)
        assert result == {"stopReason": "end_turn"}
        await client.sync_events()

        assert seen_requests == [
            (
                "session/request_permission",
                {"options": [{"optionId": "allow-1", "kind": "allow_once"}]},
            )
        ]
        methods = [e.get("method") for e in events]
        assert "session/update" in methods
        assert "session/request_permission" in methods
    finally:
        await client.close()
        await collector


@pytest.mark.asyncio
async def test_acp_client_surfaces_jsonrpc_error_and_bounded_stderr(tmp_path: Path) -> None:
    server = _write_server(
        tmp_path / "err_server.py",
        """
import json, sys

sys.stderr.write("x" * 20000 + "\\n")
sys.stderr.flush()
for raw in sys.stdin:
    msg = json.loads(raw)
    sys.stdout.write(json.dumps({
        "jsonrpc": "2.0",
        "id": msg["id"],
        "error": {"code": -32602, "message": "bad config", "data": {"field": "mode"}},
    }) + "\\n")
    sys.stdout.flush()
""",
    )
    client = await AcpClient.launch([sys.executable, "-u", str(server)], cwd=tmp_path, env={})
    stderr_events: list[str] = []

    async def collect() -> None:
        with contextlib.suppress(AcpProtocolError):
            async for event in client.iter_events():
                if event.get("method") == "daemond/acpStderr":
                    stderr_events.append(str(event["params"]["text"]))  # noqa: PERF401

    collector = asyncio.create_task(collect())
    try:
        with pytest.raises(AcpResponseError) as exc_info:
            await client.request("session/set_config_option", {}, timeout=5.0)
        assert exc_info.value.code == -32602
        assert exc_info.value.message == "bad config"
        assert exc_info.value.data == {"field": "mode"}
        await client.sync_events()
        assert stderr_events
        assert stderr_events[0].endswith("...[truncated]")
    finally:
        await client.close()
        await collector


@pytest.mark.asyncio
async def test_acp_client_drains_child_process_group_on_close(tmp_path: Path) -> None:
    pid_file = tmp_path / "child.pid"
    server = _write_server(
        tmp_path / "spawner.py",
        f"""
import json, subprocess, sys, time

child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
open({str(pid_file)!r}, "w").write(str(child.pid))
for raw in sys.stdin:
    msg = json.loads(raw)
    reply = {{"jsonrpc": "2.0", "id": msg["id"], "result": {{"ok": True}}}}
    sys.stdout.write(json.dumps(reply) + "\\n")
    sys.stdout.flush()
""",
    )
    client = await AcpClient.launch([sys.executable, "-u", str(server)], cwd=tmp_path, env={})
    result = await client.request("initialize", {}, timeout=5.0)
    assert result == {"ok": True}
    child_pid = int(pid_file.read_text(encoding="utf-8"))
    assert Path(f"/proc/{child_pid}").exists()

    await client.close(drain_timeout=3.0)
    assert not Path(f"/proc/{child_pid}").exists()
    # Second close must be an idempotent no-op after the process is reaped.
    await client.close(drain_timeout=1.0)


@pytest.mark.asyncio
async def test_acp_client_non_json_stdout_emits_diagnostic_and_keeps_streaming(
    tmp_path: Path,
) -> None:
    server = _write_server(
        tmp_path / "noisy.py",
        """
import json, sys

for raw in sys.stdin:
    msg = json.loads(raw)
    sys.stdout.write("WARN: stray banner on stdout\\n")
    sys.stdout.write("123\\n")
    upd = {"sessionUpdate": "agent_message_chunk", "content": {"type": "text", "text": "ok"}}
    sys.stdout.write(json.dumps({
        "jsonrpc": "2.0",
        "method": "session/update",
        "params": {"update": upd},
    }) + "\\n")
    done = {"jsonrpc": "2.0", "id": msg["id"], "result": {"ok": True}}
    sys.stdout.write(json.dumps(done) + "\\n")
    sys.stdout.flush()
""",
    )
    client = await AcpClient.launch([sys.executable, "-u", str(server)], cwd=tmp_path, env={})
    events: list[dict[str, Any]] = []

    async def collect() -> None:
        with contextlib.suppress(AcpProtocolError):
            async for event in client.iter_events():
                events.append(event)  # noqa: PERF401

    collector = asyncio.create_task(collect())
    try:
        assert await client.request("ping", {}, timeout=5.0) == {"ok": True}
        await client.sync_events()
        methods = [e.get("method") for e in events]
        assert methods.count("daemond/acpStdoutDiagnostic") == 2
        assert "session/update" in methods
        assert client.running
    finally:
        await client.close()
        await collector


@pytest.mark.asyncio
async def test_acp_client_sync_events_drains_final_chunk_on_immediate_eof(tmp_path: Path) -> None:
    server = _write_server(
        tmp_path / "oneshot.py",
        """
import json, sys

raw = sys.stdin.readline()
msg = json.loads(raw)
upd = {"sessionUpdate": "agent_message_chunk", "content": {"type": "text", "text": "LAST_WORD"}}
sys.stdout.write(json.dumps({
    "jsonrpc": "2.0",
    "method": "session/update",
    "params": {"update": upd},
}) + "\\n")
done = {"jsonrpc": "2.0", "id": msg["id"], "result": {"stopReason": "end_turn"}}
sys.stdout.write(json.dumps(done) + "\\n")
sys.stdout.flush()
# Exit immediately so EOF races ahead of the consumer.
""",
    )
    client = await AcpClient.launch([sys.executable, "-u", str(server)], cwd=tmp_path, env={})
    seen_texts: list[str] = []
    ready_to_consume = asyncio.Event()

    async def slow_consumer() -> None:
        await ready_to_consume.wait()
        with contextlib.suppress(AcpProtocolError):
            async for event in client.iter_events():
                if event.get("method") == "session/update":
                    seen_texts.append(event["params"]["update"]["content"]["text"])  # noqa: PERF401

    consumer = asyncio.create_task(slow_consumer())
    try:
        req_id, future = await client.send_request("session/prompt", {})
        res = await client.await_response("session/prompt", req_id, future)
        assert res == {"stopReason": "end_turn"}
        # Wait until _reader_loop has definitely seen EOF before starting consumer.
        for _ in range(50):
            if not client.running:
                break
            await asyncio.sleep(0.01)
        ready_to_consume.set()
        await client.sync_events(timeout=2.0)
        assert seen_texts == ["LAST_WORD"]
    finally:
        await client.close()
        await consumer


@pytest.mark.asyncio
async def test_acp_client_rejects_oversized_stdout_frame(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import daemond.providers.acp_client as client_module

    monkeypatch.setattr(client_module, "_MAX_STDOUT_FRAME_BYTES", 256)
    server = _write_server(
        tmp_path / "huge.py",
        "import sys; sys.stdout.write('a' * 1024); sys.stdout.flush()\n",
    )
    client = await AcpClient.launch([sys.executable, "-u", str(server)], cwd=tmp_path, env={})
    try:
        with pytest.raises(AcpProtocolError, match="exceeded"):
            async for _ in client.iter_events():
                pass
    finally:
        await client.close()
