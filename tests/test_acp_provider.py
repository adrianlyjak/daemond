from __future__ import annotations

import asyncio
import json
import os
import sys
from pathlib import Path
from typing import Any

import pytest

from daemond.client import Client
from daemond.models import (
    DeliveryResult,
    MessageMode,
    Provider,
    WorkerState,
    capture_caller_path,
    resolve_executable_path,
    subprocess_path,
    validated_config,
)
from daemond.protocol import ProviderError
from daemond.providers import create_adapter
from daemond.providers.acp import (
    AcpAdapter,
    build_acp_environment,
    resolve_acp_command,
)
from daemond.store import Store
from daemond.supervisor import Supervisor

FAKE_ACP_SERVER = r"""
import json
import os
import sys
import threading
import time
from pathlib import Path

STATE_PATH = Path(os.environ["FAKE_ACP_STATE"])
MODE = os.environ.get("FAKE_ACP_BEHAVIOR", "normal")
SUPPORT_STEERING = os.environ.get("FAKE_ACP_STEERING", "1") == "1"
SUPPORT_RESUME = os.environ.get("FAKE_ACP_RESUME", "1") == "1"
SUPPORT_LOAD = os.environ.get("FAKE_ACP_LOAD", "1") == "1"
SUPPORT_FORK = os.environ.get("FAKE_ACP_FORK", "1") == "1"
FORK_RETURN_SOURCE = os.environ.get("FAKE_ACP_FORK_RETURN_SOURCE", "0") == "1"
SUPPORT_SYSTEM_PROMPT = os.environ.get("FAKE_ACP_SYSTEM_PROMPT", "1") == "1"
FAIL_FIRST_CONFIG = os.environ.get("FAKE_ACP_FAIL_FIRST_CONFIG", "0") == "1"
PROMPT_PERMISSION = os.environ.get("FAKE_ACP_ASK_PERMISSION", "0") == "1"
COMPACT_USAGE = os.environ.get("FAKE_ACP_COMPACT_USAGE", "0") == "1"
FORK_DELAY = float(os.environ.get("FAKE_ACP_FORK_DELAY", "0"))
PROVIDER = os.environ.get("FAKE_ACP_PROVIDER", "claude")

write_lock = threading.Lock()
state_lock = threading.Lock()
cancel_event = threading.Event()
active_turn = {"running": False, "steered": [], "req_id": None}
perm_event = threading.Event()
perm_result = {"value": None}


def send(obj):
    with write_lock:
        sys.stdout.write(json.dumps(obj, separators=(",", ":")) + "\n")
        sys.stdout.flush()


def load_state():
    if STATE_PATH.exists():
        return json.loads(STATE_PATH.read_text(encoding="utf-8"))
    return {"sessions": {}, "calls": [], "configs": []}


def save_state(data):
    STATE_PATH.write_text(json.dumps(data), encoding="utf-8")


def record_call(method, params):
    with state_lock:
        data = load_state()
        data["calls"].append({"method": method, "params": params})
        save_state(data)


def run_prompt(req_id, session_id, text):
    cancel_event.clear()
    with state_lock:
        active_turn["running"] = True
        active_turn["steered"] = []
        active_turn["req_id"] = req_id

    try:
        if text == "/compact":
            if COMPACT_USAGE:
                send({
                    "jsonrpc": "2.0",
                    "method": "session/update",
                    "params": {
                        "sessionId": session_id,
                        "update": {
                            "sessionUpdate": "usage_update",
                            "used": 18000,
                            "size": 1000000,
                        },
                    },
                })
            send({"jsonrpc": "2.0", "id": req_id, "result": {"stopReason": "end_turn"}})
            return

        if PROMPT_PERMISSION:
            perm_event.clear()
            send({
                "jsonrpc": "2.0",
                "id": 9001,
                "method": "session/request_permission",
                "params": {
                    "sessionId": session_id,
                    "toolCall": {"toolCallId": "tc-perm", "title": "Run shell"},
                    "options": [
                        {"optionId": "allow-once", "kind": "allow_once"},
                        {"optionId": "reject-once", "kind": "reject_once"},
                    ],
                },
            })
            perm_event.wait(timeout=5.0)
            record_call("permission_outcome", perm_result["value"])

        if text.startswith("SLOW:"):
            send({
                "jsonrpc": "2.0",
                "method": "session/update",
                "params": {
                    "sessionId": session_id,
                    "update": {
                        "sessionUpdate": "tool_call",
                        "toolCallId": "tc-slow",
                        "title": "sleep",
                        "kind": "execute",
                        "status": "in_progress",
                    },
                },
            })
            deadline = time.monotonic() + 2.0
            while time.monotonic() < deadline:
                if cancel_event.is_set():
                    send({
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "result": {
                            "stopReason": "cancelled",
                            "usage": {"inputTokens": 5, "outputTokens": 1, "totalTokens": 6},
                        },
                    })
                    return
                with state_lock:
                    if active_turn["steered"]:
                        break
                time.sleep(0.02)

            with state_lock:
                steered = list(active_turn["steered"])
            reply = f"DONE:{text}" + (f"|STEERED:{','.join(steered)}" if steered else "")
            send({
                "jsonrpc": "2.0",
                "method": "session/update",
                "params": {
                    "sessionId": session_id,
                    "update": {
                        "sessionUpdate": "agent_message_chunk",
                        "content": {"type": "text", "text": reply},
                    },
                },
            })
            send({
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "stopReason": "end_turn",
                    "usage": {"inputTokens": 20, "outputTokens": 10, "totalTokens": 30},
                },
            })
            return

        if text == "FAIL_RPC":
            send({
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32000, "message": "upstream quota exceeded"},
            })
            return

        # Normal multi-step turn: commentary -> tool_call -> usage_update -> final reply
        send({
            "jsonrpc": "2.0",
            "method": "session/update",
            "params": {
                "sessionId": session_id,
                "update": {
                    "sessionUpdate": "agent_message_chunk",
                    "content": {"type": "text", "text": "Checking files."},
                },
            },
        })
        send({
            "jsonrpc": "2.0",
            "method": "session/update",
            "params": {
                "sessionId": session_id,
                "update": {
                    "sessionUpdate": "tool_call",
                    "toolCallId": "tc-1",
                    "title": "Read file",
                    "kind": "read",
                    "status": "in_progress",
                },
            },
        })
        send({
            "jsonrpc": "2.0",
            "method": "session/update",
            "params": {
                "sessionId": session_id,
                "update": {
                    "sessionUpdate": "tool_call_update",
                    "toolCallId": "tc-1",
                    "status": "completed",
                },
            },
        })
        with state_lock:
            data = load_state()
            history = data["sessions"].setdefault(session_id, [])
            history.append(text)
            save_state(data)
            remembered = history[0]

        if text == "MULTI_USAGE":
            send({
                "jsonrpc": "2.0",
                "method": "session/update",
                "params": {
                    "sessionId": session_id,
                    "update": {
                        "sessionUpdate": "usage_update",
                        "used": 10000,
                        "size": 400000,
                    },
                },
            })
            send({
                "jsonrpc": "2.0",
                "method": "session/update",
                "params": {
                    "sessionId": session_id,
                    "update": {
                        "sessionUpdate": "usage_update",
                        "used": 12500,
                        "size": 1000000,
                    },
                },
            })
            send({
                "jsonrpc": "2.0",
                "method": "session/update",
                "params": {
                    "sessionId": session_id,
                    "update": {
                        "sessionUpdate": "agent_message_chunk",
                        "content": {"type": "text", "text": "MULTI_OK"},
                    },
                },
            })
            send({
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "stopReason": "end_turn",
                    "usage": {"inputTokens": 99000, "outputTokens": 999, "totalTokens": 99999},
                },
            })
            return

        used_tokens = 500000 if text == "TRIGGER_COMPACT" else 1200
        send({
            "jsonrpc": "2.0",
            "method": "session/update",
            "params": {
                "sessionId": session_id,
                "update": {
                    "sessionUpdate": "usage_update",
                    "used": used_tokens,
                    "size": 1000000,
                },
            },
        })
        reply = f"REMEMBERED:{remembered}" if text == "RECALL" else f"REPLY:{text}"
        for part in (reply[:4], reply[4:]):
            send({
                "jsonrpc": "2.0",
                "method": "session/update",
                "params": {
                    "sessionId": session_id,
                    "update": {
                        "sessionUpdate": "agent_message_chunk",
                        "content": {"type": "text", "text": part},
                    },
                },
            })
        send({
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "stopReason": "end_turn",
                "usage": {
                    "inputTokens": 100,
                    "cachedReadTokens": 50,
                    "cachedWriteTokens": 10,
                    "outputTokens": 25,
                    "thoughtTokens": 5,
                    "totalTokens": 185,
                },
            },
        })
    finally:
        with state_lock:
            active_turn["running"] = False
            active_turn["req_id"] = None


def session_payload(session_id):
    if PROVIDER == "agy":
        return {
            "sessionId": session_id,
            "models": {
                "availableModels": [
                    {"modelId": "gemini-4-neon-high", "name": "Gemini 4 Neon (High)"},
                    {"modelId": "gemini-4-neon-xhigh", "name": "Gemini 4 Neon (XHigh)"},
                ],
                "currentModelId": "gemini-4-neon-high",
            },
            "configOptions": [
                {
                    "id": "model",
                    "category": "model",
                    "currentValue": "gemini-4-neon",
                    "options": [{"value": "gemini-4-neon"}, {"value": "gemini-4-carbon"}],
                },
                {
                    "id": "thought_level",
                    "category": "thought_level",
                    "currentValue": "high",
                    "options": [{"value": "low"}, {"value": "high"}, {"value": "xhigh"}],
                },
            ],
        }
    if PROVIDER == "codex":
        return {
            "sessionId": session_id,
            "configOptions": [
                {
                    "id": "model",
                    "category": "model",
                    "currentValue": "gpt-6.2-sol",
                    "options": [
                        {"value": "gpt-6-luna"},
                        {"value": "gpt-6.2-sol"},
                        {"value": "gpt-6.3-astra"},
                    ],
                },
                {
                    "id": "reasoning_effort",
                    "category": "thought_level",
                    "currentValue": "high",
                    "options": [{"value": "low"}, {"value": "high"}, {"value": "xhigh"}],
                },
                {
                    "id": "mode",
                    "category": "mode",
                    "currentValue": os.environ.get("INITIAL_AGENT_MODE", "agent"),
                    "options": [
                        {"value": "read-only"},
                        {"value": "workspace-write"},
                        {"value": "agent"},
                        {"value": "agent-full-access"},
                    ],
                },
            ],
        }
    return {
        "sessionId": session_id,
        "configOptions": [
            {
                "id": "model",
                "category": "model",
                "currentValue": "opus",
                "options": [{"value": "opus"}, {"value": "sonnet"}, {"value": "haiku"}],
            },
            {
                "id": "effort",
                "category": "thought_level",
                "currentValue": "medium",
                "options": [
                    {"value": "low"},
                    {"value": "medium"},
                    {"value": "high"},
                    {"value": "max"},
                ],
            },
            {
                "id": "mode",
                "category": "mode",
                "currentValue": "default",
                "options": [
                    {"value": "default"},
                    {"value": "acceptEdits"},
                    {"value": "plan"},
                    {"value": "auto"},
                    {"value": "bypassPermissions"},
                ],
            },
        ],
    }


for raw in sys.stdin:
    raw = raw.strip()
    if not raw:
        continue
    msg = json.loads(raw)
    if "method" not in msg:
        if msg.get("id") == 9001:
            perm_result["value"] = msg.get("result")
            perm_event.set()
        continue

    method = msg["method"]
    params = msg.get("params") or {}
    req_id = msg.get("id")
    record_call(method, params)

    if method == "initialize":
        sess_caps = {"close": {}}
        if SUPPORT_RESUME:
            sess_caps["resume"] = {}
        if SUPPORT_FORK:
            sess_caps["fork"] = {}
        agent_caps = {
            "loadSession": SUPPORT_LOAD,
            "sessionCapabilities": sess_caps,
        }
        if SUPPORT_SYSTEM_PROMPT:
            if PROVIDER == "agy":
                agent_caps["_meta"] = {"antigravity": {"systemPrompt": {"append": True}}}
            elif PROVIDER == "claude":
                sess_caps["systemPrompt"] = {"mode": {"override": {}}}
            else:
                sess_caps["systemPrompt"] = {}
        result = {
            "protocolVersion": 1,
            "agentInfo": {"name": f"fake-{PROVIDER}-acp", "version": "1.0.0"},
            "agentCapabilities": agent_caps,
            "_meta": {"steering": {"supported": SUPPORT_STEERING}},
        }
        send({"jsonrpc": "2.0", "id": req_id, "result": result})
    elif method == "session/new":
        sid = f"{PROVIDER}-sess-001"
        send({"jsonrpc": "2.0", "id": req_id, "result": session_payload(sid)})
    elif method == "session/resume":
        sid = params["sessionId"]
        send({"jsonrpc": "2.0", "id": req_id, "result": session_payload(sid)})
    elif method == "session/load":
        sid = params["sessionId"]
        # Simulate history and usage replay during session/load!
        send({
            "jsonrpc": "2.0",
            "method": "session/update",
            "params": {
                "sessionId": sid,
                "update": {
                    "sessionUpdate": "agent_message_chunk",
                    "content": {"type": "text", "text": "REPLAYED_OLD_MESSAGE"},
                },
            },
        })
        send({
            "jsonrpc": "2.0",
            "method": "session/update",
            "params": {
                "sessionId": sid,
                "update": {
                    "sessionUpdate": "usage_update",
                    "used": 999999,
                    "size": 999999,
                },
            },
        })
        send({"jsonrpc": "2.0", "id": req_id, "result": session_payload(sid)})
    elif method == "session/fork":
        if FORK_DELAY > 0:
            time.sleep(FORK_DELAY)
        src_sid = params["sessionId"]
        if FORK_RETURN_SOURCE:
            send({"jsonrpc": "2.0", "id": req_id, "result": session_payload(src_sid)})
            continue
        with state_lock:
            data = load_state()
            fork_num = data.get("fork_count", 0) + 1
            data["fork_count"] = fork_num
            fid = f"{PROVIDER}-fork-{fork_num:03d}"
            data["sessions"][fid] = list(data["sessions"].get(src_sid, []))
            save_state(data)
        send({"jsonrpc": "2.0", "id": req_id, "result": session_payload(fid)})
    elif method in ("session/set_config_option", "session/set_model", "session/set_mode"):
        with state_lock:
            data = load_state()
            already_failed = data.get("config_failed_once", False)
            data["configs"].append({"method": method, "params": params})
            if FAIL_FIRST_CONFIG and not already_failed:
                data["config_failed_once"] = True
                save_state(data)
                send({
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {"code": -32000, "message": "transient config error"},
                })
                continue
            save_state(data)
        cfg_id = params.get("configId")
        val = params.get("value") or params.get("modelId")
        if val == "invalid-model":
            err_msg = (
                "Invalid params"
                if PROVIDER == "codex"
                else f"Unknown model ID: {val}"
                if PROVIDER == "agy"
                else f"Invalid params: Model '{val}' not found"
            )
            send({
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32602, "message": err_msg},
            })
            continue
        if (
            method == "session/set_config_option"
            and cfg_id == "model"
            and val == "claude-haiku-no-effort"
        ):
            payload = session_payload(params["sessionId"])
            opts = [o for o in payload["configOptions"] if o["id"] != "effort"]
            for o in opts:
                if o["id"] == "model":
                    o["currentValue"] = val
            send({"jsonrpc": "2.0", "id": req_id, "result": {"configOptions": opts}})
            continue
        if (
            method == "session/set_config_option"
            and PROVIDER == "agy"
            and cfg_id == "thought_level"
            and val == "xhigh"
            and any(
                c["params"].get("value") == "gemini-4-carbon"
                or c["params"].get("modelId", "").startswith("gemini-4-carbon")
                for c in load_state()["configs"]
            )
        ):
            send({
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32602, "message": "xhigh not supported for gemini-4-carbon"},
            })
            continue
        if method == "session/set_model":
            send({"jsonrpc": "2.0", "id": req_id, "result": {}})
        else:
            payload = session_payload(params["sessionId"])
            opts = payload.get("configOptions", [])
            for o in opts:
                if o["id"] == cfg_id:
                    o["currentValue"] = val
            send({"jsonrpc": "2.0", "id": req_id, "result": {"configOptions": opts}})
    elif method == "session/prompt":
        text = "".join(b.get("text", "") for b in params.get("prompt") or [])
        t = threading.Thread(
            target=run_prompt, args=(req_id, params["sessionId"], text), daemon=True
        )
        t.start()
    elif method == "_session/steering":
        text = "".join(b.get("text", "") for b in params.get("prompt") or [])
        with state_lock:
            if active_turn["running"]:
                active_turn["steered"].append(text)
                resp = {"outcome": "injected"}
            else:
                resp = {"outcome": "promptRequired", "reason": "noRunningTurn"}
        send({"jsonrpc": "2.0", "id": req_id, "result": resp})
    elif method == "session/cancel":
        cancel_event.set()
    elif method == "session/close":
        send({"jsonrpc": "2.0", "id": req_id, "result": {}})
    else:
        if req_id is not None:
            send({
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32601, "message": f"Unknown: {method}"},
            })
"""


def _install_fake_server(tmp_path: Path) -> Path:
    path = tmp_path / "fake_acp_server.py"
    path.write_text(FAKE_ACP_SERVER, encoding="utf-8")
    return path


def test_validated_config_accepts_acp_command_and_rejects_invalid() -> None:
    assert validated_config(Provider.CLAUDE, {"acp_command": ["/bin/acp"]}) == {
        "acp_command": ["/bin/acp"]
    }
    with pytest.raises(ValueError, match="acp_command"):
        validated_config(Provider.CLAUDE, {"acp_command": []})
    assert validated_config(Provider.CLAUDE, {"path": "/opt/bin"}) == {"path": "/opt/bin"}
    for bad in ("", None, 123, "/a\0/b"):
        with pytest.raises(ValueError, match="path"):
            validated_config(Provider.CLAUDE, {"path": bad})


def test_path_helpers(tmp_path: Path) -> None:
    home = tmp_path / "home"
    local_bin, user_bin = str(home / ".local" / "bin"), str(home / ".bin")
    assert (
        subprocess_path(
            f"/usr/bin:{local_bin}:/bin:/opt/x", f"/opt/x:/opt/node:{user_bin}:/opt/x", home=home
        )
        == f"/opt/x:/opt/node:{user_bin}:{local_bin}:/usr/bin:/bin"
    )
    defpath = os.pathsep.join(e for e in os.defpath.split(os.pathsep) if e)
    assert subprocess_path(None, "/opt/c", home=home) == f"/opt/c:{local_bin}:{user_bin}:{defpath}"
    durable_bin, lib_dir = tmp_path / "fnm" / "bin", tmp_path / "fnm" / "lib"
    durable_bin.mkdir(parents=True)
    lib_dir.mkdir()
    for target in (durable_bin / "node", lib_dir / "cli.js"):
        target.write_text("#!/bin/sh\nexit 0\n")
        target.chmod(0o755)
    (durable_bin / "claude").symlink_to(Path("..") / "lib" / "cli.js")
    (tmp_path / "ms").symlink_to(tmp_path / "fnm")
    ephemeral_bin = tmp_path / "ms" / "bin"
    assert capture_caller_path({"PATH": f"/a:{ephemeral_bin}:/usr/bin:{ephemeral_bin}"}) == (
        f"/a:{ephemeral_bin}:{durable_bin}:/usr/bin"
    )
    assert capture_caller_path({}) is None
    assert capture_caller_path({"PATH": ""}) is None
    assert resolve_executable_path(str(ephemeral_bin / "claude")) == str(durable_bin / "claude")


def test_build_acp_environment_path(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path))
    bins, src = f"{tmp_path / '.local' / 'bin'}:{tmp_path / '.bin'}", {"PATH": "/usr/bin:/bin"}
    c_env = build_acp_environment(Provider.CLAUDE, "w-1", {"path": "/opt/fnm:/usr/bin"}, source=src)
    x_env = build_acp_environment(Provider.CODEX, "w-2", {}, source=src)
    assert c_env["PATH"] == f"/opt/fnm:/usr/bin:{bins}:/bin"
    assert x_env["PATH"] == f"{bins}:/usr/bin:/bin"


def test_environment_strips_api_keys_and_sets_provider_vars(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path))
    source = {
        "PATH": "/usr/bin",
        "ANTHROPIC_API_KEY": "sk-ant-secret",
        "OPENAI_API_KEY": "sk-openai-secret",
        "CODEX_API_KEY": "sk-codex-secret",
        "GEMINI_API_KEY": "gm-secret",
        "GOOGLE_API_KEY": "gg-secret",
        "CLAUDECODE": "1",
        "CLAUDE_CODE_SESSION_ID": "parent-session",
        "CODEX_THREAD_ID": "parent-thread",
        "CODEX_HOME": str(tmp_path / ".omnigent" / "codex-native" / "s1"),
    }

    claude_env = build_acp_environment(
        Provider.CLAUDE,
        "w-1",
        {"claude_path": "/opt/bin/claude", "attribution_tag": "team-a"},
        source=source,
    )
    assert "ANTHROPIC_API_KEY" not in claude_env
    assert "CLAUDECODE" not in claude_env
    assert "CLAUDE_CODE_SESSION_ID" not in claude_env
    assert claude_env["CLAUDE_CODE_EXECUTABLE"] == "/opt/bin/claude"
    assert claude_env["DAEMOND_WORKER_ID"] == "w-1"
    assert claude_env["DAEMOND_ATTRIBUTION_TAG"] == "team-a"

    codex_env = build_acp_environment(
        Provider.CODEX,
        "w-2",
        {"codex_path": "/opt/bin/daemond-codex"},
        source=source,
    )
    assert "OPENAI_API_KEY" not in codex_env
    assert "CODEX_API_KEY" not in codex_env
    assert "CODEX_HOME" not in codex_env
    assert codex_env["CODEX_PATH"] == "/opt/bin/daemond-codex"
    assert codex_env["INITIAL_AGENT_MODE"] == "agent-full-access"

    agy_env = build_acp_environment(Provider.AGY, "w-3", {}, source=source)
    assert "GEMINI_API_KEY" not in agy_env
    assert "GOOGLE_API_KEY" not in agy_env


def test_resolve_acp_command_priority_and_missing_binary_error(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    assert resolve_acp_command(Provider.CLAUDE, {"acp_command": ["/bin/custom-acp"]}) == [
        "/bin/custom-acp"
    ]
    assert resolve_acp_command(
        Provider.CLAUDE, {}, env={"DAEMOND_CLAUDE_ACP_BIN": "/opt/claude-acp"}
    ) == ["/opt/claude-acp"]
    assert resolve_acp_command(Provider.AGY, {"agy_path": "/opt/agy"}, env={}) == [
        "/opt/agy",
        "acp",
        "--dangerously-skip-permissions",
    ]
    monkeypatch.setattr("shutil.which", lambda _name: None)
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path))
    with pytest.raises(ProviderError, match="claude-agent-acp not found"):
        resolve_acp_command(Provider.CLAUDE, {}, env={})


def test_create_adapter_routes_acp_transport(tmp_path: Path) -> None:
    async def sink(_event: Any) -> None:
        return None

    for provider in ("claude", "codex", "agy"):
        adapter = create_adapter("w-1", tmp_path, {}, {"provider": provider}, sink)
        assert isinstance(adapter, AcpAdapter)
        assert adapter.provider is Provider(provider)


@pytest.mark.asyncio
async def test_supervisor_acp_tool_turn_usage_cold_resume_and_arm(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    server = _install_fake_server(tmp_path)
    state_file = tmp_path / "fake_state.json"
    monkeypatch.setenv("FAKE_ACP_STATE", str(state_file))
    monkeypatch.setenv("FAKE_ACP_PROVIDER", "claude")
    monkeypatch.setenv("FAKE_ACP_STEERING", "1")
    monkeypatch.setenv("FAKE_ACP_RESUME", "1")

    store = Store(tmp_path / "daemond.sqlite3")
    supervisor = Supervisor(store, idle_provider_lease=60.0, state_dir=tmp_path)
    await supervisor.initialize()
    try:
        arm_marker = tmp_path / "arm_ran.txt"
        arm_script = tmp_path / "arm.py"
        arm_script.write_text(
            f"import os; open({str(arm_marker)!r}, 'w').write(os.environ['DAEMOND_OUTCOME'])\n",
            encoding="utf-8",
        )
        spawned = await supervisor.spawn(
            name="acp-claude",
            provider=Provider.CLAUDE,
            workspace=str(tmp_path),
            config={
                "acp_command": [sys.executable, "-u", str(server)],
                "model": "sonnet",
                "reasoning_effort": "high",
                "permission_mode": "bypassPermissions",
            },
            prompt="SECRET_42",
            attribution_tag="spike-tag",
            arm={
                "argv": [sys.executable, str(arm_script)],
                "cwd": str(tmp_path),
                "deadline": 30.0,
            },
        )
        assert spawned["message"]["result"] == DeliveryResult.NEW_TURN
        waited = await supervisor.wait(["acp-claude"], timeout=10.0)
        assert waited["workers"]["acp-claude"]["outcome"] == "completed"

        # Wait briefly for arm script to settle.
        for _ in range(40):
            if arm_marker.exists():
                break
            await asyncio.sleep(0.05)
        assert arm_marker.read_text(encoding="utf-8") == "completed"

        # Check assistant.message boundary splitting (commentary + final reply are separate events)
        history = await supervisor.history("acp-claude")
        messages = [
            e["payload"]["text"] for e in history["events"] if e["kind"] == "assistant.message"
        ]
        assert messages == ["Checking files.", "REPLY:SECRET_42"]
        assert history["attribution"]["provider_session_id"] == "claude-sess-001"
        assert history["attribution"]["provider_session_kind"] == "claude_session_id"
        assert history["attribution"]["tag"] == "spike-tag"
        assert history["usage"]["counters"]["input_tokens"] == 100
        assert history["usage"]["counters"]["cached_input_tokens"] == 50
        assert history["usage"]["counters"]["cache_write_input_tokens"] == 10
        assert history["usage"]["counters"]["output_tokens"] == 25
        assert history["usage"]["counters"]["reasoning_output_tokens"] == 5
        assert history["usage"]["counters"]["total_tokens"] == 185

        # Stop worker (kills subprocess, calls session/close) and cold-resume via send
        await supervisor.stop("acp-claude")
        assert store.get_worker("acp-claude").state is WorkerState.STOPPED

        await supervisor.send("acp-claude", "RECALL", MessageMode.AUTO)
        waited2 = await supervisor.wait(["acp-claude"], timeout=10.0)
        assert waited2["workers"]["acp-claude"]["outcome"] == "completed"

        history2 = await supervisor.history("acp-claude")
        messages2 = [
            e["payload"]["text"] for e in history2["events"] if e["kind"] == "assistant.message"
        ]
        assert "REMEMBERED:SECRET_42" in messages2
        assert history2["usage"]["counters"]["total_tokens"] == 370

        fake_state = json.loads(state_file.read_text(encoding="utf-8"))
        methods = [c["method"] for c in fake_state["calls"]]
        assert "session/close" in methods
        assert "session/resume" in methods
    finally:
        await supervisor.close()


@pytest.mark.asyncio
async def test_acp_live_steering_and_interrupt_reuse(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    server = _install_fake_server(tmp_path)
    state_file = tmp_path / "steer_state.json"
    monkeypatch.setenv("FAKE_ACP_STATE", str(state_file))
    monkeypatch.setenv("FAKE_ACP_PROVIDER", "codex")
    monkeypatch.setenv("FAKE_ACP_STEERING", "1")

    store = Store(tmp_path / "daemond.sqlite3")
    supervisor = Supervisor(store, idle_provider_lease=60.0, state_dir=tmp_path)
    await supervisor.initialize()
    try:
        await supervisor.spawn(
            name="acp-codex",
            provider=Provider.CODEX,
            workspace=str(tmp_path),
            config={
                "acp_command": [sys.executable, "-u", str(server)],
                "model": "gpt-6.3-astra",
                "reasoning_effort": "xhigh",
            },
            prompt="SLOW:first",
        )
        # Running ACP worker must block daemon restart via busy_workers()
        assert Client(tmp_path).busy_workers() == ["acp-codex"]

        steer_msg = await supervisor.send("acp-codex", "extra-hint", MessageMode.STEER)
        assert steer_msg.result is DeliveryResult.ACTIVE_TURN_STEER
        waited = await supervisor.wait(["acp-codex"], timeout=10.0)
        assert waited["workers"]["acp-codex"]["outcome"] == "completed"

        history = await supervisor.history("acp-codex")
        texts = [
            e["payload"]["text"] for e in history["events"] if e["kind"] == "assistant.message"
        ]
        assert "DONE:SLOW:first|STEERED:extra-hint" in texts

        # Now start a slow turn and interrupt it with a replacement message
        await supervisor.send("acp-codex", "SLOW:cancelme", MessageMode.AUTO)
        await asyncio.sleep(0.05)
        rep = await supervisor.send("acp-codex", "AFTER_CANCEL", MessageMode.INTERRUPT)
        assert rep.result is DeliveryResult.INTERRUPTED_REPLACEMENT
        waited_after = await supervisor.wait(["acp-codex"], timeout=10.0)
        assert waited_after["workers"]["acp-codex"]["outcome"] == "completed"

        history2 = await supervisor.history("acp-codex")
        texts2 = [
            e["payload"]["text"] for e in history2["events"] if e["kind"] == "assistant.message"
        ]
        assert "REPLY:AFTER_CANCEL" in texts2
        # Confirm same warm process was reused (only one initialize call)
        fake_state = json.loads(state_file.read_text(encoding="utf-8"))
        assert sum(1 for c in fake_state["calls"] if c["method"] == "initialize") == 1
    finally:
        await supervisor.close()


@pytest.mark.asyncio
async def test_acp_agy_model_fallback_queueing_and_load_replay_suppression(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    server = _install_fake_server(tmp_path)
    state_file = tmp_path / "agy_state.json"
    monkeypatch.setenv("FAKE_ACP_STATE", str(state_file))
    monkeypatch.setenv("FAKE_ACP_PROVIDER", "agy")
    monkeypatch.setenv("FAKE_ACP_STEERING", "0")
    monkeypatch.setenv("FAKE_ACP_RESUME", "0")
    monkeypatch.setenv("FAKE_ACP_LOAD", "1")

    store = Store(tmp_path / "daemond.sqlite3")
    supervisor = Supervisor(store, idle_provider_lease=60.0, state_dir=tmp_path)
    await supervisor.initialize()
    try:
        await supervisor.spawn(
            name="acp-agy",
            provider=Provider.AGY,
            workspace=str(tmp_path),
            config={
                "acp_command": [sys.executable, "-u", str(server)],
                "model": "gemini-4-neon-xhigh",
                "reasoning_effort": "xhigh",
            },
            prompt="SLOW:one",
        )
        # Running agy ACP worker also guards daemon restart
        assert Client(tmp_path).busy_workers() == ["acp-agy"]

        # agy cannot steer: explicit steer fails, auto queues in SQLite inbox
        bad = await supervisor.send("acp-agy", "nope", MessageMode.STEER)
        assert bad.result is DeliveryResult.FAILED
        queued = await supervisor.send("acp-agy", "FOLLOWUP", MessageMode.AUTO)
        assert queued.result is DeliveryResult.QUEUED

        # Wait until queued follow-up finishes too
        for _ in range(100):
            h = await supervisor.history("acp-agy")
            texts = [e["payload"]["text"] for e in h["events"] if e["kind"] == "assistant.message"]
            if "REPLY:FOLLOWUP" in texts:
                break
            await asyncio.sleep(0.05)
        else:
            pytest.fail("queued agy follow-up did not finish")

        # Verify gemini-4-neon-xhigh used session/set_model fallback
        fake_state = json.loads(state_file.read_text(encoding="utf-8"))
        assert any(
            c["method"] == "session/set_model" and c["params"]["modelId"] == "gemini-4-neon-xhigh"
            for c in fake_state["configs"]
        )

        # Cold resume via session/load (resume=0): replayed history must be suppressed!
        await supervisor.stop("acp-agy")
        await supervisor.send("acp-agy", "RECALL", MessageMode.AUTO)
        waited = await supervisor.wait(["acp-agy"], timeout=10.0)
        assert waited["workers"]["acp-agy"]["outcome"] == "completed"

        final_history = await supervisor.history("acp-agy")
        all_texts = [
            e["payload"]["text"]
            for e in final_history["events"]
            if e["kind"] == "assistant.message"
        ]
        assert "REPLAYED_OLD_MESSAGE" not in all_texts
        assert "REPLY:FOLLOWUP" in all_texts
    finally:
        await supervisor.close()


@pytest.mark.asyncio
async def test_claude_dontask_emulation_and_compaction_and_rpc_failure(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    server = _install_fake_server(tmp_path)
    state_file = tmp_path / "claude_edge_state.json"
    monkeypatch.setenv("FAKE_ACP_STATE", str(state_file))
    monkeypatch.setenv("FAKE_ACP_PROVIDER", "claude")
    monkeypatch.setenv("FAKE_ACP_ASK_PERMISSION", "1")

    store = Store(tmp_path / "daemond.sqlite3")
    supervisor = Supervisor(store, idle_provider_lease=60.0, state_dir=tmp_path)
    await supervisor.initialize()
    try:
        await supervisor.spawn(
            name="acp-dontask",
            provider=Provider.CLAUDE,
            workspace=str(tmp_path),
            config={
                "acp_command": [sys.executable, "-u", str(server)],
                "permission_mode": "dontAsk",
                "compact_tokens": 400_000,
            },
            prompt="TRIGGER_COMPACT",
        )
        waited = await supervisor.wait(["acp-dontask"], timeout=10.0)
        assert waited["workers"]["acp-dontask"]["outcome"] == "completed"

        fake_state = json.loads(state_file.read_text(encoding="utf-8"))
        # dontAsk must have rejected permission callback and triggered /compact
        perm_calls = [
            c["params"] for c in fake_state["calls"] if c["method"] == "permission_outcome"
        ]
        assert perm_calls
        assert perm_calls[0]["outcome"]["optionId"] == "reject-once"
        prompt_texts = [
            "".join(b.get("text", "") for b in c["params"].get("prompt") or [])
            for c in fake_state["calls"]
            if c["method"] == "session/prompt"
        ]
        assert "/compact" in prompt_texts

        # RPC failure ends the turn as failed with the provider error message
        await supervisor.send("acp-dontask", "FAIL_RPC", MessageMode.AUTO)
        failed = await supervisor.wait(["acp-dontask"], timeout=10.0)
        assert failed["workers"]["acp-dontask"]["outcome"] == "failed"
        assert "upstream quota exceeded" in failed["workers"]["acp-dontask"]["message"]
    finally:
        await supervisor.close()


@pytest.mark.asyncio
async def test_cli_spawn_forwards_resolved_acp_command(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import daemond.cli as cli_module

    captured: list[dict[str, Any]] = []

    class FakeClient:
        def __init__(self, _state_dir: Path) -> None:
            pass

        async def request(self, operation: str, params: dict[str, Any]) -> dict[str, Any]:
            captured.append({"operation": operation, "params": params})
            return {"worker": {"id": "w-1"}}

    monkeypatch.setattr(cli_module, "Client", FakeClient)
    monkeypatch.setenv("DAEMOND_CLAUDE_ACP_BIN", "/opt/bin/claude-agent-acp")

    args = cli_module.parse_args(
        [
            "--state-dir",
            str(tmp_path),
            "spawn",
            "--name",
            "acp-worker",
            "--provider",
            "claude",
            "--cwd",
            str(tmp_path),
            "hello",
        ]
    )
    await cli_module._run(args)
    assert len(captured) == 1
    config = captured[0]["params"]["config"]
    assert config["acp_command"] == ["/opt/bin/claude-agent-acp"]


def test_claude_non_bypass_modes_deny_permission_escalations(tmp_path: Path) -> None:
    async def sink(_event: Any) -> None:
        return None

    for mode, expected in (
        ("bypassPermissions", "allow"),
        ("acceptEdits", "deny"),
        ("auto", "deny"),
        ("default", "deny"),
        ("dontAsk", "deny"),
        ("plan", "deny"),
    ):
        adapter = AcpAdapter(
            "w-perm",
            tmp_path,
            {},
            {"permission_mode": mode},
            sink,
            provider=Provider.CLAUDE,
        )
        assert adapter._permission_policy == expected


def test_codex_rejects_unknown_sandbox_and_fail_open_approval_combos() -> None:
    assert validated_config(
        Provider.CODEX, {"sandbox": "workspace-write", "approval_policy": "on-request"}
    ) == {"sandbox": "workspace-write", "approval_policy": "on-request"}
    with pytest.raises(ValueError, match="invalid sandbox"):
        validated_config(Provider.CODEX, {"sandbox": "readonly"})
    with pytest.raises(ValueError, match="invalid approval_policy"):
        validated_config(Provider.CODEX, {"approval_policy": "sometimes"})
    with pytest.raises(ValueError, match="requires approval_policy 'never'"):
        validated_config(
            Provider.CODEX, {"sandbox": "danger-full-access", "approval_policy": "on-request"}
        )


@pytest.mark.asyncio
async def test_acp_crash_recovery_resets_session_loaded_and_resumes_on_respawn(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    server = _install_fake_server(tmp_path)
    state_file = tmp_path / "crash_state.json"
    monkeypatch.setenv("FAKE_ACP_STATE", str(state_file))
    monkeypatch.setenv("FAKE_ACP_PROVIDER", "claude")
    monkeypatch.setenv("FAKE_ACP_RESUME", "1")

    store = Store(tmp_path / "daemond.sqlite3")
    supervisor = Supervisor(store, idle_provider_lease=60.0, state_dir=tmp_path)
    await supervisor.initialize()
    try:
        await supervisor.spawn(
            name="crash-w",
            provider=Provider.CLAUDE,
            workspace=str(tmp_path),
            config={"acp_command": [sys.executable, "-u", str(server)]},
            prompt="FIRST_SECRET",
        )
        assert (await supervisor.wait(["crash-w"], timeout=10.0))["workers"]["crash-w"][
            "outcome"
        ] == "completed"

        # Kill the underlying ACP subprocess without calling stop(), leaving adapter cached.
        worker = store.get_worker("crash-w")
        adapter = supervisor._adapters[worker.id]
        assert adapter._client is not None
        await adapter._client.close(drain_timeout=2.0)

        # Next send must reset _session_loaded, respawn, call session/resume, and recall state.
        await supervisor.send("crash-w", "RECALL", MessageMode.AUTO)
        assert (await supervisor.wait(["crash-w"], timeout=10.0))["workers"]["crash-w"][
            "outcome"
        ] == "completed"

        history = await supervisor.history("crash-w")
        texts = [
            e["payload"]["text"] for e in history["events"] if e["kind"] == "assistant.message"
        ]
        assert "REMEMBERED:FIRST_SECRET" in texts
        fake_state = json.loads(state_file.read_text(encoding="utf-8"))
        assert any(c["method"] == "session/resume" for c in fake_state["calls"])
    finally:
        await supervisor.close()


@pytest.mark.asyncio
async def test_acp_steer_refusal_queues_auto_and_preserves_running_worker_on_steer(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    server = _install_fake_server(tmp_path)
    state_file = tmp_path / "steer_refuse.json"
    monkeypatch.setenv("FAKE_ACP_STATE", str(state_file))
    monkeypatch.setenv("FAKE_ACP_PROVIDER", "claude")
    # Server does NOT advertise _session/steering despite Claude profile having live_steer=True.
    monkeypatch.setenv("FAKE_ACP_STEERING", "0")

    store = Store(tmp_path / "daemond.sqlite3")
    supervisor = Supervisor(store, idle_provider_lease=60.0, state_dir=tmp_path)
    await supervisor.initialize()
    try:
        await supervisor.spawn(
            name="no-steer",
            provider=Provider.CLAUDE,
            workspace=str(tmp_path),
            config={"acp_command": [sys.executable, "-u", str(server)]},
            prompt="SLOW:busy",
        )
        # Explicit steer must fail only the message and keep the running worker healthy.
        refused = await supervisor.send("no-steer", "try-steer", MessageMode.STEER)
        assert refused.result is DeliveryResult.FAILED
        assert store.get_worker("no-steer").state is WorkerState.RUNNING

        # Auto send must queue behind the active turn instead of launching a concurrent prompt.
        queued = await supervisor.send("no-steer", "AFTER_SLOW", MessageMode.AUTO)
        assert queued.result is DeliveryResult.QUEUED

        for _ in range(100):
            h = await supervisor.history("no-steer")
            texts = [e["payload"]["text"] for e in h["events"] if e["kind"] == "assistant.message"]
            if "REPLY:AFTER_SLOW" in texts:
                break
            await asyncio.sleep(0.05)
        else:
            pytest.fail("queued follow-up after refused steer did not complete")
    finally:
        await supervisor.close()


@pytest.mark.asyncio
async def test_acp_stop_suppresses_late_turn_completion_and_queued_relaunch(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    server = _install_fake_server(tmp_path)
    state_file = tmp_path / "stop_race.json"
    monkeypatch.setenv("FAKE_ACP_STATE", str(state_file))
    monkeypatch.setenv("FAKE_ACP_PROVIDER", "codex")
    monkeypatch.setenv("FAKE_ACP_STEERING", "1")

    store = Store(tmp_path / "daemond.sqlite3")
    supervisor = Supervisor(store, idle_provider_lease=60.0, state_dir=tmp_path)
    await supervisor.initialize()
    try:
        await supervisor.spawn(
            name="stop-race",
            provider=Provider.CODEX,
            workspace=str(tmp_path),
            config={"acp_command": [sys.executable, "-u", str(server)]},
            prompt="SLOW:stopme",
        )
        # Queue a NEXT message behind the active turn, then stop the worker.
        queued = await supervisor.send("stop-race", "DO_NOT_RUN", MessageMode.NEXT)
        assert queued.result is DeliveryResult.QUEUED

        stopped = await supervisor.stop("stop-race")
        assert stopped.state is WorkerState.STOPPED
        await asyncio.sleep(0.2)
        # Worker must stay STOPPED and queued message must not have been relaunched.
        assert store.get_worker("stop-race").state is WorkerState.STOPPED
        assert store.get_message(queued.id).state.value == "queued"
    finally:
        await supervisor.close()


@pytest.mark.asyncio
async def test_acp_steer_timeout_is_ambiguous_and_interrupt_timeout_resets_before_next_turn(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import daemond.providers.acp as acp_module

    server = _install_fake_server(tmp_path)
    state_file = tmp_path / "ambig_state.json"
    monkeypatch.setenv("FAKE_ACP_STATE", str(state_file))
    monkeypatch.setenv("FAKE_ACP_PROVIDER", "codex")
    monkeypatch.setenv("FAKE_ACP_STEERING", "1")

    store = Store(tmp_path / "daemond.sqlite3")
    supervisor = Supervisor(store, idle_provider_lease=60.0, state_dir=tmp_path)
    await supervisor.initialize()
    try:
        # 1. Explicit None sandbox/approval_policy must not break adapter construction.
        await supervisor.spawn(
            name="ambig-w",
            provider=Provider.CODEX,
            workspace=str(tmp_path),
            config={
                "acp_command": [sys.executable, "-u", str(server)],
                "sandbox": None,
                "approval_policy": None,
                "interrupt_timeout": 0.05,
            },
            prompt="SLOW:first",
        )
        worker = store.get_worker("ambig-w")
        adapter = supervisor._adapters[worker.id]
        assert adapter._client is not None

        # Simulate a post-write timeout on _session/steering -> must mark AMBIGUOUS, not QUEUED.
        orig_request = adapter._client.request

        async def timeout_steer(
            method: str, params: dict[str, Any], *, timeout: float | None = None
        ):
            if method == acp_module.STEER_METHOD:
                raise TimeoutError("steer ack timed out")
            return await orig_request(method, params, timeout=timeout)

        monkeypatch.setattr(adapter._client, "request", timeout_steer)
        msg = await supervisor.send("ambig-w", "maybe-delivered", MessageMode.AUTO)
        assert msg.result is DeliveryResult.AMBIGUOUS

        # 2. Simulate an interrupt timeout leaving _turn_task alive -> next start() stops & resumes.
        await supervisor.send("ambig-w", "SLOW:hung", MessageMode.AUTO)
        worker = store.get_worker("ambig-w")
        adapter = supervisor._adapters[worker.id]
        assert adapter._client is not None
        monkeypatch.setattr(adapter._client, "notify", lambda *_a, **_kw: asyncio.sleep(0))
        failed_int = await supervisor.send("ambig-w", "replace", MessageMode.INTERRUPT)
        assert failed_int.result is DeliveryResult.FAILED
        assert adapter._turn_task is not None
        assert not adapter._turn_task.done()

        # Immediate next send must tear down the hung turn/client cleanly and resume.
        resumed = await supervisor.send("ambig-w", "CLEAN_NEXT", MessageMode.AUTO)
        assert resumed.result is DeliveryResult.NEW_TURN
        waited = await supervisor.wait(["ambig-w"], timeout=10.0)
        assert waited["workers"]["ambig-w"]["outcome"] == "completed"
        history = await supervisor.history("ambig-w")
        texts = [
            e["payload"]["text"] for e in history["events"] if e["kind"] == "assistant.message"
        ]
        assert "REPLY:CLEAN_NEXT" in texts
    finally:
        await supervisor.close()


def test_record_capabilities_ignores_null_and_false_session_capabilities(tmp_path: Path) -> None:
    async def sink(_event: Any) -> None:
        return None

    adapter = AcpAdapter("w-cap", tmp_path, {}, {}, sink, provider=Provider.CLAUDE)
    adapter._record_capabilities(
        {
            "agentCapabilities": {
                "loadSession": True,
                "sessionCapabilities": {"resume": None, "close": False},
            }
        }
    )
    assert adapter._supports_load is True
    assert adapter._supports_resume is False
    assert adapter._supports_close is False


@pytest.mark.asyncio
async def test_steer_on_dead_client_fails_without_spawning_new_process(tmp_path: Path) -> None:
    async def sink(_event: Any) -> None:
        return None

    adapter = AcpAdapter(
        "w-dead-steer",
        tmp_path,
        {"provider_session_id": "s-1", "active_turn_id": "t-1"},
        {"acp_command": ["/nonexistent/acp"]},
        sink,
        provider=Provider.CLAUDE,
    )
    with pytest.raises(ProviderError, match="no live ACP client") as exc_info:
        await adapter.steer("hello")
    assert exc_info.value.ambiguous is False
    assert adapter._client is None


def test_validated_config_validates_system_prompt() -> None:
    for provider in (Provider.CLAUDE, Provider.CODEX, Provider.AGY):
        assert validated_config(provider, {"system_prompt": "  Keep concise.\n"}) == {
            "system_prompt": "  Keep concise.\n"
        }
        for bad in ("", "   \n\t", None, 42, ["text"], "hello\0world"):
            with pytest.raises(ValueError, match="system_prompt"):
                validated_config(provider, {"system_prompt": bad})


@pytest.mark.asyncio
@pytest.mark.parametrize("provider", [Provider.CLAUDE, Provider.CODEX, Provider.AGY])
@pytest.mark.parametrize("resume_method", ["session/resume", "session/load"])
async def test_acp_system_prompt_wire_payload_across_new_resume_load_and_daemon_restart(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    provider: Provider,
    resume_method: str,
) -> None:
    server = _install_fake_server(tmp_path)
    state_file = tmp_path / f"sp_{provider.value}_{resume_method.replace('/', '_')}.json"
    monkeypatch.setenv("FAKE_ACP_STATE", str(state_file))
    monkeypatch.setenv("FAKE_ACP_PROVIDER", provider.value)
    monkeypatch.setenv("FAKE_ACP_RESUME", "1" if resume_method == "session/resume" else "0")
    monkeypatch.setenv("FAKE_ACP_LOAD", "1")
    monkeypatch.setenv("FAKE_ACP_SYSTEM_PROMPT", "1")

    prompt_text = f"  You are the {provider.value} verifier.\nNever mutate files.\n"
    expected_extra = (
        {"_meta": {"antigravity": {"systemPrompt": {"append": prompt_text}}}}
        if provider is Provider.AGY
        else {
            "systemPrompt": {
                "mode": "append",
                "content": [{"type": "text", "text": prompt_text}],
            }
        }
    )

    db_path = tmp_path / f"daemond_{provider.value}_{resume_method.replace('/', '_')}.sqlite3"
    store = Store(db_path)
    supervisor = Supervisor(store, idle_provider_lease=60.0, state_dir=tmp_path)
    await supervisor.initialize()
    try:
        spawned = await supervisor.spawn(
            name=f"sp-{provider.value}",
            provider=provider,
            workspace=str(tmp_path),
            config={
                "acp_command": [sys.executable, "-u", str(server)],
                "system_prompt": prompt_text,
            },
            prompt="FIRST",
        )
        # Spawn, status list, single-worker status, and history never leak prompt text.
        assert "system_prompt" not in spawned["worker"]["config"]
        assert spawned["worker"]["has_system_prompt"] is True
        assert spawned["worker"]["system_prompt_chars"] == len(prompt_text)
        assert prompt_text not in json.dumps(spawned)

        waited = await supervisor.wait([f"sp-{provider.value}"], timeout=10.0)
        assert waited["workers"][f"sp-{provider.value}"]["outcome"] == "completed"

        listing = await supervisor.status()
        assert listing["workers"][0]["has_system_prompt"] is True
        assert listing["workers"][0]["system_prompt_chars"] == len(prompt_text)
        assert prompt_text not in json.dumps(listing)

        named = await supervisor.status(f"sp-{provider.value}")
        assert "system_prompt" not in named["worker"]["config"]
        assert named["worker"]["has_system_prompt"] is True
        assert named["worker"]["system_prompt_chars"] == len(prompt_text)
        assert prompt_text not in json.dumps(named)

        history = await supervisor.history(f"sp-{provider.value}")
        assert "system_prompt" not in history["worker"]["config"]
        assert history["worker"]["has_system_prompt"] is True
        assert history["worker"]["system_prompt_chars"] == len(prompt_text)
        assert prompt_text not in json.dumps(history)

        # Cold resume after stop
        await supervisor.stop(f"sp-{provider.value}")
        await supervisor.send(f"sp-{provider.value}", "SECOND", MessageMode.AUTO)
        waited2 = await supervisor.wait([f"sp-{provider.value}"], timeout=10.0)
        assert waited2["workers"][f"sp-{provider.value}"]["outcome"] == "completed"
    finally:
        await supervisor.close()

    # Simulate daemon restart: reopen SQLite with a fresh Supervisor and send again
    store2 = Store(db_path)
    assert store2.get_worker(f"sp-{provider.value}").config["system_prompt"] == prompt_text
    supervisor2 = Supervisor(store2, idle_provider_lease=60.0, state_dir=tmp_path)
    await supervisor2.initialize()
    try:
        await supervisor2.send(f"sp-{provider.value}", "THIRD", MessageMode.AUTO)
        waited3 = await supervisor2.wait([f"sp-{provider.value}"], timeout=10.0)
        assert waited3["workers"][f"sp-{provider.value}"]["outcome"] == "completed"
    finally:
        await supervisor2.close()

    fake_state = json.loads(state_file.read_text(encoding="utf-8"))
    new_calls = [c["params"] for c in fake_state["calls"] if c["method"] == "session/new"]
    reopen_calls = [c["params"] for c in fake_state["calls"] if c["method"] == resume_method]
    assert len(new_calls) == 1
    assert len(reopen_calls) == 2
    for call_params in [*new_calls, *reopen_calls]:
        for key, value in expected_extra.items():
            assert call_params[key] == value
        if provider is Provider.AGY:
            assert "systemPrompt" not in call_params
        else:
            assert "_meta" not in call_params


@pytest.mark.asyncio
@pytest.mark.parametrize("provider", [Provider.CLAUDE, Provider.CODEX, Provider.AGY])
async def test_acp_omits_system_prompt_when_unset_and_gates_missing_capability(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, provider: Provider
) -> None:
    server = _install_fake_server(tmp_path)
    state_file = tmp_path / f"cap_{provider.value}.json"
    monkeypatch.setenv("FAKE_ACP_STATE", str(state_file))
    monkeypatch.setenv("FAKE_ACP_PROVIDER", provider.value)
    monkeypatch.setenv("FAKE_ACP_SYSTEM_PROMPT", "0")

    store = Store(tmp_path / f"cap_{provider.value}.sqlite3")
    supervisor = Supervisor(store, idle_provider_lease=60.0, state_dir=tmp_path)
    await supervisor.initialize()
    try:
        # Without system_prompt, a server lacking the capability still works and omits the fields.
        await supervisor.spawn(
            name="plain",
            provider=provider,
            workspace=str(tmp_path),
            config={"acp_command": [sys.executable, "-u", str(server)]},
            prompt="OK",
        )
        assert (await supervisor.wait(["plain"], timeout=10.0))["workers"]["plain"][
            "outcome"
        ] == "completed"

        # With system_prompt, missing capability fails closed before session/new.
        spawned = await supervisor.spawn(
            name="gated",
            provider=provider,
            workspace=str(tmp_path),
            config={
                "acp_command": [sys.executable, "-u", str(server)],
                "system_prompt": "Must not be silently dropped.",
            },
            prompt="FAIL",
        )
        assert spawned["message"]["result"] == DeliveryResult.FAILED
        assert "systemPrompt" in spawned["message"]["error"]["message"]
    finally:
        await supervisor.close()

    fake_state = json.loads(state_file.read_text(encoding="utf-8"))
    new_calls = [c["params"] for c in fake_state["calls"] if c["method"] == "session/new"]
    assert len(new_calls) == 1
    assert "systemPrompt" not in new_calls[0]
    assert "_meta" not in new_calls[0]


@pytest.mark.asyncio
async def test_acp_reopen_after_config_failure_resends_identical_system_prompt(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    server = _install_fake_server(tmp_path)
    state_file = tmp_path / "reopen_after_cfg_fail.json"
    monkeypatch.setenv("FAKE_ACP_STATE", str(state_file))
    monkeypatch.setenv("FAKE_ACP_PROVIDER", "claude")
    monkeypatch.setenv("FAKE_ACP_RESUME", "1")
    monkeypatch.setenv("FAKE_ACP_SYSTEM_PROMPT", "1")
    monkeypatch.setenv("FAKE_ACP_FAIL_FIRST_CONFIG", "1")

    store = Store(tmp_path / "reopen.sqlite3")
    supervisor = Supervisor(store, idle_provider_lease=60.0, state_dir=tmp_path)
    await supervisor.initialize()
    try:
        first = await supervisor.spawn(
            name="retry-cfg",
            provider=Provider.CLAUDE,
            workspace=str(tmp_path),
            config={
                "acp_command": [sys.executable, "-u", str(server)],
                "model": "sonnet",
                "system_prompt": "Exact prompt text",
            },
            prompt="FIRST",
        )
        assert first["message"]["result"] == DeliveryResult.FAILED

        second = await supervisor.send("retry-cfg", "SECOND", MessageMode.AUTO)
        assert second.result is DeliveryResult.NEW_TURN
        waited = await supervisor.wait(["retry-cfg"], timeout=10.0)
        assert waited["workers"]["retry-cfg"]["outcome"] == "completed"
    finally:
        await supervisor.close()

    fake_state = json.loads(state_file.read_text(encoding="utf-8"))
    expected = {"mode": "append", "content": [{"type": "text", "text": "Exact prompt text"}]}
    new_calls = [c["params"] for c in fake_state["calls"] if c["method"] == "session/new"]
    resume_calls = [c["params"] for c in fake_state["calls"] if c["method"] == "session/resume"]
    assert len(new_calls) == 1
    assert new_calls[0]["systemPrompt"] == expected
    assert len(resume_calls) == 1
    assert resume_calls[0]["systemPrompt"] == expected


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("provider", "src_model", "override_model", "effort"),
    [
        (Provider.CLAUDE, "sonnet", "haiku", "high"),
        (Provider.CODEX, "gpt-6.3-astra", "gpt-6-luna", "low"),
        (Provider.AGY, "gemini-4-carbon", "gemini-4-neon", "low"),
    ],
)
async def test_acp_fork_inherits_config_applies_model_and_cold_resumes(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    provider: Provider,
    src_model: str,
    override_model: str,
    effort: str,
) -> None:
    server = _install_fake_server(tmp_path)
    state_file = tmp_path / f"fork_{provider.value}.json"
    monkeypatch.setenv("FAKE_ACP_STATE", str(state_file))
    monkeypatch.setenv("FAKE_ACP_PROVIDER", provider.value)
    monkeypatch.setenv("FAKE_ACP_RESUME", "1")
    monkeypatch.setenv("FAKE_ACP_FORK", "1")
    monkeypatch.setenv("FAKE_ACP_SYSTEM_PROMPT", "1")

    ws1 = tmp_path / "ws1"
    ws2 = tmp_path / "ws2"
    ws1.mkdir()
    ws2.mkdir()
    prompt_secret = f"SECRET_SYS_{provider.value}"

    store = Store(tmp_path / f"fork_{provider.value}.sqlite3")
    supervisor = Supervisor(store, idle_provider_lease=60.0, state_dir=tmp_path)
    await supervisor.initialize()
    try:
        await supervisor.spawn(
            name="src",
            provider=provider,
            workspace=str(ws1),
            config={
                "acp_command": [sys.executable, "-u", str(server)],
                "model": src_model,
                "reasoning_effort": effort,
                "system_prompt": prompt_secret,
            },
            prompt="ORIGIN_SECRET",
            attribution_tag="src-tag",
        )
        assert (await supervisor.wait(["src"], timeout=10.0))["workers"]["src"][
            "outcome"
        ] == "completed"
        src_worker = store.get_worker("src")
        assert src_worker.context_tokens == 1200
        assert src_worker.context_window == 1_000_000

        # 1. Fork inheriting config (no overrides, no prompt)
        forked = await supervisor.fork(source="src", name="child-inherit")
        assert forked["forked_from"] == {
            "worker_id": src_worker.id,
            "name": "src",
            "provider_session_id": src_worker.provider_session_id,
        }
        assert forked["worker"]["provider"] == provider.value
        assert forked["worker"]["workspace"] == str(ws1.resolve())
        assert forked["worker"]["config"]["model"] == src_model
        assert forked["worker"]["reasoning_effort"] == effort
        assert forked["worker"]["has_system_prompt"] is True
        assert forked["worker"]["system_prompt_chars"] == len(prompt_secret)
        assert prompt_secret not in json.dumps(forked)
        assert forked["worker"]["attribution_tag"] is None
        assert forked["worker"]["context_tokens"] == 1200
        assert forked["worker"]["context_window"] == 1_000_000
        assert forked["worker"]["provider_session_id"] != src_worker.provider_session_id

        # Cold resume forked worker and verify source history + inherited systemPrompt
        await supervisor.stop("child-inherit")
        await supervisor.send("child-inherit", "RECALL", MessageMode.AUTO)
        assert (await supervisor.wait(["child-inherit"], timeout=10.0))["workers"]["child-inherit"][
            "outcome"
        ] == "completed"
        h = await supervisor.history("child-inherit")
        texts = [e["payload"]["text"] for e in h["events"] if e["kind"] == "assistant.message"]
        assert "REMEMBERED:ORIGIN_SECRET" in texts

        # Verify inherited system_prompt was omitted from session/fork but sent on cold resume
        fake_state = json.loads(state_file.read_text(encoding="utf-8"))
        fork_calls = [c["params"] for c in fake_state["calls"] if c["method"] == "session/fork"]
        assert len(fork_calls) == 1
        assert "systemPrompt" not in fork_calls[0]
        assert "_meta" not in fork_calls[0]
        # Verify source model was applied on the fork session
        fork_sid = forked["worker"]["provider_session_id"]
        assert any(
            c["method"] == "session/set_config_option"
            and c["params"].get("sessionId") == fork_sid
            and c["params"].get("configId") == "model"
            and c["params"].get("value") == src_model
            for c in fake_state["configs"]
        )
        # Verify cold resume sent the inherited system_prompt
        resume_calls = [
            c["params"]
            for c in fake_state["calls"]
            if c["method"] == "session/resume" and c["params"].get("sessionId") == fork_sid
        ]
        assert len(resume_calls) == 1
        if provider is Provider.AGY:
            assert (
                resume_calls[0]["_meta"]["antigravity"]["systemPrompt"]["append"] == prompt_secret
            )
        else:
            assert resume_calls[0]["systemPrompt"]["content"][0]["text"] == prompt_secret

        # 2. Fork with cwd + model override + initial prompt + arm
        arm_marker = tmp_path / f"fork_arm_{provider.value}.txt"
        arm_script = tmp_path / f"fork_arm_{provider.value}.py"
        arm_script.write_text(
            f"import os; open({str(arm_marker)!r}, 'w').write(os.environ['DAEMOND_OUTCOME'])\n",
            encoding="utf-8",
        )
        extra_overrides: dict[str, Any] = {"model": override_model}
        if provider is Provider.AGY:
            extra_overrides["system_prompt"] = "AGY_FORK_ADDON"
        forked2 = await supervisor.fork(
            source="src",
            name="child-override",
            workspace=str(ws2),
            config_overrides=extra_overrides,
            prompt="RECALL",
            attribution_tag="child-tag",
            arm={"argv": [sys.executable, str(arm_script)], "cwd": str(ws2), "deadline": 30.0},
        )
        assert forked2["worker"]["workspace"] == str(ws2.resolve())
        assert forked2["worker"]["config"]["model"] == override_model
        assert forked2["worker"]["attribution_tag"] == "child-tag"
        assert forked2["message"]["result"] == DeliveryResult.NEW_TURN
        assert "AGY_FORK_ADDON" not in json.dumps(forked2)
        assert (await supervisor.wait(["child-override"], timeout=10.0))["workers"][
            "child-override"
        ]["outcome"] == "completed"
        for _ in range(40):
            if arm_marker.exists():
                break
            await asyncio.sleep(0.05)
        assert arm_marker.read_text(encoding="utf-8") == "completed"

        # Verify model override was applied on the second fork and Agy sent system_prompt on fork
        fake_state2 = json.loads(state_file.read_text(encoding="utf-8"))
        fork_calls2 = [c["params"] for c in fake_state2["calls"] if c["method"] == "session/fork"]
        assert fork_calls2[-1]["cwd"] == str(ws2.resolve())
        if provider is Provider.AGY:
            assert (
                fork_calls2[-1]["_meta"]["antigravity"]["systemPrompt"]["append"]
                == "AGY_FORK_ADDON"
            )
    finally:
        await supervisor.close()


@pytest.mark.asyncio
async def test_acp_fork_refusals_cleanup_and_crash_marker(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    server = _install_fake_server(tmp_path)
    state_file = tmp_path / "fork_refuse.json"
    monkeypatch.setenv("FAKE_ACP_STATE", str(state_file))
    monkeypatch.setenv("FAKE_ACP_PROVIDER", "claude")
    monkeypatch.setenv("FAKE_ACP_FORK", "0")

    store = Store(tmp_path / "fork_refuse.sqlite3")
    supervisor = Supervisor(store, idle_provider_lease=60.0, state_dir=tmp_path)
    await supervisor.initialize()
    try:
        # Unprompted source (no provider_session_id) -> refused
        await supervisor.spawn(
            name="unprompted",
            provider=Provider.CLAUDE,
            workspace=str(tmp_path),
            config={"acp_command": [sys.executable, "-u", str(server)]},
        )
        with pytest.raises(ValueError, match="no provider session"):
            await supervisor.fork(source="unprompted", name="from-unprompted")
        assert [w.name for w in store.list_workers()] == ["unprompted"]

        # Seed a real source
        await supervisor.spawn(
            name="src",
            provider=Provider.CLAUDE,
            workspace=str(tmp_path),
            config={"acp_command": [sys.executable, "-u", str(server)]},
            prompt="SEED",
        )
        assert (await supervisor.wait(["src"], timeout=10.0))["workers"]["src"][
            "outcome"
        ] == "completed"

        # Claude & Codex reject --system-prompt override on fork before creating a row
        with pytest.raises(ValueError, match="fixed by the source session"):
            await supervisor.fork(
                source="src",
                name="sp-override",
                config_overrides={"system_prompt": "New prompt"},
            )
        assert "sp-override" not in {w.name for w in store.list_workers()}

        await supervisor.spawn(
            name="codex-src",
            provider=Provider.CODEX,
            workspace=str(tmp_path),
            config={"acp_command": [sys.executable, "-u", str(server)]},
        )
        with pytest.raises(ValueError, match="fixed by the source session"):
            await supervisor.fork(
                source="codex-src",
                name="codex-sp-override",
                config_overrides={"system_prompt": "New prompt"},
            )

        # Missing fork capability -> fails closed, deletes row, name can be reused
        with pytest.raises(ProviderError, match="session/fork"):
            await supervisor.fork(source="src", name="retry-name")
        assert "retry-name" not in {w.name for w in store.list_workers()}

        # Enable fork, fail config with invalid-model -> cleans up row so retry-name works next
        monkeypatch.setenv("FAKE_ACP_FORK", "1")
        # Adapter returning the source sessionId must fail before config/close/prompt or keeping row
        monkeypatch.setenv("FAKE_ACP_FORK_RETURN_SOURCE", "1")
        calls_before_dup = len(json.loads(state_file.read_text(encoding="utf-8"))["calls"])
        with pytest.raises(ProviderError, match="source sessionId"):
            await supervisor.fork(
                source="src",
                name="retry-name",
                config_overrides={"model": "haiku"},
                prompt="MUST_NOT_DELIVER",
            )
        assert "retry-name" not in {w.name for w in store.list_workers()}
        dup_calls = json.loads(state_file.read_text(encoding="utf-8"))["calls"][calls_before_dup:]
        dup_methods = [c["method"] for c in dup_calls]
        assert "session/fork" in dup_methods
        assert "session/set_config_option" not in dup_methods
        assert "session/set_model" not in dup_methods
        assert "session/set_mode" not in dup_methods
        assert "session/prompt" not in dup_methods
        assert "session/close" not in dup_methods
        monkeypatch.setenv("FAKE_ACP_FORK_RETURN_SOURCE", "0")

        with pytest.raises(ProviderError, match="invalid-model"):
            await supervisor.fork(
                source="src",
                name="retry-name",
                config_overrides={"model": "invalid-model"},
            )
        assert "retry-name" not in {w.name for w in store.list_workers()}

        # Same name now succeeds!
        ok = await supervisor.fork(source="src", name="retry-name")
        assert ok["worker"]["name"] == "retry-name"

        # Forking a running source is refused
        await supervisor.send("src", "SLOW:busy", MessageMode.AUTO)
        with pytest.raises(ValueError, match="while it is running"):
            await supervisor.fork(source="src", name="while-busy")
        assert "while-busy" not in {w.name for w in store.list_workers()}
        await supervisor.stop("src")

        # Crash marker: worker row created by fork with no session_id refuses session/new
        half = store.create_worker(
            name="half-fork",
            provider=Provider.CLAUDE,
            workspace=str(tmp_path),
            config={"acp_command": [sys.executable, "-u", str(server)]},
            provider_identity={"fork_source_session_id": "claude-sess-001"},
        )
        before_new = sum(
            1
            for c in json.loads(state_file.read_text(encoding="utf-8"))["calls"]
            if c["method"] == "session/new"
        )
        msg = await supervisor.send(half.id, "HELLO", MessageMode.AUTO)
        assert msg.result is DeliveryResult.FAILED
        assert "fork" in (msg.error or {}).get("message", "").lower()
        after_new = sum(
            1
            for c in json.loads(state_file.read_text(encoding="utf-8"))["calls"]
            if c["method"] == "session/new"
        )
        assert after_new == before_new
    finally:
        await supervisor.close()


@pytest.mark.asyncio
async def test_acp_fork_source_lock_serializes_racing_send(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    server = _install_fake_server(tmp_path)
    state_file = tmp_path / "fork_race.json"
    monkeypatch.setenv("FAKE_ACP_STATE", str(state_file))
    monkeypatch.setenv("FAKE_ACP_PROVIDER", "codex")
    monkeypatch.setenv("FAKE_ACP_FORK", "1")
    monkeypatch.setenv("FAKE_ACP_FORK_DELAY", "0.25")

    store = Store(tmp_path / "fork_race.sqlite3")
    supervisor = Supervisor(store, idle_provider_lease=60.0, state_dir=tmp_path)
    await supervisor.initialize()
    try:
        await supervisor.spawn(
            name="src",
            provider=Provider.CODEX,
            workspace=str(tmp_path),
            config={"acp_command": [sys.executable, "-u", str(server)]},
            prompt="FIRST",
        )
        assert (await supervisor.wait(["src"], timeout=10.0))["workers"]["src"][
            "outcome"
        ] == "completed"

        fork_task = asyncio.create_task(supervisor.fork(source="src", name="forked"))
        await asyncio.sleep(0.05)
        send_task = asyncio.create_task(supervisor.send("src", "AFTER_FORK", MessageMode.AUTO))

        fork_res, send_res = await asyncio.gather(fork_task, send_task)
        assert fork_res["worker"]["name"] == "forked"
        assert send_res.result is DeliveryResult.NEW_TURN
        assert (await supervisor.wait(["src"], timeout=10.0))["workers"]["src"][
            "outcome"
        ] == "completed"

        # Verify session/fork completed before the racing prompt was sent to src
        fake_state = json.loads(state_file.read_text(encoding="utf-8"))
        methods = [
            (c["method"], c["params"].get("sessionId"), c["params"].get("prompt"))
            for c in fake_state["calls"]
            if c["method"] in ("session/fork", "session/prompt")
        ]
        fork_idx = next(i for i, m in enumerate(methods) if m[0] == "session/fork")
        after_idx = next(
            i
            for i, m in enumerate(methods)
            if m[0] == "session/prompt" and m[2] and m[2][0].get("text") == "AFTER_FORK"
        )
        assert fork_idx < after_idx
    finally:
        await supervisor.close()


@pytest.mark.asyncio
async def test_acp_set_model_validation_rollback_stopped_preservation_and_effort_errors(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    server = _install_fake_server(tmp_path)
    state_file = tmp_path / "set_model.json"
    monkeypatch.setenv("FAKE_ACP_STATE", str(state_file))
    monkeypatch.setenv("FAKE_ACP_PROVIDER", "codex")
    monkeypatch.setenv("FAKE_ACP_RESUME", "1")

    store = Store(tmp_path / "set_model.sqlite3")
    supervisor = Supervisor(store, idle_provider_lease=60.0, state_dir=tmp_path)
    await supervisor.initialize()
    try:
        # 1. Unprompted worker: updates config without opening session, applied=False
        await supervisor.spawn(
            name="fresh",
            provider=Provider.CODEX,
            workspace=str(tmp_path),
            config={
                "acp_command": [sys.executable, "-u", str(server)],
                "model": "gpt-6.3-astra",
                "reasoning_effort": "high",
            },
        )
        res_unprompted = await supervisor.set_model("fresh", model="gpt-6-luna")
        assert res_unprompted["applied"] is False
        assert res_unprompted["previous"] == {
            "model": "gpt-6.3-astra",
            "reasoning_effort": "high",
        }
        assert res_unprompted["worker"]["config"]["model"] == "gpt-6-luna"
        assert res_unprompted["worker"]["reasoning_effort"] == "high"
        assert store.get_worker("fresh").provider_session_id is None
        assert not state_file.exists()

        # 2. Prompted worker: set-model succeeds, nulls context_window, preserves effort
        await supervisor.send("fresh", "SEED_MODEL", MessageMode.AUTO)
        assert (await supervisor.wait(["fresh"], timeout=10.0))["workers"]["fresh"][
            "outcome"
        ] == "completed"
        assert store.get_worker("fresh").context_tokens == 1200
        assert store.get_worker("fresh").context_window == 1_000_000

        # Invalid model fails with option+value in message (even when codex says Invalid params)
        with pytest.raises(ProviderError, match=r"model='invalid-model'"):
            await supervisor.set_model("fresh", model="invalid-model")
        unchanged = store.get_worker("fresh")
        assert unchanged.config["model"] == "gpt-6-luna"
        assert unchanged.config["reasoning_effort"] == "high"
        assert unchanged.state is WorkerState.IDLE
        assert unchanged.context_window == 1_000_000

        # Invalid effort for provider fails before I/O, leaving config unchanged
        with pytest.raises(ValueError, match="invalid reasoning_effort"):
            await supervisor.set_model("fresh", model="gpt-6.3-astra", reasoning_effort="max")
        assert store.get_worker("fresh").config["model"] == "gpt-6-luna"

        # Valid live set-model on STOPPED worker keeps it STOPPED and cold-resumes with new model
        await supervisor.stop("fresh")
        assert store.get_worker("fresh").state is WorkerState.STOPPED
        switched = await supervisor.set_model(
            "fresh", model="gpt-6.3-astra", reasoning_effort="xhigh"
        )
        assert switched["applied"] is True
        assert switched["previous"] == {"model": "gpt-6-luna", "reasoning_effort": "high"}
        assert switched["worker"]["state"] == WorkerState.STOPPED
        assert switched["worker"]["config"]["model"] == "gpt-6.3-astra"
        assert switched["worker"]["reasoning_effort"] == "xhigh"
        assert switched["worker"]["context_window"] is None
        assert switched["worker"]["context_tokens"] == 1200

        # Cold resume uses the newly persisted model
        await supervisor.send("fresh", "RECALL", MessageMode.AUTO)
        assert (await supervisor.wait(["fresh"], timeout=10.0))["workers"]["fresh"][
            "outcome"
        ] == "completed"
        h = await supervisor.history("fresh")
        texts = [e["payload"]["text"] for e in h["events"] if e["kind"] == "assistant.message"]
        assert "REMEMBERED:SEED_MODEL" in texts

        # Running worker refuses set-model
        await supervisor.send("fresh", "SLOW:midturn", MessageMode.AUTO)
        with pytest.raises(ValueError, match="while it is running"):
            await supervisor.set_model("fresh", model="gpt-6-luna")
        await supervisor.stop("fresh")

        # 3. Claude model with no effort option refuses explicit reasoning_effort
        monkeypatch.setenv("FAKE_ACP_PROVIDER", "claude")
        await supervisor.spawn(
            name="claude-w",
            provider=Provider.CLAUDE,
            workspace=str(tmp_path),
            config={
                "acp_command": [sys.executable, "-u", str(server)],
                "model": "sonnet",
                "reasoning_effort": "high",
            },
            prompt="HI",
        )
        assert (await supervisor.wait(["claude-w"], timeout=10.0))["workers"]["claude-w"][
            "outcome"
        ] == "completed"
        with pytest.raises(ProviderError, match="does not advertise an effort option"):
            await supervisor.set_model("claude-w", model="claude-haiku-no-effort")
        assert store.get_worker("claude-w").config["model"] == "sonnet"
        assert store.get_worker("claude-w").config["reasoning_effort"] == "high"

        # 4. Agy composite model sends effort unconditionally and rejects unsupported effort
        monkeypatch.setenv("FAKE_ACP_PROVIDER", "agy")
        await supervisor.spawn(
            name="agy-w",
            provider=Provider.AGY,
            workspace=str(tmp_path),
            config={
                "acp_command": [sys.executable, "-u", str(server)],
                "model": "gemini-4-neon-high",
                "reasoning_effort": "high",
            },
            prompt="HI",
        )
        assert (await supervisor.wait(["agy-w"], timeout=10.0))["workers"]["agy-w"][
            "outcome"
        ] == "completed"
        # Even though fake agy's initial configOptions already had thought_level="high",
        # session/set_model must force sending thought_level unconditionally.
        fake_state = json.loads(state_file.read_text(encoding="utf-8"))
        assert any(
            c["method"] == "session/set_config_option"
            and c["params"].get("configId") == "thought_level"
            and c["params"].get("value") == "high"
            for c in fake_state["configs"]
        )
        # Switching to gemini-4-carbon with xhigh effort fails atomically
        with pytest.raises(ProviderError, match="thought_level='xhigh'"):
            await supervisor.set_model("agy-w", model="gemini-4-carbon", reasoning_effort="xhigh")
        assert store.get_worker("agy-w").config["model"] == "gemini-4-neon-high"
        assert store.get_worker("agy-w").config["reasoning_effort"] == "high"
    finally:
        await supervisor.close()


@pytest.mark.asyncio
async def test_acp_context_tokens_latest_wins_compaction_updates_and_load_replay_dropped(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    server = _install_fake_server(tmp_path)
    state_file = tmp_path / "ctx_state.json"
    monkeypatch.setenv("FAKE_ACP_STATE", str(state_file))
    monkeypatch.setenv("FAKE_ACP_PROVIDER", "claude")
    monkeypatch.setenv("FAKE_ACP_COMPACT_USAGE", "1")
    monkeypatch.setenv("FAKE_ACP_RESUME", "0")
    monkeypatch.setenv("FAKE_ACP_LOAD", "1")

    store = Store(tmp_path / "ctx.sqlite3")
    supervisor = Supervisor(store, idle_provider_lease=60.0, state_dir=tmp_path)
    await supervisor.initialize()
    try:
        # 1. Latest usage_update wins (12500 / 1000000), ignoring prompt usage.totalTokens (99999)
        await supervisor.spawn(
            name="ctx-w",
            provider=Provider.CLAUDE,
            workspace=str(tmp_path),
            config={
                "acp_command": [sys.executable, "-u", str(server)],
                "compact_tokens": 400_000,
            },
            prompt="MULTI_USAGE",
        )
        assert (await supervisor.wait(["ctx-w"], timeout=10.0))["workers"]["ctx-w"][
            "outcome"
        ] == "completed"
        listing = await supervisor.status()
        assert listing["workers"][0]["context_tokens"] == 12500
        assert listing["workers"][0]["context_window"] == 1_000_000
        single = await supervisor.status("ctx-w")
        assert single["worker"]["context_tokens"] == 12500
        assert single["worker"]["context_window"] == 1_000_000

        # 2. Compaction emits post-compact usage_update (18000) which updates status (not 500000)
        await supervisor.send("ctx-w", "TRIGGER_COMPACT", MessageMode.AUTO)
        assert (await supervisor.wait(["ctx-w"], timeout=10.0))["workers"]["ctx-w"][
            "outcome"
        ] == "completed"
        after_compact = await supervisor.status("ctx-w")
        assert after_compact["worker"]["context_tokens"] == 18000
        assert after_compact["worker"]["context_window"] == 1_000_000

        # 3. Cold resume via session/load drops replayed usage_update (999999)
        await supervisor.stop("ctx-w")
        # Open session directly via adapter.open_session to test load replay without a new turn
        worker = store.get_worker("ctx-w")
        adapter = supervisor._adapter_for(worker)
        await adapter.open_session()
        after_load = await supervisor.status("ctx-w")
        assert after_load["worker"]["context_tokens"] == 18000
        assert after_load["worker"]["context_window"] == 1_000_000
    finally:
        await supervisor.close()


def test_validated_config_validates_bare() -> None:
    for provider in (Provider.CLAUDE, Provider.CODEX, Provider.AGY):
        assert validated_config(provider, {"bare": True}) == {"bare": True}
        assert validated_config(provider, {"bare": False}) == {"bare": False}
        for bad in ("yes", 1, None, []):
            with pytest.raises(ValueError, match="bare must be a boolean"):
                validated_config(provider, {"bare": bad})


def test_bare_codex_home_and_agy_dir_isolation(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from daemond.providers.acp import (
        BARE_CODEX_CONFIG_TOML,
        build_acp_environment,
        find_acp_command,
    )

    fake_home = tmp_path / "home"
    (fake_home / ".codex").mkdir(parents=True)
    real_codex_auth = fake_home / ".codex" / "auth.json"
    real_codex_auth.write_text('{"token":"codex"}', encoding="utf-8")
    (fake_home / ".gemini" / "antigravity-cli").mkdir(parents=True)
    real_agy_auth = fake_home / ".gemini" / "antigravity-cli" / "antigravity-oauth-token"
    real_agy_auth.write_text('{"token":"agy"}', encoding="utf-8")

    bare_root = tmp_path / "bare"
    source_env = {
        "HOME": str(fake_home),
        "PATH": os.environ.get("PATH", ""),
        "DAEMOND_BARE_ROOT": str(bare_root),
    }

    # Codex bare environment sets durable CODEX_HOME without touching HOME
    codex_env = build_acp_environment(Provider.CODEX, "worker-1", {"bare": True}, source=source_env)
    assert codex_env["HOME"] == str(fake_home)
    codex_bare = Path(codex_env["CODEX_HOME"])
    assert codex_bare == bare_root / "codex"
    assert (codex_bare / "auth.json").is_symlink()
    assert (codex_bare / "auth.json").readlink() == real_codex_auth
    for lock_name in ("auth.lock", "auth.json.lock"):
        lock_link = codex_bare / lock_name
        real_lock = fake_home / ".codex" / lock_name
        assert real_lock.is_file()
        assert lock_link.is_symlink()
        assert lock_link.readlink() == real_lock
        assert lock_link.stat().st_ino == real_lock.stat().st_ino
    cfg_text = (codex_bare / "config.toml").read_text(encoding="utf-8")
    assert cfg_text == BARE_CODEX_CONFIG_TOML
    assert "include_instructions = false" in cfg_text
    assert 'web_search = "disabled"' in cfg_text
    assert "[agents]\nenabled = false" in cfg_text
    assert "[tools.update_plan]\nenabled = false" in cfg_text

    # Non-bare Codex does not override CODEX_HOME with the bare dir
    plain_codex_env = build_acp_environment(Provider.CODEX, "worker-2", {}, source=source_env)
    assert plain_codex_env.get("CODEX_HOME") != str(codex_bare)

    # agy bare command passes --gemini-dir and --include-default-customizations=false
    agy_cmd = find_acp_command(
        Provider.AGY, {"bare": True, "agy_path": "/usr/local/bin/agy"}, env=source_env
    )
    assert agy_cmd == [
        "/usr/local/bin/agy",
        "acp",
        "--dangerously-skip-permissions",
        "--gemini-dir",
        str(bare_root / "agy"),
        "--include-default-customizations=false",
    ]
    agy_link = bare_root / "agy" / "antigravity-cli" / "antigravity-oauth-token"
    assert agy_link.is_symlink()
    assert agy_link.readlink() == real_agy_auth
    assert not (bare_root / "agy" / "skills").exists()
    assert not (bare_root / "agy" / "config").exists()

    # Non-bare agy omits bare flags
    plain_agy_cmd = find_acp_command(
        Provider.AGY, {"agy_path": "/usr/local/bin/agy"}, env=source_env
    )
    assert plain_agy_cmd == ["/usr/local/bin/agy", "acp", "--dangerously-skip-permissions"]


@pytest.mark.asyncio
async def test_acp_claude_bare_wire_payload_across_new_resume_and_fork(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from daemond.providers.acp import CLAUDE_BARE_TOOLS

    server = _install_fake_server(tmp_path)
    state_file = tmp_path / "claude_bare_state.json"
    monkeypatch.setenv("FAKE_ACP_STATE", str(state_file))
    monkeypatch.setenv("FAKE_ACP_PROVIDER", "claude")
    monkeypatch.setenv("FAKE_ACP_RESUME", "1")
    monkeypatch.setenv("FAKE_ACP_FORK", "1")
    monkeypatch.setenv("FAKE_ACP_SYSTEM_PROMPT", "1")

    store = Store(tmp_path / "claude_bare.sqlite3")
    supervisor = Supervisor(store, idle_provider_lease=60.0, state_dir=tmp_path)
    await supervisor.initialize()
    try:
        await supervisor.spawn(
            name="bare-cl",
            provider=Provider.CLAUDE,
            workspace=str(tmp_path),
            config={
                "acp_command": [sys.executable, "-u", str(server)],
                "bare": True,
                "system_prompt": "Stay concise.",
            },
            prompt="ONE",
        )
        assert (await supervisor.wait(["bare-cl"], timeout=10.0))["workers"]["bare-cl"][
            "outcome"
        ] == "completed"

        # Cold resume preserves bare options alongside appended systemPrompt
        await supervisor.stop("bare-cl")
        await supervisor.send("bare-cl", "TWO", MessageMode.AUTO)
        assert (await supervisor.wait(["bare-cl"], timeout=10.0))["workers"]["bare-cl"][
            "outcome"
        ] == "completed"

        # Fork inherits bare=True and sends bare options on session/fork
        await supervisor.fork(source="bare-cl", name="bare-cl-fork", prompt="THREE")
        assert (await supervisor.wait(["bare-cl-fork"], timeout=10.0))["workers"]["bare-cl-fork"][
            "outcome"
        ] == "completed"
        assert store.get_worker("bare-cl-fork").config["bare"] is True
    finally:
        await supervisor.close()

    expected_opts = {
        "settingSources": [],
        "strictMcpConfig": True,
        "mcpServers": {},
        "extraArgs": {"disable-slash-commands": ""},
        "tools": list(CLAUDE_BARE_TOOLS),
    }
    fake_state = json.loads(state_file.read_text(encoding="utf-8"))
    for method in ("session/new", "session/resume", "session/fork"):
        calls = [c["params"] for c in fake_state["calls"] if c["method"] == method]
        assert len(calls) == 1, f"expected 1 {method} call, got {calls}"
        assert calls[0]["_meta"]["claudeCode"]["options"] == expected_opts
        if method in ("session/new", "session/resume"):
            assert calls[0]["systemPrompt"] == {
                "mode": "append",
                "content": [{"type": "text", "text": "Stay concise."}],
            }


@pytest.mark.asyncio
async def test_acp_spawn_wait_timeout_preserves_cancel_usage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    server = _install_fake_server(tmp_path)
    monkeypatch.setenv("FAKE_ACP_STATE", str(tmp_path / "cancel_usage_state.json"))
    monkeypatch.setenv("FAKE_ACP_PROVIDER", "claude")
    store = Store(tmp_path / "acp_cancel_usage.sqlite3")
    supervisor = Supervisor(store, state_dir=tmp_path)
    await supervisor.initialize()
    try:
        result = await supervisor.spawn(
            name="acp-timeout",
            provider=Provider.CLAUDE,
            workspace=str(tmp_path),
            config={"acp_command": [sys.executable, "-u", str(server)]},
            prompt="SLOW:cancel-usage",
            wait=True,
            timeout=0.4,
        )
        assert result["outcome"] == "timed_out"
        assert result["timed_out"] is True
        assert result["worker"]["state"] == "stopped"
        assert result["usage"]["new_input_tokens"] == 5
        assert result["usage"]["output_tokens"] == 1
        assert store.pending_delivery_count(result["worker"]["id"]) == 0
    finally:
        await supervisor.close()
