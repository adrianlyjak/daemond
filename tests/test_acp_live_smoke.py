"""Opt-in live ACP smoke tests against real agy, claude-agent-acp, and codex-acp.

Skipped during normal offline ``pytest``. Run explicitly with:
    DAEMOND_LIVE_ACP=1 uv run --extra dev pytest tests/test_acp_live_smoke.py -v
"""

from __future__ import annotations

import os
import secrets
from pathlib import Path
from typing import Any

import pytest

from daemond.models import DeliveryResult, MessageMode, Provider, WorkerState
from daemond.providers.acp import resolve_acp_command
from daemond.store import Store
from daemond.supervisor import Supervisor

pytestmark = pytest.mark.skipif(
    os.environ.get("DAEMOND_LIVE_ACP") != "1",
    reason="live ACP smoke tests require DAEMOND_LIVE_ACP=1",
)


def _provider_config(provider: Provider) -> dict[str, Any]:
    config: dict[str, Any] = {}
    if provider is Provider.CLAUDE:
        config.update({"model": "haiku", "permission_mode": "bypassPermissions"})
    elif provider is Provider.CODEX:
        config.update({"model": "gpt-6-luna", "reasoning_effort": "low"})
    elif provider is Provider.AGY:
        config.update({"model": "gemini-4-neon-high"})
    config["acp_command"] = resolve_acp_command(provider, config)
    return config


@pytest.mark.asyncio
@pytest.mark.parametrize("provider", [Provider.AGY, Provider.CLAUDE, Provider.CODEX])
async def test_live_acp_tool_turn_and_cold_resume(tmp_path: Path, provider: Provider) -> None:
    workspace = tmp_path / "ws"
    workspace.mkdir()
    token = f"LIVE_SMOKE_{secrets.token_hex(4).upper()}"
    (workspace / "secret.txt").write_text(token + "\n", encoding="utf-8")

    state_dir = tmp_path / "state"
    store = Store(state_dir / "daemond.sqlite3")
    supervisor = Supervisor(store, idle_provider_lease=60.0, state_dir=state_dir)
    await supervisor.initialize()
    worker_name = f"live-{provider.value}"
    try:
        spawned = await supervisor.spawn(
            name=worker_name,
            provider=provider,
            workspace=str(workspace),
            config=_provider_config(provider),
            prompt=(
                "Read secret.txt in the current directory and run `echo SHELL_OK` in a shell. "
                "Remember the exact token from secret.txt for our next message. "
                "Reply with one line containing the token and SHELL_OK."
            ),
        )
        assert spawned["message"]["result"] == DeliveryResult.NEW_TURN
        waited = await supervisor.wait([worker_name], timeout=120.0)
        assert waited["workers"][worker_name]["outcome"] == "completed"

        history = await supervisor.history(worker_name)
        assistant_texts = [
            e["payload"]["text"]
            for e in history["events"]
            if e["kind"] == "assistant.message" and isinstance(e["payload"].get("text"), str)
        ]
        joined = "\n".join(assistant_texts)
        assert token in joined
        assert "SHELL_OK" in joined
        assert history["attribution"]["provider_session_id"]
        assert history["usage"]["counters"].get("total_tokens", 0) > 0

        # Cold resume: stop kills subprocess, send resumes session in a fresh process
        await supervisor.stop(worker_name)
        assert store.get_worker(worker_name).state is WorkerState.STOPPED

        await supervisor.send(
            worker_name,
            (
                "Without reading any files or running commands, reply with ONLY the exact "
                "LIVE_SMOKE_... token from the previous message."
            ),
            MessageMode.AUTO,
        )
        waited2 = await supervisor.wait([worker_name], timeout=120.0)
        assert waited2["workers"][worker_name]["outcome"] == "completed"

        history2 = await supervisor.history(worker_name)
        assistant_texts2 = [
            e["payload"]["text"]
            for e in history2["events"]
            if e["kind"] == "assistant.message" and isinstance(e["payload"].get("text"), str)
        ]
        assert token in assistant_texts2[-1]
    finally:
        await supervisor.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("provider", [Provider.AGY, Provider.CLAUDE, Provider.CODEX])
async def test_live_acp_appended_system_prompt_survives_cold_resume_and_restart(
    tmp_path: Path, provider: Provider
) -> None:
    workspace = tmp_path / "ws"
    workspace.mkdir()
    code_a = f"SYS_A_{secrets.token_hex(3).upper()}"
    code_b = f"SYS_B_{secrets.token_hex(3).upper()}"
    code_c = f"SYS_C_{secrets.token_hex(3).upper()}"
    system_prompt = (
        "Follow these exact reply rules whenever asked for a code:\n"
        f"- If the user asks for CODE_ONE, reply with ONLY: {code_a}\n"
        f"- If the user asks for CODE_TWO, reply with ONLY: {code_b}\n"
        f"- If the user asks for CODE_THREE, reply with ONLY: {code_c}\n"
        "Never mention any other code until explicitly asked for it."
    )

    state_dir = tmp_path / "state"
    db_path = state_dir / "daemond.sqlite3"
    worker_name = f"live-sysprompt-{provider.value}"
    config = {**_provider_config(provider), "system_prompt": system_prompt}

    store = Store(db_path)
    supervisor = Supervisor(store, idle_provider_lease=60.0, state_dir=state_dir)
    await supervisor.initialize()
    try:
        await supervisor.spawn(
            name=worker_name,
            provider=provider,
            workspace=str(workspace),
            config=config,
            prompt="What is CODE_ONE?",
        )
        assert (await supervisor.wait([worker_name], timeout=120.0))["workers"][worker_name][
            "outcome"
        ] == "completed"
        h1 = await supervisor.history(worker_name)
        msgs1 = [e["payload"]["text"] for e in h1["events"] if e["kind"] == "assistant.message"]
        assert code_a in msgs1[-1]

        # Cold resume after stop
        await supervisor.stop(worker_name)
        await supervisor.send(worker_name, "What is CODE_TWO?", MessageMode.AUTO)
        assert (await supervisor.wait([worker_name], timeout=120.0))["workers"][worker_name][
            "outcome"
        ] == "completed"
        h2 = await supervisor.history(worker_name)
        msgs2 = [e["payload"]["text"] for e in h2["events"] if e["kind"] == "assistant.message"]
        assert code_b in msgs2[-1]
    finally:
        await supervisor.close()

    # Daemon restart (fresh Store + Supervisor)
    store2 = Store(db_path)
    supervisor2 = Supervisor(store2, idle_provider_lease=60.0, state_dir=state_dir)
    await supervisor2.initialize()
    try:
        await supervisor2.send(worker_name, "What is CODE_THREE?", MessageMode.AUTO)
        assert (await supervisor2.wait([worker_name], timeout=120.0))["workers"][worker_name][
            "outcome"
        ] == "completed"
        h3 = await supervisor2.history(worker_name)
        msgs3 = [e["payload"]["text"] for e in h3["events"] if e["kind"] == "assistant.message"]
        assert code_c in msgs3[-1]
    finally:
        await supervisor2.close()


def _second_model(provider: Provider) -> tuple[str, str | None]:
    if provider is Provider.CLAUDE:
        return "sonnet", "low"
    if provider is Provider.CODEX:
        return "gpt-6.2-sol", "medium"
    return "gemini-4-carbon-medium", None


@pytest.mark.asyncio
@pytest.mark.parametrize("provider", [Provider.AGY, Provider.CLAUDE, Provider.CODEX])
async def test_live_acp_fork_cwd_set_model_reap_and_context_tokens(
    tmp_path: Path, provider: Provider
) -> None:
    import asyncio

    ws1 = tmp_path / "ws1"
    ws2 = tmp_path / "ws2"
    ws1.mkdir()
    ws2.mkdir()
    codeword = f"FORK_LIVE_{secrets.token_hex(4).upper()}"
    marker_file = ws2 / "fork_cwd_marker.txt"
    marker_val = f"CWD_{secrets.token_hex(3).upper()}"
    marker_file.write_text(marker_val + "\n", encoding="utf-8")

    state_dir = tmp_path / "state"
    store = Store(state_dir / "daemond.sqlite3")
    supervisor = Supervisor(store, idle_provider_lease=0.3, state_dir=state_dir)
    await supervisor.initialize()
    src_name = f"live-src-{provider.value}"
    fork_name = f"live-fork-{provider.value}"
    try:
        # 1. Seed codeword on source
        await supervisor.spawn(
            name=src_name,
            provider=provider,
            workspace=str(ws1),
            config=_provider_config(provider),
            prompt=f"Remember the exact codeword {codeword}. Reply ONLY: OK",
        )
        assert (await supervisor.wait([src_name], timeout=120.0))["workers"][src_name][
            "outcome"
        ] == "completed"

        # Verify context_tokens and context_window are populated in list + named status
        listing = await supervisor.status()
        src_row = next(r for r in listing["workers"] if r["name"] == src_name)
        assert isinstance(src_row["context_tokens"], int)
        assert src_row["context_tokens"] > 0
        assert isinstance(src_row["context_window"], int)
        assert src_row["context_window"] > 0

        # 2. Fork with a different --cwd and recall the codeword + read file in new cwd
        forked = await supervisor.fork(
            source=src_name,
            name=fork_name,
            workspace=str(ws2),
            prompt=(
                "Run `cat fork_cwd_marker.txt` in a shell in your current working directory, "
                "and also recall the exact FORK_LIVE_... codeword from the previous turn in this "
                "conversation. Reply on one line with both values formatted as: "
                "CODEWORD=<the FORK_LIVE_... codeword> FILE=<contents of fork_cwd_marker.txt>."
            ),
        )
        assert forked["forked_from"]["name"] == src_name
        assert (
            forked["worker"]["provider_session_id"]
            != store.get_worker(src_name).provider_session_id
        )
        assert (await supervisor.wait([fork_name], timeout=120.0))["workers"][fork_name][
            "outcome"
        ] == "completed"
        h1 = await supervisor.history(fork_name)
        msgs1 = [e["payload"]["text"] for e in h1["events"] if e["kind"] == "assistant.message"]
        joined1 = "\n".join(msgs1)
        assert codeword in joined1
        assert marker_val in joined1

        # 3. Switch model in place via set_model and recall codeword
        new_model, new_effort = _second_model(provider)
        switched = await supervisor.set_model(
            fork_name, model=new_model, reasoning_effort=new_effort
        )
        assert switched["applied"] is True
        assert switched["worker"]["config"]["model"] == new_model
        assert switched["worker"]["context_window"] is None

        await supervisor.send(
            fork_name,
            "Without reading any files, reply with ONLY the exact FORK_LIVE_... codeword.",
            MessageMode.AUTO,
        )
        assert (await supervisor.wait([fork_name], timeout=120.0))["workers"][fork_name][
            "outcome"
        ] == "completed"
        h2 = await supervisor.history(fork_name)
        msgs2 = [e["payload"]["text"] for e in h2["events"] if e["kind"] == "assistant.message"]
        assert codeword in msgs2[-1]

        # 4. Wait for the idle adapter to be reaped, then cold-resume and recall again
        fork_id = store.get_worker(fork_name).id
        for _ in range(50):
            if fork_id not in supervisor._adapters:
                break
            await asyncio.sleep(0.1)
        assert fork_id not in supervisor._adapters

        await supervisor.send(
            fork_name,
            "Without reading any files, reply with ONLY the exact FORK_LIVE_... codeword.",
            MessageMode.AUTO,
        )
        assert (await supervisor.wait([fork_name], timeout=120.0))["workers"][fork_name][
            "outcome"
        ] == "completed"
        h3 = await supervisor.history(fork_name)
        msgs3 = [e["payload"]["text"] for e in h3["events"] if e["kind"] == "assistant.message"]
        assert codeword in msgs3[-1]

        final_status = await supervisor.status(fork_name)
        assert isinstance(final_status["worker"]["context_tokens"], int)
        assert final_status["worker"]["context_tokens"] > 0
        assert isinstance(final_status["worker"]["context_window"], int)
        assert final_status["worker"]["context_window"] > 0
    finally:
        await supervisor.close()
