from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest

from daemond import __version__
from daemond.client import Client, DaemonBusy
from daemond.daemon import Daemon, daemon_info_path
from daemond.models import Provider, WorkerState
from daemond.store import Store


async def _serve(state_dir: Path) -> tuple[Daemon, asyncio.Task[None]]:
    daemon = Daemon(state_dir)
    task = asyncio.create_task(daemon.serve())
    for _ in range(200):
        if daemon_info_path(state_dir).exists():
            return daemon, task
        await asyncio.sleep(0.01)
    raise AssertionError("daemon did not start")


@pytest.mark.asyncio
async def test_a_running_daemon_records_the_version_it_serves(tmp_path: Path) -> None:
    daemon, task = await _serve(tmp_path)
    try:
        info = json.loads(daemon_info_path(tmp_path).read_text(encoding="utf-8"))

        assert info["version"] == __version__
        assert info["pid"] > 1
        assert Client(tmp_path).daemon_version() == __version__
    finally:
        await daemon.dispatch("shutdown", {})
        await task

    # The record goes with the socket, so a dead daemon never looks current.
    assert not daemon_info_path(tmp_path).exists()
    assert Client(tmp_path).daemon_version() is None


@pytest.mark.asyncio
async def test_a_daemon_older_than_the_version_file_reads_as_stale(tmp_path: Path) -> None:
    """Absence is the answer: a daemon that predates this wrote nothing."""

    daemon, task = await _serve(tmp_path)
    try:
        daemon_info_path(tmp_path).unlink()

        assert Client(tmp_path).daemon_version() is None
    finally:
        await daemon.dispatch("shutdown", {})
        await task


@pytest.mark.asyncio
async def test_an_upgraded_client_restarts_a_stale_daemon(tmp_path: Path) -> None:
    _daemon, task = await _serve(tmp_path)
    first = json.loads(daemon_info_path(tmp_path).read_text(encoding="utf-8"))["pid"]
    daemon_info_path(tmp_path).write_text(
        json.dumps({"version": "0.0.1", "pid": first}), encoding="utf-8"
    )
    client = Client(tmp_path)
    try:
        assert await client.resolve_version_skew() is True

        assert client.daemon_version() == __version__
        assert (await client.request("ping", {}))["version"] == __version__
    finally:
        await client.stop_daemon()
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)


@pytest.mark.asyncio
async def test_a_current_daemon_is_left_alone(tmp_path: Path) -> None:
    daemon, task = await _serve(tmp_path)
    client = Client(tmp_path)
    try:
        before = json.loads(daemon_info_path(tmp_path).read_text(encoding="utf-8"))["pid"]

        assert await client.resolve_version_skew() is False

        after = json.loads(daemon_info_path(tmp_path).read_text(encoding="utf-8"))["pid"]
        assert after == before
    finally:
        await daemon.dispatch("shutdown", {})
        await task


def test_any_running_worker_blocks_a_restart(tmp_path: Path) -> None:
    """Every provider runs as a daemon-owned stdio ACP subprocess."""

    store = Store(tmp_path / "daemond.sqlite3")
    codex = store.create_worker(name="codex-busy", provider=Provider.CODEX, workspace=str(tmp_path))
    claude = store.create_worker(
        name="claude-busy", provider=Provider.CLAUDE, workspace=str(tmp_path)
    )
    agy = store.create_worker(name="agy-busy", provider=Provider.AGY, workspace=str(tmp_path))
    idle = store.create_worker(name="codex-idle", provider=Provider.CODEX, workspace=str(tmp_path))
    client = Client(tmp_path)

    assert client.busy_workers() == []

    store.update_worker(claude.id, state=WorkerState.RUNNING)
    assert client.busy_workers() == ["claude-busy"]

    store.update_worker(codex.id, state=WorkerState.RUNNING)
    store.update_worker(agy.id, state=WorkerState.RUNNING)
    assert set(client.busy_workers()) == {"claude-busy", "codex-busy", "agy-busy"}

    store.update_worker(idle.id, state=WorkerState.IDLE)
    assert set(client.busy_workers()) == {"claude-busy", "codex-busy", "agy-busy"}


@pytest.mark.asyncio
async def test_a_busy_daemon_is_not_restarted_out_from_under_a_turn(tmp_path: Path) -> None:
    _daemon, task = await _serve(tmp_path)
    store = Store(tmp_path / "daemond.sqlite3")
    worker = store.create_worker(name="mid-turn", provider=Provider.CODEX, workspace=str(tmp_path))
    store.update_worker(worker.id, state=WorkerState.RUNNING)
    daemon_info_path(tmp_path).write_text(
        json.dumps({"version": "0.0.1", "pid": 2}), encoding="utf-8"
    )
    client = Client(tmp_path)
    try:
        with pytest.raises(DaemonBusy) as raised:
            await client.restart_daemon()
        assert raised.value.workers == ["mid-turn"]

        # The stale daemon keeps serving rather than losing the turn, and the
        # automatic path reports instead of failing the caller's command.
        assert await client.resolve_version_skew() is False
        assert client.socket_path.exists()

        assert (await client.restart_daemon(force=True))["previous_version"] == "0.0.1"
    finally:
        await client.stop_daemon()
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)


@pytest.mark.asyncio
async def test_a_parameter_the_daemon_is_too_old_for_says_so(tmp_path: Path) -> None:
    """The symptom used to be a bare TypeError naming a keyword."""

    daemon = Daemon(tmp_path)
    try:
        with pytest.raises(ValueError, match="older than the client"):
            await daemon.dispatch("status", {"reference": None, "invented_later": True})
    finally:
        await daemon.supervisor.close()


@pytest.mark.asyncio
async def test_spawn_with_system_prompt_refuses_busy_stale_daemon(tmp_path: Path) -> None:
    from daemond.client import ClientError

    _daemon, task = await _serve(tmp_path)
    store = Store(tmp_path / "daemond.sqlite3")
    busy = store.create_worker(name="mid-turn", provider=Provider.CODEX, workspace=str(tmp_path))
    store.update_worker(busy.id, state=WorkerState.RUNNING)
    daemon_info_path(tmp_path).write_text(
        json.dumps({"version": "0.0.1", "pid": 2}), encoding="utf-8"
    )
    client = Client(tmp_path)
    try:
        with pytest.raises(ClientError, match="system_prompt") as raised:
            await client.request(
                "spawn",
                {
                    "name": "new-worker",
                    "provider": "claude",
                    "workspace": str(tmp_path),
                    "config": {"system_prompt": "Must not be dropped"},
                },
            )
        assert raised.value.code == "daemon_version_skew"
        assert [w.name for w in store.list_workers()] == ["mid-turn"]

        for op, payload in (
            ("fork", {"source": "mid-turn", "name": "child"}),
            ("set_model", {"reference": "mid-turn", "model": "gpt-6-luna"}),
        ):
            with pytest.raises(ClientError, match=op) as op_raised:
                await client.request(op, payload)
            assert op_raised.value.code == "daemon_version_skew"
    finally:
        await client.stop_daemon()
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)


@pytest.mark.asyncio
async def test_capable_older_busy_daemon_allows_supported_features(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A 0.1.0 daemon already supports system_prompt, bare, fork, and set_model."""
    from daemond import client as client_module

    _daemon, task = await _serve(tmp_path)
    store = Store(tmp_path / "daemond.sqlite3")
    busy = store.create_worker(name="mid-turn", provider=Provider.CODEX, workspace=str(tmp_path))
    store.update_worker(busy.id, state=WorkerState.RUNNING)
    daemon_info_path(tmp_path).write_text(
        json.dumps({"version": "0.1.0", "pid": 2}), encoding="utf-8"
    )
    monkeypatch.setattr(client_module, "__version__", "0.1.1")
    client = Client(tmp_path)
    try:
        spawned = await client.request(
            "spawn",
            {
                "name": "new-worker",
                "provider": "codex",
                "workspace": str(tmp_path),
                "config": {"system_prompt": "Supported since 0.1.0", "bare": True},
            },
        )
        assert spawned["worker"]["name"] == "new-worker"

        updated = await client.request(
            "set_model",
            {"reference": "new-worker", "model": "gpt-6-luna"},
        )
        assert updated["worker"]["config"]["model"] == "gpt-6-luna"
    finally:
        await client.stop_daemon()
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
