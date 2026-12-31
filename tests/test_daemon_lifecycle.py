from __future__ import annotations

import asyncio
import fcntl
import json
import subprocess
import sys
from pathlib import Path

import pytest

from daemond.cli import _run, build_parser
from daemond.client import Client, ClientError
from daemond.store import Store
from daemond.supervisor import Supervisor


@pytest.mark.parametrize("with_pid", [False, True])
async def test_stop_timeout_preserves_live_daemon_files(tmp_path: Path, with_pid: bool) -> None:
    client = Client(tmp_path)
    child = (
        subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])  # noqa: ASYNC220
        if with_pid
        else None
    )
    client.socket_path.touch()
    client.info_path.write_text(json.dumps({"pid": child.pid if child else None}))
    try:
        with (tmp_path / "daemon.lock").open("a+") as lock_file:
            fcntl.flock(lock_file, fcntl.LOCK_EX | fcntl.LOCK_NB)
            assert client.daemon_running() is True

            with pytest.raises(ClientError) as raised:
                await client.stop_daemon(timeout=0.05)

            assert raised.value.code == "daemon_stop_timeout"
            assert f"pid {child.pid if child else None}" in str(raised.value)
            assert "after 0." in str(raised.value)
            assert client.socket_path.exists()
            assert client.info_path.exists()
            if child:
                assert child.wait(timeout=2) != 0

        assert client.daemon_running() is False
        assert await client.stop_daemon(timeout=0.05) is False
        assert not client.socket_path.exists()
        assert not client.info_path.exists()
    finally:
        if child:
            if child.poll() is None:
                child.terminate()
            child.wait(timeout=2)


async def test_stop_cleans_stale_files_without_a_lock_file(tmp_path: Path) -> None:
    client = Client(tmp_path)
    client.socket_path.touch()
    client.info_path.write_text(json.dumps({"pid": None}))

    assert client.daemon_running() is False
    assert await client.stop_daemon() is False
    assert not client.socket_path.exists()
    assert not client.info_path.exists()


async def test_start_reports_child_failure_immediately(tmp_path: Path) -> None:
    (tmp_path / "daemond.sqlite3").mkdir()
    log_path = tmp_path / "daemon.log"
    log_path.write_text("output from an earlier start\n")
    client = Client(tmp_path, start_timeout=10)

    with pytest.raises(ClientError) as raised:
        await asyncio.wait_for(client._start_daemon(), timeout=3)

    assert raised.value.code == "daemon_start_failed"
    message = str(raised.value)
    assert "exited with status 1" in message
    assert "sqlite3.OperationalError: unable to open database file" in message
    assert str(log_path) in message
    assert "output from an earlier start" not in message
    assert log_path.read_text().startswith("output from an earlier start\n")


async def test_start_waits_for_the_daemon_that_holds_the_lock(tmp_path: Path) -> None:
    client = Client(tmp_path, start_timeout=1)
    with (tmp_path / "daemon.lock").open("a+") as lock_file:
        fcntl.flock(lock_file, fcntl.LOCK_EX | fcntl.LOCK_NB)

        with pytest.raises(ClientError) as raised:
            await client._start_daemon()

        assert raised.value.code == "daemon_start_timeout"
        assert "another daemon holds daemon.lock" in str(raised.value)
        assert '"already_running":true' in str(raised.value)
        assert str(tmp_path / "daemon.log") in str(raised.value)


@pytest.mark.parametrize("stale_socket", [False, True])
async def test_daemon_status_reports_lock_ownership(tmp_path: Path, stale_socket: bool) -> None:
    client = Client(tmp_path)
    if stale_socket:
        client.socket_path.touch()
    args = build_parser().parse_args(["--state-dir", str(tmp_path), "daemon", "status"])

    assert (await _run(args))["running"] is False
    with (tmp_path / "daemon.lock").open("a+") as lock_file:
        fcntl.flock(lock_file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        assert (await _run(args))["running"] is True
    assert (await _run(args))["running"] is False


async def test_supervisor_closes_adapters_concurrently(tmp_path: Path) -> None:
    supervisor = Supervisor(Store(tmp_path / "daemond.sqlite3"))
    started = 0
    all_started = asyncio.Event()

    class Adapter:
        async def close(self) -> None:
            nonlocal started
            started += 1
            if started == 3:
                all_started.set()
            await all_started.wait()

    supervisor._adapters.update({str(index): Adapter() for index in range(3)})

    await asyncio.wait_for(supervisor.close(), timeout=1)

    assert started == 3
    assert supervisor._adapters == {}
