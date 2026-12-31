from __future__ import annotations

import asyncio
import os
import signal
import sys

import pytest

from daemond.providers.process import process_start, terminate_owned_process


@pytest.mark.skipif(sys.platform != "linux", reason="Requires /proc")
@pytest.mark.parametrize("owned", [True, False])
async def test_terminate_owned_process_requires_worker_marker(owned: bool) -> None:
    worker_id = "worker-1"
    env = os.environ.copy()
    if owned:
        env["DAEMOND_WORKER_ID"] = worker_id
    else:
        env.pop("DAEMOND_WORKER_ID", None)
    child = await asyncio.create_subprocess_exec(
        sys.executable, "-c", "import time; time.sleep(60)", env=env, start_new_session=True
    )
    try:
        started_at = process_start(child.pid)
        assert started_at is not None
        assert await terminate_owned_process(child.pid, worker_id, started_at) is owned
        if owned:
            assert await asyncio.wait_for(child.wait(), timeout=1) == -signal.SIGTERM
        else:
            assert child.returncode is None
    finally:
        if child.returncode is None:
            child.kill()
        await child.wait()
