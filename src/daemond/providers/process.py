"""Ownership checks and termination for persisted provider processes."""

from __future__ import annotations

import asyncio
import os
import signal
from contextlib import suppress
from pathlib import Path


def process_start(pid: int | None) -> str | None:
    if pid is None:
        return None
    try:
        # Field 22 follows the parenthesized comm field, which may contain spaces.
        fields = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8").rsplit(") ", 1)[1].split()
        return fields[19]
    except (OSError, IndexError):
        return None


def process_exists(pid: int) -> bool:
    return Path(f"/proc/{pid}").exists()


def is_owned_process(pid: int, worker_id: str, expected_start: str) -> bool:
    try:
        status = Path(f"/proc/{pid}/status").read_text(encoding="utf-8")
        uid_line = next(line for line in status.splitlines() if line.startswith("Uid:"))
        real_uid = int(uid_line.split()[1])
        environment = Path(f"/proc/{pid}/environ").read_bytes().split(b"\0")
    except (OSError, StopIteration, ValueError):
        return False
    marker = f"DAEMOND_WORKER_ID={worker_id}".encode()
    return (
        real_uid == os.getuid() and process_start(pid) == expected_start and marker in environment
    )


async def terminate_owned_process(pid: int, worker_id: str, expected_start: str) -> bool:
    if not is_owned_process(pid, worker_id, expected_start):
        return False
    with suppress(ProcessLookupError):
        send_signal = os.killpg if os.getpgid(pid) == pid != os.getpgrp() else os.kill
        send_signal(pid, signal.SIGTERM)
        for _ in range(20):
            if not process_exists(pid):
                return True
            await asyncio.sleep(0.05)
        if is_owned_process(pid, worker_id, expected_start):
            send_signal(pid, signal.SIGKILL)
    return True
