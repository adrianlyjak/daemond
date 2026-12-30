"""Dispose of observation tasks without letting an old failure block teardown."""

from __future__ import annotations

import asyncio
import logging


async def cancel_observer(task: asyncio.Task[None]) -> None:
    task.cancel()
    try:
        await task
    except asyncio.CancelledError:
        current = asyncio.current_task()
        if current is not None and current.cancelling():
            raise
    except Exception:
        # The sink may be the failing database. Do not report through it again.
        logging.getLogger(__name__).warning(
            "Provider observer failed before cleanup", exc_info=True
        )
