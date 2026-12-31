"""Retain useful worker history while expiring old diagnostic payloads and settled arms."""

from __future__ import annotations

import asyncio
import logging
import os
from datetime import UTC, datetime, timedelta

from .models import JsonObject
from .store import Store

DEFAULT_RETENTION_DAYS = 30


def retention_days_from_env() -> int:
    raw = os.environ.get("DAEMOND_RETENTION_DAYS", str(DEFAULT_RETENTION_DAYS))
    try:
        days = int(raw)
        if days < 0 or days > 36500:
            raise ValueError
        return days
    except ValueError:
        logging.getLogger(__name__).warning(
            "Invalid DAEMOND_RETENTION_DAYS=%r; using %s", raw, DEFAULT_RETENTION_DAYS
        )
        return DEFAULT_RETENTION_DAYS


async def prune(store: Store, *, keep_days: int, apply: bool = False) -> JsonObject:
    if not 1 <= keep_days <= 36500:
        raise ValueError("keep_days must be between 1 and 36500")
    cutoff = (
        (datetime.now(UTC) - timedelta(days=keep_days))
        .isoformat(timespec="milliseconds")
        .replace("+00:00", "Z")
    )
    through = await asyncio.to_thread(store.event_high_watermark)
    cursor = 0
    result: JsonObject = {
        "applied": apply,
        "cutoff": cutoff,
        "events": 0,
        "payload_bytes": 0,
        "arms": 0,
    }
    while cursor < through:
        pending = asyncio.create_task(
            asyncio.to_thread(
                store.prune_event_payloads, cutoff, after=cursor, through=through, apply=apply
            )
        )
        try:
            batch = await asyncio.shield(pending)
        except asyncio.CancelledError:
            # A cancelled to_thread await does not stop SQLite. Finish the current
            # transaction before daemon shutdown releases the maintenance lock.
            await pending
            raise
        cursor = batch["cursor"]
        result["events"] += batch["events"]
        result["payload_bytes"] += batch["payload_bytes"]
        # Let provider writes get the SQLite writer lock between batches.
        await asyncio.sleep(0.01)
    arm_through = await asyncio.to_thread(store.arm_high_watermark)
    arm_cursor = 0
    while arm_cursor < arm_through:
        pending_arms = asyncio.create_task(
            asyncio.to_thread(
                store.prune_settled_arms,
                cutoff,
                after=arm_cursor,
                through=arm_through,
                apply=apply,
            )
        )
        try:
            arm_batch = await asyncio.shield(pending_arms)
        except asyncio.CancelledError:
            await pending_arms
            raise
        arm_cursor = arm_batch["cursor"]
        result["arms"] += arm_batch["arms"]
        await asyncio.sleep(0.01)
    return result


async def maintain(store: Store, keep_days: int) -> None:
    while True:
        try:
            await prune(store, keep_days=keep_days, apply=True)
        except Exception:
            logging.getLogger(__name__).exception("Diagnostic retention failed; retrying tomorrow")
        await asyncio.sleep(86400)
