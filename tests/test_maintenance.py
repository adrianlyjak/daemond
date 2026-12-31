from __future__ import annotations

import asyncio
import fcntl
import sqlite3
import threading

import pytest

from daemond.cli import _run, build_parser
from daemond.maintenance import prune, retention_days_from_env
from daemond.models import (
    MessageMode,
    Provider,
    UsageBasis,
    UsageScope,
    WorkerState,
)
from daemond.store import Store
from daemond.usage import UsageObservation


def fixture_store(tmp_path, *, state=WorkerState.STOPPED, provider=Provider.CODEX):
    store = Store(tmp_path / "daemond.sqlite3")
    worker = store.create_worker(name="old", provider=provider, workspace=str(tmp_path))
    raw = store.append_event(worker.id, "provider.raw", {"body": "x" * 10000})
    delta = store.append_event(worker.id, "assistant.delta", {"body": "y" * 10000})
    answer = store.append_event(worker.id, "assistant.message", {"text": "keep this answer"})
    store.append_event(worker.id, "turn.completed", {"turn_id": "one"})
    store.record_usage(
        worker.id,
        provider,
        UsageObservation(
            scope=UsageScope.SESSION,
            basis=UsageBasis.CUMULATIVE,
            report_key="thread",
            counters={"total_tokens": 42},
            source={"tokens": 42},
        ),
        event_id=raw.id,
    )
    store.update_worker(worker.id, state=state, provider_session_id="resume-me")
    with store.transaction() as connection:
        connection.execute("UPDATE events SET created_at='2020-01-01T00:00:00.000Z'")
        connection.execute("UPDATE workers SET updated_at='2020-01-01T00:00:00.000Z'")
    return (
        store,
        worker,
        store.get_event(raw.id),
        store.get_event(delta.id),
        store.get_event(answer.id),
    )


@pytest.mark.parametrize(
    "state", [WorkerState.STOPPED, WorkerState.IDLE, WorkerState.FAILED, WorkerState.INTERRUPTED]
)
async def test_prune_preserves_answers_cursors_usage_and_resume_identity(tmp_path, state):
    store, worker, raw, delta, answer = fixture_store(tmp_path, state=state)
    before_usage = store.usage_totals(worker.id)
    before_ids = [event.id for event in store.events(worker.id)]
    preview = await prune(store, keep_days=30)
    assert preview["events"] == 2
    assert preview["payload_bytes"] > 19000
    assert store.get_event(raw.id) == raw

    applied = await prune(store, keep_days=30, apply=True)
    assert applied["payload_bytes"] == preview["payload_bytes"]
    assert store.get_event(raw.id).payload["pruned"] is True
    assert store.get_event(delta.id).payload["pruned"] is True
    assert store.get_event(answer.id) == answer
    assert [event.id for event in store.events(worker.id)] == before_ids
    assert store.usage_totals(worker.id) == before_usage
    assert store.get_worker(worker.id).provider_session_id == "resume-me"
    assert (await prune(store, keep_days=30, apply=True))["events"] == 0
    with store.transaction() as connection:
        assert connection.execute("PRAGMA foreign_key_check").fetchall() == []


@pytest.mark.parametrize("protected", ["running", "recent", "queued", "armed", "process", "turn"])
async def test_prune_protects_workers_still_in_use(tmp_path, protected):
    store, worker, raw, *_ = fixture_store(tmp_path, provider=Provider.CLAUDE)
    with store.transaction() as connection:
        if protected == "running":
            connection.execute("UPDATE workers SET state='running'")
        elif protected == "recent":
            connection.execute("UPDATE workers SET updated_at='2999-01-01T00:00:00.000Z'")
        elif protected == "process":
            connection.execute("UPDATE workers SET process_json='{}'")
        elif protected == "turn":
            connection.execute("UPDATE workers SET active_turn_id='turn'")
    if protected == "queued":
        store.accept_message(worker.id, MessageMode.NEXT, "pending")
    elif protected == "armed":
        store.create_arm(worker.id, ["true"], str(tmp_path), "2999-01-01T00:00:00.000Z")
    result = await prune(store, keep_days=30, apply=True)
    assert result["events"] == 0
    assert store.get_event(raw.id) == raw


def test_prune_batches_are_bounded_and_skip_new_events(tmp_path):
    store, worker, _raw, _delta, _answer = fixture_store(tmp_path)
    through = store.event_high_watermark()
    recent = store.append_event(worker.id, "provider.raw", {"body": "new" * 1000})
    cursor = 0
    count = 0
    while cursor < through:
        batch = store.prune_event_payloads(
            "2021-01-01T00:00:00.000Z", after=cursor, through=through, limit=1, apply=True
        )
        assert batch["cursor"] == cursor + 1
        cursor = batch["cursor"]
        count += batch["events"]
    assert count == 2
    assert store.get_event(recent.id) == recent


async def test_cli_vacuum_refuses_live_daemon_before_pruning(tmp_path):
    store, _, raw, *_ = fixture_store(tmp_path)
    args = build_parser().parse_args(["--state-dir", str(tmp_path), "prune", "--apply", "--vacuum"])
    with (tmp_path / "daemon.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with pytest.raises(ValueError, match="Stop the daemon"):
            await _run(args)
    assert store.get_event(raw.id) == raw
    result = await _run(args)
    assert result["vacuumed"] is True
    assert result["events"] == 2
    assert "provider_log_bytes" not in result


def test_retention_configuration(monkeypatch):
    monkeypatch.delenv("DAEMOND_RETENTION_DAYS", raising=False)
    assert retention_days_from_env() == 30
    monkeypatch.setenv("DAEMOND_RETENTION_DAYS", "0")
    assert retention_days_from_env() == 0
    for value in ("-1", "nan", "36501"):
        monkeypatch.setenv("DAEMOND_RETENTION_DAYS", value)
        assert retention_days_from_env() == 30


def test_reads_close_connections_without_waiting_for_gc(tmp_path, monkeypatch):
    store, worker, *_ = fixture_store(tmp_path)
    closed = []

    class Connection(sqlite3.Connection):
        def close(self):
            closed.append(True)
            super().close()

    def connect():
        connection = sqlite3.connect(store.path, factory=Connection)
        connection.row_factory = sqlite3.Row
        return connection

    monkeypatch.setattr(store, "_connect", connect)
    store.get_worker(worker.id)
    assert closed == [True]


async def test_shutdown_waits_for_inflight_prune_transaction(tmp_path, monkeypatch):
    store, *_ = fixture_store(tmp_path)
    started = threading.Event()
    release = threading.Event()
    finished = threading.Event()

    def batch(*args, **kwargs):
        started.set()
        assert release.wait(5)
        finished.set()
        return {"cursor": 100, "events": 0, "payload_bytes": 0}

    monkeypatch.setattr(store, "prune_event_payloads", batch)
    task = asyncio.create_task(prune(store, keep_days=30, apply=True))
    try:
        assert await asyncio.to_thread(started.wait, 5)
        task.cancel()
        await asyncio.sleep(0)
        assert not task.done()
    finally:
        release.set()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert finished.is_set()


async def test_prune_removes_expired_settled_arms_and_preserves_live_and_recent(tmp_path):
    store, worker, *_ = fixture_store(tmp_path, state=WorkerState.RUNNING)
    with store.transaction() as connection:
        connection.execute("UPDATE workers SET updated_at='2999-01-01T00:00:00.000Z'")
    old_ts = "2020-01-01T00:00:00.000Z"
    recent_ts = "2999-01-01T00:00:00.000Z"

    # Old settled arms across done, cancelled, and failed states (on a still-active worker)
    old_done = store.create_arm(worker.id, ["/bin/true"], str(tmp_path), recent_ts)
    store.settle_arm(old_done.id, "completed")
    store.start_arm_attempt(old_done.id)
    store.finish_arm(old_done.id, 0, None, "ok")

    old_cancelled = store.create_arm(worker.id, ["/bin/true"], str(tmp_path), recent_ts)
    store.cancel_arm(old_cancelled.id)

    old_failed = store.create_arm(worker.id, ["/bin/true"], str(tmp_path), recent_ts)
    store.settle_arm(old_failed.id, "failed")

    # Recent settled arm
    recent_done = store.create_arm(worker.id, ["/bin/true"], str(tmp_path), recent_ts)
    store.settle_arm(recent_done.id, "completed")
    store.start_arm_attempt(recent_done.id)
    store.finish_arm(recent_done.id, 0, None, "ok")

    # Active arms (armed, due, running) with old timestamps — must never be pruned
    live_due = store.create_arm(worker.id, ["/bin/true"], str(tmp_path), recent_ts)
    store.settle_arm(live_due.id, "completed")

    live_running = store.create_arm(worker.id, ["/bin/true"], str(tmp_path), recent_ts)
    store.settle_arm(live_running.id, "completed")
    store.start_arm_attempt(live_running.id)

    live_armed = store.create_arm(worker.id, ["/bin/true"], str(tmp_path), recent_ts)

    with store.transaction() as connection:
        connection.execute(
            "UPDATE arms SET created_at=?,settled_at=?,finished_at=? WHERE id=?",
            (old_ts, old_ts, old_ts, old_done.id),
        )
        connection.execute(
            "UPDATE arms SET created_at=?,settled_at=? WHERE id=?",
            (old_ts, old_ts, old_cancelled.id),
        )
        connection.execute(
            "UPDATE arms SET state='failed',created_at=?,settled_at=? WHERE id=?",
            (old_ts, old_ts, old_failed.id),
        )
        connection.execute(
            "UPDATE arms SET created_at=?,settled_at=?,finished_at=? WHERE id=?",
            (recent_ts, recent_ts, recent_ts, recent_done.id),
        )
        for arm in (live_due, live_running, live_armed):
            connection.execute(
                "UPDATE arms SET created_at=?,settled_at=? WHERE id=?",
                (old_ts, old_ts, arm.id),
            )

    preview = await prune(store, keep_days=30)
    assert preview["applied"] is False
    assert preview["arms"] == 3
    assert len(store.list_arms(limit=None)) == 7

    applied = await prune(store, keep_days=30, apply=True)
    assert applied["applied"] is True
    assert applied["arms"] == 3
    remaining_ids = {arm.id for arm in store.list_arms(limit=None)}
    assert remaining_ids == {recent_done.id, live_due.id, live_running.id, live_armed.id}
    assert (await prune(store, keep_days=30, apply=True))["arms"] == 0
    with store.transaction() as connection:
        assert connection.execute("PRAGMA foreign_key_check").fetchall() == []


def test_prune_settled_arms_batches_are_bounded(tmp_path):
    store = Store(tmp_path / "daemond.sqlite3")
    worker = store.create_worker(name="w", provider=Provider.CODEX, workspace=str(tmp_path))
    ids = []
    for _ in range(3):
        arm = store.create_arm(worker.id, ["/bin/true"], str(tmp_path), "2999-01-01T00:00:00.000Z")
        store.cancel_arm(arm.id)
        ids.append(arm.id)
    with store.transaction() as connection:
        connection.execute(
            "UPDATE arms SET created_at='2020-01-01T00:00:00.000Z',"
            "settled_at='2020-01-01T00:00:00.000Z'"
        )
    through = store.arm_high_watermark()
    cursor = 0
    deleted = 0
    batches = 0
    while cursor < through:
        batch = store.prune_settled_arms(
            "2021-01-01T00:00:00.000Z", after=cursor, through=through, limit=1, apply=True
        )
        assert batch["cursor"] > cursor
        cursor = batch["cursor"]
        deleted += batch["arms"]
        batches += 1
    assert deleted == 3
    assert batches == 3
    assert store.list_arms(limit=None) == []


async def test_shutdown_waits_for_inflight_arm_prune_transaction(tmp_path, monkeypatch):
    store = Store(tmp_path / "daemond.sqlite3")
    worker = store.create_worker(name="w", provider=Provider.CODEX, workspace=str(tmp_path))
    arm = store.create_arm(worker.id, ["/bin/true"], str(tmp_path), "2999-01-01T00:00:00.000Z")
    store.cancel_arm(arm.id)
    started = threading.Event()
    release = threading.Event()
    finished = threading.Event()

    def batch(*args, **kwargs):
        started.set()
        assert release.wait(5)
        finished.set()
        return {"cursor": 100, "arms": 0}

    monkeypatch.setattr(store, "prune_settled_arms", batch)
    task = asyncio.create_task(prune(store, keep_days=30, apply=True))
    try:
        assert await asyncio.to_thread(started.wait, 5)
        task.cancel()
        await asyncio.sleep(0)
        assert not task.done()
    finally:
        release.set()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert finished.is_set()
