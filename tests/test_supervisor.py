from __future__ import annotations

import asyncio
import sqlite3
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, ClassVar

import pytest

from daemond.models import (
    DeliveryAck,
    DeliveryResult,
    DeliveryState,
    MessageMode,
    Provider,
    ReconcileResult,
    Worker,
    WorkerState,
    provider_failure_message,
)
from daemond.protocol import MAX_EVENT_BYTES, ProviderError
from daemond.store import Store
from daemond.supervisor import Supervisor


@dataclass
class FakeAdapter:
    worker: Worker
    event_sink: Any
    alive_result: bool = True
    alive_calls: int = 0
    stopped: bool = False
    closed: bool = False
    starts: list[str] = field(default_factory=list)

    async def start(self, message) -> DeliveryAck:
        self.starts.append(message.body)
        return DeliveryAck(
            accepted=True,
            result=DeliveryResult.NEW_TURN,
            provider_session_id=self.worker.provider_session_id or "provider-session-1",
            active_turn_id=f"turn-{len(self.starts)}",
            provider_ack={"method": "turn/start"},
        )

    async def steer(self, message) -> DeliveryAck:
        return DeliveryAck(
            accepted=True,
            result=DeliveryResult.ACTIVE_TURN_STEER,
            provider_session_id=self.worker.provider_session_id,
            active_turn_id=self.worker.active_turn_id,
            provider_ack={"method": "turn/steer"},
        )

    async def interrupt(self, message=None) -> DeliveryAck:
        return DeliveryAck(
            accepted=True,
            result=DeliveryResult.INTERRUPTED_REPLACEMENT,
            provider_session_id=self.worker.provider_session_id,
            provider_ack={"method": "turn/interrupt"},
        )

    async def stop(self) -> None:
        self.stopped = True

    async def close(self) -> None:
        self.closed = True

    async def alive(self) -> bool:
        self.alive_calls += 1
        return self.alive_result

    async def reconcile(self) -> ReconcileResult:
        return ReconcileResult(state=WorkerState.IDLE)


class FakeFactory:
    def __init__(self) -> None:
        self.adapters: list[FakeAdapter] = []

    def create(self, worker: Worker, event_sink: object) -> FakeAdapter:
        adapter = FakeAdapter(worker, event_sink)
        self.adapters.append(adapter)
        return adapter


async def test_stop_terminates_provider_even_when_interruption_cannot_be_persisted(
    tmp_path, monkeypatch
):
    store = Store(tmp_path / "state.sqlite3")
    worker = store.create_worker(name="worker", provider=Provider.CODEX, workspace=str(tmp_path))
    store.update_worker(worker.id, state=WorkerState.RUNNING, active_turn_id="turn")
    factory = FakeFactory()
    supervisor = Supervisor(store, adapter_factory=factory)
    original_append = store.append_event

    def fail(*args, **kwargs):
        raise sqlite3.OperationalError("database or disk is full")

    monkeypatch.setattr(store, "append_event", fail)
    with pytest.raises(sqlite3.OperationalError):
        await supervisor.stop(worker.id)
    assert factory.adapters[0].stopped
    monkeypatch.setattr(store, "append_event", original_append)
    assert (await supervisor.stop(worker.id)).state is WorkerState.STOPPED
    await supervisor.close()


@pytest.mark.parametrize(
    ("payload", "expected"),
    [
        ({"turn": {"error": {"message": "turn failed"}}}, "turn failed"),
        ({"error": {"message": "request failed"}}, "request failed"),
        ({"error": "provider failed"}, "provider failed"),
        ({"message": "process failed"}, "process failed"),
        ({"turn": {"error": {"code": "bad_model"}}}, None),
        ({"message": "   "}, None),
    ],
)
def test_provider_failure_message(payload, expected) -> None:
    assert provider_failure_message(payload) == expected


@pytest.mark.asyncio
async def test_status_list_returns_summary_rows_newest_first(tmp_path) -> None:
    store = Store(tmp_path / "state.sqlite3")
    older = store.create_worker(
        name="older",
        provider=Provider.CLAUDE,
        workspace="/work/older",
        config={},
        attribution_tag="team-a",
    )
    newer = store.create_worker(
        name="newer",
        provider=Provider.CODEX,
        workspace="/work/newer",
        config={"model": "gpt-test"},
        attribution_tag="team-b",
    )
    store.update_worker(
        newer.id,
        state=WorkerState.RUNNING,
        active_turn_id="turn-1",
        provider_identity={"pid": 4321, "thread_id": "thread-1"},
    )
    latest = store.append_event(newer.id, "assistant.delta", {"text": "large payload"})
    with store.transaction(immediate=True) as connection:
        connection.execute(
            "UPDATE workers SET created_at='2026-01-01T00:00:00.000Z' WHERE id=?",
            (older.id,),
        )
        connection.execute(
            "UPDATE workers SET created_at='2026-01-02T00:00:00.000Z' WHERE id=?",
            (newer.id,),
        )

    result = await Supervisor(store, FakeFactory()).status()

    assert "worker" not in result
    assert [row["name"] for row in result["workers"]] == ["newer", "older"]
    assert set(result["workers"][0]) == {
        "worker_id",
        "name",
        "provider",
        "state",
        "model",
        "reasoning_effort",
        "has_system_prompt",
        "system_prompt_chars",
        "context_tokens",
        "context_window",
        "attribution_tag",
        "workspace",
        "created_at",
        "updated_at",
        "active_turn_id",
        "provider_pid",
        "cursor",
    }
    assert result["workers"][0] == {
        "worker_id": newer.id,
        "name": "newer",
        "provider": "codex",
        "state": "running",
        "model": "gpt-test",
        "reasoning_effort": None,
        "has_system_prompt": False,
        "system_prompt_chars": 0,
        "context_tokens": None,
        "context_window": None,
        "attribution_tag": "team-b",
        "workspace": "/work/newer",
        "created_at": "2026-01-02T00:00:00.000Z",
        "updated_at": store.get_worker(newer.id).updated_at,
        "active_turn_id": "turn-1",
        "provider_pid": 4321,
        "cursor": latest.id,
    }
    assert result["workers"][1]["model"] is None
    assert result["workers"][1]["provider_pid"] is None


@pytest.mark.asyncio
async def test_status_list_filters_by_stored_state(tmp_path) -> None:
    store = Store(tmp_path / "state.sqlite3")
    idle = store.create_worker(name="idle", provider=Provider.CLAUDE, workspace=str(tmp_path))
    running = store.create_worker(name="running", provider=Provider.CODEX, workspace=str(tmp_path))
    store.update_worker(running.id, state=WorkerState.RUNNING)
    supervisor = Supervisor(store, FakeFactory())

    result = await supervisor.status(state=WorkerState.RUNNING)

    assert [row["worker_id"] for row in result["workers"]] == [running.id]
    assert idle.id not in {row["worker_id"] for row in result["workers"]}


@pytest.mark.asyncio
async def test_status_list_uses_one_connection_and_never_loads_event_payloads(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = Store(tmp_path / "state.sqlite3")
    for index in range(4):
        worker = store.create_worker(
            name=f"worker-{index}", provider=Provider.CODEX, workspace=str(tmp_path)
        )
        store.append_event(worker.id, "assistant.delta", {"index": index})

    selects: list[str] = []
    connection_count = 0
    original_connect = store._connect

    def traced_connect():
        nonlocal connection_count
        connection_count += 1
        connection = original_connect()
        connection.set_trace_callback(
            lambda query: (
                selects.append(query) if query.lstrip().upper().startswith("SELECT") else None
            )
        )
        return connection

    def unexpected_events(*args, **kwargs):
        raise AssertionError("list status must not load events")

    monkeypatch.setattr(store, "_connect", traced_connect)
    monkeypatch.setattr(store, "events", unexpected_events)

    result = await Supervisor(store, FakeFactory()).status()

    assert len(result["workers"]) == 4
    assert connection_count == 1
    assert len(selects) == 6
    assert all("payload_json" not in query for query in selects)


@pytest.mark.asyncio
async def test_named_status_keeps_full_record_and_uses_latest_event(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = Store(tmp_path / "state.sqlite3")
    worker = store.create_worker(name="named", provider=Provider.CODEX, workspace=str(tmp_path))
    message = store.accept_message(worker.id, MessageMode.AUTO, "body")
    latest = store.append_event(worker.id, "assistant.delta", {"text": "result"})

    def unexpected_events(*args, **kwargs):
        raise AssertionError("named status must use latest_event")

    monkeypatch.setattr(store, "events", unexpected_events)

    result = await Supervisor(store, FakeFactory()).status("named")

    record = result["workers"][0]
    assert result["worker"] == record["worker"]
    assert record["worker"]["id"] == worker.id
    assert [item["id"] for item in record["messages"]] == [message.id]
    assert "usage" in record
    assert "attribution" in record
    assert record["cursor"] == latest.id


@pytest.mark.asyncio
async def test_codex_failure_message_reaches_status_and_wait(tmp_path) -> None:
    supervisor = Supervisor(Store(tmp_path / "state.sqlite3"), FakeFactory())
    worker = supervisor.store.create_worker(
        name="bad-model", provider=Provider.CODEX, workspace=str(tmp_path)
    )
    payload = {"turn": {"error": {"message": "model is unavailable", "code": "bad_model"}}}

    event = await supervisor._record_provider_event(worker.id, "turn.failed", payload, None)
    status = await supervisor.status(worker.name)
    result = await supervisor.wait([worker.name])

    assert status["worker"]["state"] == WorkerState.FAILED
    assert status["worker"]["last_error"]["message"] == "model is unavailable"
    assert status["worker"]["last_error"]["turn"] == payload["turn"]
    assert status["workers"][0]["worker"] == status["worker"]
    assert result["workers"][worker.name]["message"] == "model is unavailable"
    assert result["workers"][worker.name]["event"] == event.to_dict()


@pytest.mark.asyncio
async def test_failure_without_message_does_not_invent_one(tmp_path) -> None:
    supervisor = Supervisor(Store(tmp_path / "state.sqlite3"), FakeFactory())
    worker = supervisor.store.create_worker(
        name="silent", provider=Provider.CODEX, workspace=str(tmp_path)
    )
    payload = {"turn": {"error": {"code": "bad_model"}}}

    await supervisor._record_provider_event(worker.id, "turn.failed", payload, None)
    status = await supervisor.status(worker.name)
    result = await supervisor.wait([worker.name])

    assert status["worker"]["last_error"] == payload
    assert "message" not in result["workers"][worker.name]


@dataclass
class EventDuringStartAdapter(FakeAdapter):
    terminal_turn_id: str | None = None
    ack_turn_id: str | None = None

    async def start(self, message: Any) -> DeliveryAck:
        self.starts.append(message.body)
        payload = {"active_turn_id": self.terminal_turn_id} if self.terminal_turn_id else {}
        await self.event_sink("turn.completed", payload, message.id)
        return DeliveryAck(
            accepted=True,
            result=DeliveryResult.NEW_TURN,
            provider_session_id="provider-session-1",
            active_turn_id=self.ack_turn_id,
            provider_identity=({"active_turn_id": self.ack_turn_id} if self.ack_turn_id else {}),
            provider_ack={"method": "turn/start"},
        )


class EventDuringStartFactory:
    def __init__(self, *, terminal_turn_id: str | None, ack_turn_id: str | None) -> None:
        self.terminal_turn_id = terminal_turn_id
        self.ack_turn_id = ack_turn_id
        self.adapters: list[EventDuringStartAdapter] = []

    def create(self, worker: Worker, event_sink: object) -> EventDuringStartAdapter:
        adapter = EventDuringStartAdapter(
            worker,
            event_sink,
            terminal_turn_id=self.terminal_turn_id,
            ack_turn_id=self.ack_turn_id,
        )
        self.adapters.append(adapter)
        return adapter


@dataclass
class IdentityThenErrorAdapter(FakeAdapter):
    @property
    def identity(self) -> dict[str, Any]:
        return {
            "thread_id": "thread-before-error",
            "pid": 4242,
            "pid_marker": "owned-marker",
        }

    async def start(self, message: Any) -> DeliveryAck:
        del message
        raise RuntimeError("connection closed after write")


class IdentityThenErrorFactory(FakeFactory):
    def create(self, worker: Worker, event_sink: object) -> IdentityThenErrorAdapter:
        adapter = IdentityThenErrorAdapter(worker, event_sink)
        self.adapters.append(adapter)
        return adapter


@pytest.mark.asyncio
async def test_supervisor_restart_preserves_events_and_marks_inflight_ambiguous(tmp_path) -> None:
    database = tmp_path / "state.sqlite3"
    store = Store(database)
    worker = store.create_worker(
        name="restartable", provider=Provider.CODEX, workspace=str(tmp_path)
    )
    store.update_worker(worker.id, provider_session_id="thread-existing")
    store.append_event(worker.id, "assistant.output", {"text": "partial"})
    message = store.accept_message(worker.id, MessageMode.AUTO, "uncertain")
    store.mark_delivering(message.id)

    restarted = Supervisor(Store(database), FakeFactory())
    ambiguous = await restarted.initialize()

    assert [item.id for item in ambiguous] == [message.id]
    assert restarted.store.get_worker(worker.id).state is WorkerState.INTERRUPTED
    assert restarted.store.get_worker(worker.id).provider_session_id == "thread-existing"
    assert [
        event.payload
        for event in restarted.store.events(worker.id)
        if event.kind == "assistant.output"
    ] == [{"text": "partial"}]
    assert restarted.store.get_message(message.id).state is DeliveryState.AMBIGUOUS


@pytest.mark.asyncio
async def test_wait_all_keeps_success_when_other_worker_fails(tmp_path) -> None:
    store = Store(tmp_path / "state.sqlite3")
    good = store.create_worker(name="good", provider=Provider.CODEX, workspace=str(tmp_path))
    bad = store.create_worker(name="bad", provider=Provider.CLAUDE, workspace=str(tmp_path))
    good_event = store.append_event(good.id, "turn.completed", {"result": "usable"})
    bad_event = store.append_event(bad.id, "turn.failed", {"error": "boom"})

    result = await Supervisor(store, FakeFactory()).wait([good.name, bad.name], timeout=0.01)

    assert result["timed_out"] is False
    assert result["workers"]["good"]["outcome"] == "completed"
    assert result["workers"]["good"]["event"]["id"] == good_event.id
    assert result["workers"]["bad"]["outcome"] == "failed"
    assert result["workers"]["bad"]["event"]["id"] == bad_event.id
    assert store.get_event(good_event.id).payload == {"result": "usable"}


@pytest.mark.asyncio
async def test_wait_all_keeps_success_when_other_worker_times_out(tmp_path) -> None:
    store = Store(tmp_path / "state.sqlite3")
    good = store.create_worker(name="good", provider=Provider.CODEX, workspace=str(tmp_path))
    slow = store.create_worker(name="slow", provider=Provider.CLAUDE, workspace=str(tmp_path))
    store.append_event(good.id, "turn.completed", {"result": "usable"})

    result = await Supervisor(store, FakeFactory()).wait([good.name, slow.name], timeout=0.001)

    assert result["timed_out"] is True
    assert result["workers"]["good"]["outcome"] == "completed"
    assert result["workers"]["slow"]["outcome"] == "timed_out"
    assert not any(event.kind.startswith("turn.") for event in store.events(slow.id))


@pytest.mark.asyncio
async def test_wait_records_dead_running_provider_as_failed(tmp_path) -> None:
    factory = FakeFactory()
    supervisor = Supervisor(Store(tmp_path / "state.sqlite3"), factory)
    spawned = await supervisor.spawn(
        name="dead", provider=Provider.CODEX, workspace=str(tmp_path), prompt="work"
    )
    worker_id = spawned["worker"]["id"]
    turn_id = supervisor.store.get_worker(worker_id).active_turn_id
    factory.adapters[0].alive_result = False

    result = await supervisor.wait([worker_id], timeout=1.0)

    failed = supervisor.store.get_worker(worker_id)
    event = supervisor.store.latest_event(worker_id, kind="provider.exited")
    assert result["timed_out"] is False
    assert result["workers"]["dead"]["outcome"] == "failed"
    assert result["workers"]["dead"]["state"] is WorkerState.FAILED
    assert event is not None
    assert event.payload["active_turn_id"] == turn_id
    assert failed.state is WorkerState.FAILED
    assert failed.last_error == event.payload
    await supervisor.close()


@pytest.mark.asyncio
async def test_wait_does_not_probe_dead_idle_provider(tmp_path) -> None:
    factory = FakeFactory()
    supervisor = Supervisor(Store(tmp_path / "state.sqlite3"), factory, idle_provider_lease=10.0)
    spawned = await supervisor.spawn(
        name="idle", provider=Provider.CODEX, workspace=str(tmp_path), prompt="work"
    )
    worker_id = spawned["worker"]["id"]
    active_turn_id = supervisor.store.get_worker(worker_id).active_turn_id
    await supervisor._record_provider_event(
        worker_id, "turn.completed", {"active_turn_id": active_turn_id}, None
    )
    factory.adapters[0].alive_result = False

    result = await supervisor.wait([worker_id], timeout=0.01)

    assert result["workers"]["idle"]["outcome"] == "completed"
    assert supervisor.store.get_worker(worker_id).state is WorkerState.IDLE
    assert supervisor.store.latest_event(worker_id, kind="provider.exited") is None
    assert factory.adapters[0].alive_calls == 0
    await supervisor.close()


@pytest.mark.asyncio
async def test_oversized_completed_event_moves_worker_to_idle(tmp_path) -> None:
    store = Store(tmp_path / "state.sqlite3")
    worker = store.create_worker(name="large", provider=Provider.CODEX, workspace=str(tmp_path))
    store.update_worker(worker.id, state=WorkerState.RUNNING, active_turn_id="turn-1")
    supervisor = Supervisor(store, FakeFactory())

    event = await supervisor._record_provider_event(
        worker.id,
        "turn.completed",
        {
            "active_turn_id": "turn-1",
            "status": "completed",
            "output": "x" * (MAX_EVENT_BYTES + 1),
        },
        None,
    )

    assert store.get_worker(worker.id).state is WorkerState.IDLE
    assert event.payload["active_turn_id"] == "turn-1"
    assert "daemond_truncated" in event.payload
    await supervisor.close()


@pytest.mark.asyncio
async def test_wait_leaves_live_running_provider_pending(tmp_path) -> None:
    factory = FakeFactory()
    supervisor = Supervisor(Store(tmp_path / "state.sqlite3"), factory)
    spawned = await supervisor.spawn(
        name="live", provider=Provider.CODEX, workspace=str(tmp_path), prompt="work"
    )
    worker_id = spawned["worker"]["id"]

    result = await supervisor.wait([worker_id], timeout=0.01)

    assert result["timed_out"] is True
    assert result["workers"]["live"]["outcome"] == "timed_out"
    assert supervisor.store.get_worker(worker_id).state is WorkerState.RUNNING
    assert supervisor.store.latest_event(worker_id, kind="provider.exited") is None
    assert factory.adapters[0].alive_calls == 1
    await supervisor.close()


@pytest.mark.asyncio
async def test_wait_skips_liveness_probe_while_delivery_lock_is_held(tmp_path) -> None:
    factory = FakeFactory()
    supervisor = Supervisor(Store(tmp_path / "state.sqlite3"), factory)
    spawned = await supervisor.spawn(
        name="delivering", provider=Provider.CODEX, workspace=str(tmp_path), prompt="work"
    )
    worker_id = spawned["worker"]["id"]
    factory.adapters[0].alive_result = False
    lock = supervisor._locks[worker_id]
    await lock.acquire()

    try:
        result = await asyncio.wait_for(supervisor.wait([worker_id], timeout=0.01), timeout=0.5)
    finally:
        lock.release()

    assert result["timed_out"] is True
    assert supervisor.store.get_worker(worker_id).state is WorkerState.RUNNING
    assert factory.adapters[0].alive_calls == 0
    await supervisor.close()


@pytest.mark.asyncio
async def test_wait_finds_terminal_event_after_more_than_one_page(tmp_path) -> None:
    store = Store(tmp_path / "state.sqlite3")
    worker = store.create_worker(name="verbose", provider=Provider.CODEX, workspace=str(tmp_path))
    store.append_event(worker.id, "worker.running", {"active_turn_id": "turn-1"})
    store.update_worker(worker.id, state=WorkerState.RUNNING, active_turn_id="turn-1")
    for index in range(1001):
        store.append_event(worker.id, "assistant.delta", {"index": index})
    terminal = store.append_event(worker.id, "turn.completed", {"active_turn_id": "turn-1"})
    store.update_worker(worker.id, state=WorkerState.IDLE, active_turn_id=None)

    result = await Supervisor(store, FakeFactory()).wait([worker.name], timeout=0.01)

    assert result["timed_out"] is False
    assert result["workers"]["verbose"]["outcome"] == "completed"
    assert result["workers"]["verbose"]["event"]["id"] == terminal.id
    assert result["workers"]["verbose"]["cursor"] == terminal.id


@pytest.mark.asyncio
async def test_recv_pages_large_events_by_bytes(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr("daemond.supervisor.MAX_RESULT_BYTES", 1_000)
    store = Store(tmp_path / "state.sqlite3")
    worker = store.create_worker(name="verbose", provider=Provider.CODEX, workspace=str(tmp_path))
    for index in range(4):
        store.append_event(worker.id, "provider.raw", {"index": index, "raw": "x" * 700})
    expected = [event.id for event in store.events(worker.id)]
    supervisor = Supervisor(store, FakeFactory())

    first = await supervisor.recv(worker.id, limit=10)

    assert 0 < len(first["events"]) < len(expected)
    assert first["has_more"] is True
    received: list[int] = []
    page = first
    while True:
        received.extend(event["id"] for event in page["events"])
        if not page["has_more"]:
            break
        page = await supervisor.recv(worker.id, after=page["cursor"], limit=10)

    assert received == expected
    assert page["has_more"] is False

    monkeypatch.setattr("daemond.supervisor.MAX_RESULT_BYTES", 1)
    oversized = store.append_event(worker.id, "provider.raw", {"raw": "y" * 2_000})

    last = await supervisor.recv(worker.id, after=page["cursor"], limit=10)

    assert [event["id"] for event in last["events"]] == [oversized.id]
    assert last["cursor"] == oversized.id
    assert last["has_more"] is False


@pytest.mark.asyncio
async def test_history_pages_large_events_by_bytes(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr("daemond.supervisor.MAX_RESULT_BYTES", 1_000)
    store = Store(tmp_path / "state.sqlite3")
    worker = store.create_worker(name="verbose", provider=Provider.CODEX, workspace=str(tmp_path))
    for _ in range(3):
        store.append_event(worker.id, "provider.raw", {"raw": "x" * 700})
    expected = [event.id for event in store.events(worker.id)]
    supervisor = Supervisor(store, FakeFactory())

    first = await supervisor.history(worker.id, limit=10)

    assert 0 < len(first["events"]) < len(expected)
    assert first["has_more"] is True
    received: list[int] = []
    page = first
    while True:
        received.extend(event["id"] for event in page["events"])
        if not page["has_more"]:
            break
        page = await supervisor.history(worker.id, after=page["cursor"], limit=10)

    assert received == expected
    assert page["has_more"] is False


@pytest.mark.asyncio
async def test_stop_is_resumable_and_later_send_reuses_provider_identity(tmp_path) -> None:
    factory = FakeFactory()
    supervisor = Supervisor(Store(tmp_path / "state.sqlite3"), factory)
    spawned = await supervisor.spawn(
        name="resumable", provider=Provider.CODEX, workspace=str(tmp_path), prompt="first"
    )
    worker_id = spawned["worker"]["id"]
    assert supervisor.store.get_worker(worker_id).provider_session_id == "provider-session-1"

    stopped = await supervisor.stop(worker_id)

    assert stopped.state is WorkerState.STOPPED
    assert stopped.provider_session_id == "provider-session-1"
    assert factory.adapters[0].stopped is True
    delivered = await supervisor.send(worker_id, "continue", MessageMode.AUTO)
    resumed = supervisor.store.get_worker(worker_id)
    assert delivered.result is DeliveryResult.NEW_TURN
    assert resumed.state is WorkerState.RUNNING
    assert resumed.provider_session_id == "provider-session-1"
    assert len(factory.adapters) == 2
    assert factory.adapters[1].worker.provider_session_id == "provider-session-1"


@pytest.mark.asyncio
async def test_stop_during_active_turn_records_interruption(tmp_path) -> None:
    supervisor = Supervisor(Store(tmp_path / "state.sqlite3"), FakeFactory())
    spawned = await supervisor.spawn(
        name="interrupted", provider=Provider.CODEX, workspace=str(tmp_path), prompt="work"
    )
    worker_id = spawned["worker"]["id"]
    turn_id = supervisor.store.get_worker(worker_id).active_turn_id

    stopped = await supervisor.stop(worker_id)

    event = supervisor.store.latest_event(worker_id, kind="turn.interrupted")
    assert event is not None
    assert event.payload == {"reason": "explicit_stop", "active_turn_id": turn_id}
    assert stopped.state is WorkerState.STOPPED
    assert stopped.active_turn_id is None
    assert stopped.last_error is None
    latest = supervisor.store.latest_event(worker_id)
    assert latest is not None
    assert event.id < latest.id
    await supervisor.close()


@pytest.mark.asyncio
async def test_wait_returns_stopped_for_explicit_stop_without_active_turn(tmp_path) -> None:
    supervisor = Supervisor(Store(tmp_path / "state.sqlite3"), FakeFactory())
    spawned = await supervisor.spawn(
        name="stopped", provider=Provider.CODEX, workspace=str(tmp_path), prompt="work"
    )
    worker_id = spawned["worker"]["id"]
    turn_id = supervisor.store.get_worker(worker_id).active_turn_id
    await supervisor._record_provider_event(
        worker_id, "turn.completed", {"active_turn_id": turn_id}, None
    )
    latest = supervisor.store.latest_event(worker_id)
    assert latest is not None
    boundary = latest.id
    await supervisor.stop(worker_id)

    result = await supervisor.wait([worker_id], after=boundary, timeout=0.1)

    assert result["timed_out"] is False
    assert result["workers"]["stopped"]["outcome"] == "stopped"
    assert result["workers"]["stopped"]["event"] is None
    assert supervisor.store.get_worker(worker_id).last_error is None
    await supervisor.close()


@pytest.mark.asyncio
async def test_old_terminal_during_start_does_not_suppress_replacement(tmp_path) -> None:
    factory = EventDuringStartFactory(terminal_turn_id="old-turn", ack_turn_id="new-turn")
    supervisor = Supervisor(Store(tmp_path / "state.sqlite3"), factory)
    worker = supervisor.store.create_worker(
        name="race", provider=Provider.CODEX, workspace=str(tmp_path)
    )
    supervisor.store.update_worker(worker.id, state=WorkerState.RUNNING, active_turn_id="old-turn")

    delivered = await supervisor.send(worker.id, "replacement", MessageMode.INTERRUPT)

    current = supervisor.store.get_worker(worker.id)
    assert delivered.state is DeliveryState.DELIVERED
    assert current.state is WorkerState.RUNNING
    assert current.active_turn_id == "new-turn"
    assert supervisor.store.latest_event(worker.id, kind="worker.running") is not None
    await supervisor.close()


@pytest.mark.asyncio
async def test_fast_terminal_new_turn_remains_terminal(tmp_path) -> None:
    factory = EventDuringStartFactory(terminal_turn_id="new-turn", ack_turn_id=None)
    supervisor = Supervisor(Store(tmp_path / "state.sqlite3"), factory)
    worker = supervisor.store.create_worker(
        name="fast", provider=Provider.CODEX, workspace=str(tmp_path)
    )

    await supervisor.send(worker.id, "quick")

    current = supervisor.store.get_worker(worker.id)
    assert current.state is WorkerState.IDLE
    assert current.active_turn_id is None
    assert supervisor.store.latest_event(worker.id, kind="worker.running") is None
    await supervisor.close()


@pytest.mark.asyncio
async def test_initialize_delivers_queued_message_for_idle_worker(tmp_path) -> None:
    database = tmp_path / "state.sqlite3"
    store = Store(database)
    worker = store.create_worker(name="queued", provider=Provider.CODEX, workspace=str(tmp_path))
    message = store.accept_message(worker.id, MessageMode.NEXT, "later")
    store.finish_message(message.id, state=DeliveryState.QUEUED, result=DeliveryResult.QUEUED)
    factory = FakeFactory()
    restarted = Supervisor(Store(database), factory)

    await restarted.initialize()
    for _ in range(20):
        if restarted.store.get_message(message.id).state is DeliveryState.DELIVERED:
            break
        await asyncio.sleep(0)

    assert restarted.store.get_message(message.id).state is DeliveryState.DELIVERED
    assert factory.adapters[0].starts == ["later"]
    await restarted.close()


@pytest.mark.asyncio
async def test_wait_default_ignores_terminal_before_latest_running(tmp_path) -> None:
    supervisor = Supervisor(Store(tmp_path / "state.sqlite3"), FakeFactory())
    spawned = await supervisor.spawn(
        name="turns", provider=Provider.CODEX, workspace=str(tmp_path), prompt="first"
    )
    worker_id = spawned["worker"]["id"]
    current = supervisor.store.get_worker(worker_id)
    await supervisor._record_provider_event(
        worker_id,
        "turn.completed",
        {"active_turn_id": current.active_turn_id},
        None,
    )
    await supervisor.send(worker_id, "second")

    result = await supervisor.wait([worker_id], timeout=0.001)

    assert result["timed_out"] is True
    assert result["workers"]["turns"]["outcome"] == "timed_out"
    explicit = await supervisor.wait([worker_id], after=0, timeout=0.001)
    assert explicit["workers"]["turns"]["outcome"] == "timed_out"
    await supervisor.close()


@pytest.mark.asyncio
async def test_wait_ignores_old_terminal_after_replacement_started(tmp_path) -> None:
    supervisor = Supervisor(Store(tmp_path / "state.sqlite3"), FakeFactory())
    spawned = await supervisor.spawn(
        name="replacement", provider=Provider.CLAUDE, workspace=str(tmp_path), prompt="first"
    )
    worker_id = spawned["worker"]["id"]
    first_turn = supervisor.store.get_worker(worker_id).active_turn_id
    supervisor.store.update_worker(
        worker_id, state=WorkerState.RUNNING, active_turn_id="replacement-turn"
    )
    supervisor.store.append_event(
        worker_id, "worker.running", {"active_turn_id": "replacement-turn"}
    )
    await supervisor._record_provider_event(
        worker_id,
        "turn.completed",
        {"active_turn_id": first_turn},
        None,
    )

    result = await supervisor.wait([worker_id], timeout=0.001)

    assert result["timed_out"] is True
    assert result["workers"]["replacement"]["outcome"] == "timed_out"
    await supervisor.close()


@pytest.mark.asyncio
async def test_idle_provider_adapter_is_reaped_without_losing_identity(tmp_path) -> None:
    factory = FakeFactory()
    supervisor = Supervisor(Store(tmp_path / "state.sqlite3"), factory, idle_provider_lease=0.001)
    spawned = await supervisor.spawn(
        name="leased", provider=Provider.CODEX, workspace=str(tmp_path), prompt="work"
    )
    worker_id = spawned["worker"]["id"]
    active = supervisor.store.get_worker(worker_id)

    await supervisor._record_provider_event(
        worker_id,
        "turn.completed",
        {"active_turn_id": active.active_turn_id},
        None,
    )
    await asyncio.sleep(0.01)

    idle = supervisor.store.get_worker(worker_id)
    assert factory.adapters[0].stopped is True
    assert worker_id not in supervisor._adapters
    assert idle.state is WorkerState.IDLE
    assert idle.provider_session_id == "provider-session-1"
    await supervisor.send(worker_id, "resume")
    assert len(factory.adapters) == 2
    assert factory.adapters[1].worker.provider_session_id == "provider-session-1"
    await supervisor.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["turn.failed", "provider.exited"])
async def test_failed_provider_adapter_is_reaped(tmp_path, kind) -> None:
    factory = FakeFactory()
    supervisor = Supervisor(Store(tmp_path / "state.sqlite3"), factory, idle_provider_lease=0)
    spawned = await supervisor.spawn(
        name="leased", provider=Provider.CODEX, workspace=str(tmp_path), prompt="work"
    )
    worker_id = spawned["worker"]["id"]
    active = supervisor.store.get_worker(worker_id)

    try:
        await supervisor._record_provider_event(
            worker_id, kind, {"active_turn_id": active.active_turn_id}, None
        )
        await asyncio.sleep(0)

        assert supervisor.store.get_worker(worker_id).state is WorkerState.FAILED
        assert factory.adapters[0].stopped is True
        assert worker_id not in supervisor._adapters
    finally:
        await supervisor.close()


@pytest.mark.asyncio
async def test_ambiguous_delivery_persists_provider_identity_for_reconciliation(tmp_path) -> None:
    factory = IdentityThenErrorFactory()
    supervisor = Supervisor(Store(tmp_path / "state.sqlite3"), factory, idle_provider_lease=0)
    worker = supervisor.store.create_worker(
        name="uncertain", provider=Provider.CODEX, workspace=str(tmp_path)
    )

    delivered = await supervisor.send(worker.id, "start")
    await asyncio.sleep(0)

    current = supervisor.store.get_worker(worker.id)
    assert delivered.state is DeliveryState.AMBIGUOUS
    assert current.state is WorkerState.INTERRUPTED
    assert current.provider_session_id == "thread-before-error"
    assert current.provider_identity["pid"] == 4242
    assert current.provider_identity["pid_marker"] == "owned-marker"
    assert factory.adapters[0].stopped is False
    assert supervisor._adapters[worker.id] is factory.adapters[0]
    await supervisor.close()


@pytest.mark.asyncio
async def test_idle_reap_does_not_close_adapter_reused_by_replacement(tmp_path) -> None:
    factory = FakeFactory()
    supervisor = Supervisor(Store(tmp_path / "state.sqlite3"), factory, idle_provider_lease=0.005)
    spawned = await supervisor.spawn(
        name="race-lease", provider=Provider.CODEX, workspace=str(tmp_path), prompt="first"
    )
    worker_id = spawned["worker"]["id"]
    active = supervisor.store.get_worker(worker_id)
    adapter = factory.adapters[0]

    await supervisor._record_provider_event(
        worker_id,
        "turn.completed",
        {"active_turn_id": active.active_turn_id},
        None,
    )
    await supervisor.send(worker_id, "replacement")
    await asyncio.sleep(0.01)

    assert adapter.closed is False
    assert supervisor._adapters[worker_id] is adapter
    assert supervisor.store.get_worker(worker_id).state is WorkerState.RUNNING
    await supervisor.close()


@pytest.mark.asyncio
async def test_idle_timeout_stops_hung_running_worker(tmp_path) -> None:
    """A worker stuck in RUNNING with a dead provider still gets reaped."""
    factory = FakeFactory()
    supervisor = Supervisor(Store(tmp_path / "state.sqlite3"), factory, idle_timeout=0.01)
    spawned = await supervisor.spawn(
        name="hung", provider=Provider.CODEX, workspace=str(tmp_path), prompt="start"
    )
    worker_id = spawned["worker"]["id"]
    assert supervisor.store.get_worker(worker_id).state is WorkerState.RUNNING
    factory.adapters[0].alive_result = False

    await asyncio.sleep(0.05)

    worker = supervisor.store.get_worker(worker_id)
    assert worker.state is WorkerState.STOPPED
    assert factory.adapters[0].stopped is True
    kinds = [event.kind for event in supervisor.store.events(worker_id)]
    assert "worker.idle_timeout" in kinds
    await supervisor.close()


@pytest.mark.asyncio
async def test_idle_timeout_keeps_live_turn_and_rearms_for_later_exit(tmp_path) -> None:
    factory = FakeFactory()
    supervisor = Supervisor(Store(tmp_path / "state.sqlite3"), factory, idle_timeout=0.01)
    spawned = await supervisor.spawn(
        name="working", provider=Provider.CODEX, workspace=str(tmp_path), prompt="work"
    )
    worker_id = spawned["worker"]["id"]
    turn_id = supervisor.store.get_worker(worker_id).active_turn_id
    adapter = factory.adapters[0]

    await asyncio.sleep(0.035)

    worker = supervisor.store.get_worker(worker_id)
    assert worker.state is WorkerState.RUNNING
    assert worker.active_turn_id == turn_id
    assert adapter.stopped is False
    assert adapter.alive_calls >= 1
    assert supervisor.store.latest_event(worker_id, kind="worker.idle_timeout") is None
    assert worker_id in supervisor._idle_deadlines
    assert not supervisor._idle_tasks[worker_id].done()
    assert sum(1 for task in supervisor._background if not task.done()) == 1

    adapter.alive_result = False
    await asyncio.sleep(0.04)

    exited = supervisor.store.latest_event(worker_id, kind="provider.exited")
    assert supervisor.store.get_worker(worker_id).state is WorkerState.STOPPED
    assert adapter.stopped is True
    assert exited is not None
    # The stop must not overwrite the reason the worker was stopped.
    assert supervisor.store.get_worker(worker_id).last_error == exited.payload
    await supervisor.close()


@pytest.mark.asyncio
async def test_idle_timeout_treats_failed_probe_as_alive(tmp_path, monkeypatch) -> None:
    factory = FakeFactory()
    supervisor = Supervisor(Store(tmp_path / "state.sqlite3"), factory, idle_timeout=0.01)
    spawned = await supervisor.spawn(
        name="uncertain", provider=Provider.CODEX, workspace=str(tmp_path), prompt="work"
    )
    worker_id = spawned["worker"]["id"]

    async def failed_probe() -> bool:
        raise RuntimeError("probe failed")

    monkeypatch.setattr(factory.adapters[0], "alive", failed_probe)
    await asyncio.sleep(0.035)

    assert supervisor.store.get_worker(worker_id).state is WorkerState.RUNNING
    assert supervisor.store.get_worker(worker_id).active_turn_id is not None
    assert factory.adapters[0].stopped is False
    assert supervisor.store.latest_event(worker_id, kind="provider.exited") is None
    assert supervisor.store.latest_event(worker_id, kind="worker.idle_timeout") is None
    await supervisor.close()


@pytest.mark.asyncio
async def test_idle_timeout_stops_inactive_turn_without_probe(tmp_path) -> None:
    factory = FakeFactory()
    supervisor = Supervisor(
        Store(tmp_path / "state.sqlite3"), factory, idle_timeout=0.01, idle_provider_lease=10.0
    )
    spawned = await supervisor.spawn(
        name="finished", provider=Provider.CODEX, workspace=str(tmp_path), prompt="work"
    )
    worker_id = spawned["worker"]["id"]
    turn_id = supervisor.store.get_worker(worker_id).active_turn_id
    await supervisor._record_provider_event(
        worker_id, "turn.completed", {"active_turn_id": turn_id}, None
    )

    await asyncio.sleep(0.04)

    assert supervisor.store.get_worker(worker_id).state is WorkerState.STOPPED
    assert factory.adapters[0].stopped is True
    assert factory.adapters[0].alive_calls == 0
    assert supervisor.store.latest_event(worker_id, kind="worker.idle_timeout") is not None
    await supervisor.close()


@pytest.mark.asyncio
async def test_idle_timeout_fails_active_turn_before_stopping_worker(tmp_path) -> None:
    factory = FakeFactory()
    supervisor = Supervisor(Store(tmp_path / "state.sqlite3"), factory, idle_timeout=0.01)
    spawned = await supervisor.spawn(
        name="timed-out-turn", provider=Provider.CODEX, workspace=str(tmp_path), prompt="work"
    )
    worker_id = spawned["worker"]["id"]
    turn_id = supervisor.store.get_worker(worker_id).active_turn_id
    factory.adapters[0].alive_result = False

    await asyncio.sleep(0.05)

    events = supervisor.store.events(worker_id)
    failure = next(event for event in events if event.kind == "provider.exited")
    stopped = next(event for event in events if event.kind == "worker.stopped")
    worker = supervisor.store.get_worker(worker_id)
    assert failure.payload["active_turn_id"] == turn_id
    assert failure.id < stopped.id
    assert worker.state is WorkerState.STOPPED
    assert worker.last_error == failure.payload
    await supervisor.close()


@pytest.mark.asyncio
async def test_wait_blocked_on_idle_timeout_returns_failed(tmp_path) -> None:
    factory = FakeFactory()
    supervisor = Supervisor(Store(tmp_path / "state.sqlite3"), factory, idle_timeout=0.02)
    spawned = await supervisor.spawn(
        name="waiting", provider=Provider.CODEX, workspace=str(tmp_path), prompt="work"
    )
    worker_id = spawned["worker"]["id"]
    factory.adapters[0].alive_result = False
    supervisor._last_liveness_probe[worker_id] = asyncio.get_running_loop().time()
    wait_task = asyncio.create_task(supervisor.wait([worker_id], timeout=1.0))
    await asyncio.sleep(0)

    result = await asyncio.wait_for(wait_task, timeout=0.5)

    assert result["timed_out"] is False
    assert result["workers"]["waiting"]["outcome"] == "failed"
    assert result["workers"]["waiting"]["event"]["kind"] == "provider.exited"
    assert result["workers"]["waiting"]["state"] is WorkerState.STOPPED
    await supervisor.close()


@pytest.mark.asyncio
async def test_idle_timeout_reset_by_activity(tmp_path) -> None:
    """A provider event pushes the deadline out instead of letting a stale one fire."""
    factory = FakeFactory()
    supervisor = Supervisor(Store(tmp_path / "state.sqlite3"), factory, idle_timeout=0.1)
    spawned = await supervisor.spawn(
        name="chatty", provider=Provider.CODEX, workspace=str(tmp_path), prompt="start"
    )
    worker_id = spawned["worker"]["id"]

    for _ in range(4):
        await asyncio.sleep(0.02)
        await supervisor._record_provider_event(worker_id, "assistant.delta", {}, None)

    assert supervisor.store.get_worker(worker_id).state is WorkerState.RUNNING
    assert factory.adapters[0].stopped is False
    await supervisor.close()


@pytest.mark.asyncio
async def test_idle_timeout_stop_is_resumable(tmp_path) -> None:
    factory = FakeFactory()
    supervisor = Supervisor(Store(tmp_path / "state.sqlite3"), factory, idle_timeout=0.01)
    spawned = await supervisor.spawn(
        name="resumable-timeout", provider=Provider.CODEX, workspace=str(tmp_path), prompt="start"
    )
    worker_id = spawned["worker"]["id"]
    factory.adapters[0].alive_result = False

    await asyncio.sleep(0.05)
    assert supervisor.store.get_worker(worker_id).state is WorkerState.STOPPED

    delivered = await supervisor.send(worker_id, "continue")
    resumed = supervisor.store.get_worker(worker_id)
    assert delivered.result is DeliveryResult.NEW_TURN
    assert resumed.state is WorkerState.RUNNING
    assert resumed.provider_session_id == "provider-session-1"
    assert len(factory.adapters) == 2
    assert factory.adapters[1].worker.provider_session_id == "provider-session-1"
    await supervisor.close()


@pytest.mark.asyncio
async def test_close_cancels_pending_idle_timers_without_stopping_worker(tmp_path) -> None:
    """Shutdown must not leave a dangling timer task or race a stop after close."""
    factory = FakeFactory()
    supervisor = Supervisor(Store(tmp_path / "state.sqlite3"), factory, idle_timeout=10.0)
    spawned = await supervisor.spawn(
        name="shutdown", provider=Provider.CODEX, workspace=str(tmp_path), prompt="start"
    )
    worker_id = spawned["worker"]["id"]

    await supervisor.close()

    assert supervisor._background == set()
    assert supervisor.store.get_worker(worker_id).state is WorkerState.RUNNING
    assert factory.adapters[0].stopped is False


@pytest.mark.asyncio
async def test_initialize_restarts_idle_timer_for_surviving_running_worker(tmp_path) -> None:
    """Workers loaded at startup are not exempt forever: the clock restarts."""
    database = tmp_path / "state.sqlite3"
    factory = FakeFactory()
    supervisor = Supervisor(Store(database), factory)
    spawned = await supervisor.spawn(
        name="restart-me", provider=Provider.CODEX, workspace=str(tmp_path), prompt="start"
    )
    worker_id = spawned["worker"]["id"]
    await supervisor.close()

    restarted_factory = FakeFactory()
    restarted = Supervisor(Store(database), restarted_factory, idle_timeout=0.01)
    await restarted.initialize()
    restarted_factory.adapters[0].alive_result = False

    await asyncio.sleep(0.05)

    assert restarted.store.get_worker(worker_id).state is WorkerState.STOPPED
    assert restarted_factory.adapters[0].stopped is True
    await restarted.close()


@pytest.mark.asyncio
async def test_idle_timeout_uses_one_timer_task_per_worker_under_event_burst(tmp_path) -> None:
    """A burst of provider events must not accumulate one sleeper per event."""
    factory = FakeFactory()
    supervisor = Supervisor(Store(tmp_path / "state.sqlite3"), factory, idle_timeout=10.0)
    spawned = await supervisor.spawn(
        name="bursty", provider=Provider.CODEX, workspace=str(tmp_path), prompt="start"
    )
    worker_id = spawned["worker"]["id"]

    for _ in range(200):
        await supervisor._record_provider_event(worker_id, "assistant.delta", {}, None)

    assert worker_id in supervisor._idle_tasks
    assert sum(1 for task in supervisor._background if not task.done()) <= 1
    await supervisor.close()


@pytest.mark.asyncio
async def test_idle_timeout_stops_live_adapter_of_failed_worker(tmp_path) -> None:
    factory = FakeFactory()
    supervisor = Supervisor(Store(tmp_path / "state.sqlite3"), factory, idle_timeout=0.02)
    spawned = await supervisor.spawn(
        name="crashed", provider=Provider.CODEX, workspace=str(tmp_path), prompt="start"
    )
    worker_id = spawned["worker"]["id"]

    await supervisor._record_provider_event(worker_id, "provider.failure", {}, None)
    assert supervisor.store.get_worker(worker_id).state is WorkerState.FAILED
    assert worker_id in supervisor._adapters

    await asyncio.sleep(0.06)

    worker = supervisor.store.get_worker(worker_id)
    assert worker.state is WorkerState.STOPPED
    assert factory.adapters[0].stopped is True
    kinds = [event.kind for event in supervisor.store.events(worker_id)]
    assert "worker.idle_timeout" in kinds
    await supervisor.close()


@pytest.mark.asyncio
async def test_idle_timeout_does_not_recreate_adapter_already_reaped(tmp_path) -> None:
    """The short idle_provider_lease reap already removed the adapter; the
    longer idle_timeout must find nothing to stop instead of building a new
    one just to stop it again."""
    factory = FakeFactory()
    supervisor = Supervisor(
        Store(tmp_path / "state.sqlite3"), factory, idle_provider_lease=0.001, idle_timeout=0.03
    )
    spawned = await supervisor.spawn(
        name="already-reaped", provider=Provider.CODEX, workspace=str(tmp_path), prompt="start"
    )
    worker_id = spawned["worker"]["id"]
    active = supervisor.store.get_worker(worker_id)

    await supervisor._record_provider_event(
        worker_id, "turn.completed", {"active_turn_id": active.active_turn_id}, None
    )
    await asyncio.sleep(0.05)  # idle_provider_lease reaps first

    assert worker_id not in supervisor._adapters
    await asyncio.sleep(0.05)  # idle_timeout now elapses on an already-bare worker

    assert len(factory.adapters) == 1
    idle = supervisor.store.get_worker(worker_id)
    assert idle.state is WorkerState.IDLE
    kinds = [event.kind for event in supervisor.store.events(worker_id)]
    assert "worker.idle_timeout" not in kinds
    await supervisor.close()


@pytest.mark.asyncio
async def test_idle_timeout_reset_by_send_does_not_stop_replacement(tmp_path) -> None:
    """New activity just before expiry must extend the deadline in place,
    not race a stale wakeup into stopping the replacement turn."""
    factory = FakeFactory()
    supervisor = Supervisor(Store(tmp_path / "state.sqlite3"), factory, idle_timeout=0.15)
    spawned = await supervisor.spawn(
        name="replacement", provider=Provider.CODEX, workspace=str(tmp_path), prompt="start"
    )
    worker_id = spawned["worker"]["id"]

    await asyncio.sleep(0.1)
    await supervisor.send(worker_id, "keep going")
    await asyncio.sleep(0.1)

    assert supervisor.store.get_worker(worker_id).state is WorkerState.RUNNING
    assert factory.adapters[0].stopped is False
    await supervisor.close()


@dataclass
class StillRunningReconcileAdapter(FakeAdapter):
    async def reconcile(self) -> ReconcileResult:
        return ReconcileResult(state=WorkerState.RUNNING)


class StillRunningReconcileFactory:
    def __init__(self) -> None:
        self.adapters: list[StillRunningReconcileAdapter] = []

    def create(self, worker: Worker, event_sink: object) -> StillRunningReconcileAdapter:
        adapter = StillRunningReconcileAdapter(worker, event_sink)
        self.adapters.append(adapter)
        return adapter


@pytest.mark.asyncio
async def test_initialize_stops_live_adapter_of_worker_left_failed_at_shutdown(tmp_path) -> None:
    """A worker stored as FAILED at shutdown can still own a live process the
    idle_provider_lease reap never got to. Startup must find it through the
    persisted provider identity, not just RUNNING workers, and the timeout
    must eventually stop it without constructing a second adapter."""
    database = tmp_path / "state.sqlite3"
    seed_store = Store(database)
    worker = seed_store.create_worker(
        name="orphaned", provider=Provider.CODEX, workspace=str(tmp_path)
    )
    seed_store.update_worker(
        worker.id,
        state=WorkerState.FAILED,
        provider_identity={"pid": 4242, "thread_id": "thread-1"},
        provider_session_id="thread-1",
        last_error={"code": "ProviderError", "message": "boom"},
    )

    factory = StillRunningReconcileFactory()
    supervisor = Supervisor(Store(database), factory, idle_timeout=0.02)
    await supervisor.initialize()

    assert len(factory.adapters) == 1

    await asyncio.sleep(0.06)

    stopped = supervisor.store.get_worker(worker.id)
    assert stopped.state is WorkerState.STOPPED
    assert factory.adapters[0].stopped is True
    assert len(factory.adapters) == 1
    await supervisor.close()


@pytest.mark.asyncio
async def test_a_definite_provider_failure_is_recorded_as_failed(tmp_path) -> None:
    class FailingAdapter:
        capabilities = None

        async def start(self, message):
            raise ProviderError("tmux new-session -d failed", ambiguous=False)

        async def stop(self) -> None:
            return None

    supervisor = Supervisor(
        Store(tmp_path / "db.sqlite3"),
        lambda **kwargs: FailingAdapter(),
        idle_provider_lease=0,
    )
    worker = supervisor.store.create_worker(
        name="w1", provider=Provider.CLAUDE, workspace=str(tmp_path), config={}
    )

    message = await supervisor.send(worker.id, "hello")
    await asyncio.sleep(0)

    assert message.result is DeliveryResult.FAILED
    assert supervisor.store.get_worker(worker.id).state is WorkerState.FAILED
    assert worker.id not in supervisor._adapters
    await supervisor.close()


@pytest.mark.asyncio
async def test_codex_spawn_persists_reasoning_effort(tmp_path) -> None:
    supervisor = Supervisor(Store(tmp_path / "state.sqlite3"), FakeFactory())

    spawned = await supervisor.spawn(
        name="thinker",
        provider=Provider.CODEX,
        workspace=str(tmp_path),
        config={"model": "gpt-5.6-luna", "reasoning_effort": "xhigh"},
    )

    stored = supervisor.store.get_worker(spawned["worker"]["id"])
    assert stored.config["reasoning_effort"] == "xhigh"


@pytest.mark.asyncio
async def test_spawn_rejects_bad_reasoning_effort_before_creating_a_worker(tmp_path) -> None:
    store = Store(tmp_path / "state.sqlite3")
    supervisor = Supervisor(store, FakeFactory())

    with pytest.raises(ValueError, match="invalid reasoning_effort"):
        await supervisor.spawn(
            name="thinker",
            provider=Provider.CODEX,
            workspace=str(tmp_path),
            config={"reasoning_effort": "extreme"},
        )
    with pytest.raises(ValueError, match="invalid reasoning_effort for claude"):
        await supervisor.spawn(
            name="thinker",
            provider=Provider.CLAUDE,
            workspace=str(tmp_path),
            config={"reasoning_effort": "minimal"},
        )

    assert store.list_workers() == []


@pytest.mark.asyncio
async def test_spawn_rejects_empty_prompt_before_creating_a_worker(tmp_path) -> None:
    store = Store(tmp_path / "state.sqlite3")
    supervisor = Supervisor(store, FakeFactory())

    with pytest.raises(ValueError, match="message must not be empty"):
        await supervisor.spawn(
            name="worker", provider=Provider.CODEX, workspace=str(tmp_path), prompt=""
        )

    assert store.list_workers() == []

    spawned = await supervisor.spawn(
        name="worker", provider=Provider.CODEX, workspace=str(tmp_path), prompt="hello"
    )

    assert spawned["message"]["result"] == DeliveryResult.NEW_TURN.value
    await supervisor.close()


@pytest.mark.asyncio
async def test_spawn_rejects_trust_workspace_for_a_provider_that_ignores_it(tmp_path) -> None:
    """Codex has no trust screen, so accepting the flag would silently do nothing."""
    store = Store(tmp_path / "state.sqlite3")
    supervisor = Supervisor(store, FakeFactory())

    with pytest.raises(ValueError, match="trust_workspace is only supported for claude"):
        await supervisor.spawn(
            name="trusting",
            provider=Provider.CODEX,
            workspace=str(tmp_path),
            config={"trust_workspace": True},
        )

    assert store.list_workers() == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("provider", "limit", "error"),
    [
        (Provider.CODEX, 1000, "compact_tokens is only supported for claude"),
        (Provider.CLAUDE, -1, "compact_tokens must be a non-negative integer"),
        (Provider.CLAUDE, "400k", "compact_tokens must be a non-negative integer"),
    ],
)
async def test_spawn_rejects_a_compact_limit_the_worker_cannot_honor(
    tmp_path, provider, limit, error
) -> None:
    store = Store(tmp_path / "state.sqlite3")
    supervisor = Supervisor(store, FakeFactory())

    with pytest.raises(ValueError, match=error):
        await supervisor.spawn(
            name="compacting",
            provider=provider,
            workspace=str(tmp_path),
            config={"compact_tokens": limit},
        )

    assert store.list_workers() == []


@pytest.mark.asyncio
async def test_spawn_without_reasoning_effort_leaves_config_alone(tmp_path) -> None:
    supervisor = Supervisor(Store(tmp_path / "state.sqlite3"), FakeFactory())

    spawned = await supervisor.spawn(
        name="plain", provider=Provider.CODEX, workspace=str(tmp_path), config={"model": "gpt-5.6"}
    )

    assert spawned["worker"]["config"] == {"model": "gpt-5.6"}


async def _wait_arm_done(store: Store, arm_id: str) -> None:
    for _ in range(200):
        if store.get_arm(arm_id).state == "done":
            return
        await asyncio.sleep(0.01)
    raise AssertionError(f"arm did not finish: {store.get_arm(arm_id)}")


@pytest.mark.asyncio
async def test_arm_completes_once_with_environment(tmp_path) -> None:
    import json
    import sys

    store = Store(tmp_path / "state.sqlite3")
    supervisor = Supervisor(store, FakeFactory())
    worker = store.create_worker(name="worker", provider=Provider.CODEX, workspace=str(tmp_path))
    await supervisor.send(worker.id, "start")
    output = tmp_path / "env.json"
    script = tmp_path / "hook.py"
    script.write_text(
        "import json, os, sys\n"
        "with open(sys.argv[1], 'w') as f:\n"
        " json.dump({k: v for k, v in os.environ.items() if k.startswith('DAEMOND_')}, f)\n"
    )
    arm = await supervisor.arm(
        worker.id, [sys.executable, str(script), str(output)], str(tmp_path), 10
    )
    await supervisor._record_provider_event(worker.id, "turn.completed", {}, None)
    await _wait_arm_done(store, arm["id"])
    env = json.loads(output.read_text())
    assert env["DAEMOND_OUTCOME"] == "completed"
    assert env["DAEMOND_WORKER"] == worker.name
    assert env["DAEMOND_WORKER_ID"] == worker.id
    assert env["DAEMOND_ARM_ID"] == arm["id"]
    assert env["DAEMOND_QUEUED"] == "0"
    assert int(env["DAEMOND_EVENT_ID"]) > 0
    assert "DAEMOND_ERROR" not in env
    await supervisor._notify_events()
    await asyncio.sleep(0.02)
    assert store.get_arm(arm["id"]).state == "done"
    await supervisor.close()


@pytest.mark.asyncio
async def test_arm_waits_for_queued_turn_and_delivery_lock(tmp_path) -> None:
    import sys

    store = Store(tmp_path / "state.sqlite3")
    supervisor = Supervisor(store, FakeFactory())
    worker = store.create_worker(name="worker", provider=Provider.CODEX, workspace=str(tmp_path))
    await supervisor.send(worker.id, "first")
    output = tmp_path / "fired"
    arm = await supervisor.arm(
        worker.id,
        [
            sys.executable,
            "-c",
            "import pathlib,sys; pathlib.Path(sys.argv[1]).touch()",
            str(output),
        ],
        str(tmp_path),
        10,
    )
    queued = store.accept_message(worker.id, MessageMode.NEXT, "second")
    store.finish_message(queued.id, state=DeliveryState.QUEUED, result=DeliveryResult.QUEUED)
    lock = supervisor._locks[worker.id]
    await lock.acquire()
    delivery = asyncio.create_task(supervisor._deliver_accepted(queued.id))
    await supervisor._record_provider_event(worker.id, "turn.completed", {}, None)
    await asyncio.sleep(0.02)
    assert not output.exists()
    lock.release()
    await delivery
    await asyncio.sleep(0.02)
    assert not output.exists()
    await supervisor._record_provider_event(worker.id, "turn.completed", {}, None)
    await _wait_arm_done(store, arm["id"])
    assert output.exists()
    await supervisor.close()


@pytest.mark.asyncio
async def test_arm_failure_with_queue_and_stop(tmp_path) -> None:
    import sys

    store = Store(tmp_path / "state.sqlite3")
    supervisor = Supervisor(store, FakeFactory())
    worker = store.create_worker(name="failed", provider=Provider.CODEX, workspace=str(tmp_path))
    await supervisor.send(worker.id, "first")
    output = tmp_path / "failed.txt"
    code = (
        "import os,pathlib,sys; "
        "pathlib.Path(sys.argv[1]).write_text("
        "os.environ['DAEMOND_OUTCOME']+' '+"
        "os.environ['DAEMOND_QUEUED']+' '+"
        "os.environ['DAEMOND_ERROR'])"
    )
    arm = await supervisor.arm(
        worker.id, [sys.executable, "-c", code, str(output)], str(tmp_path), 10
    )
    queued = store.accept_message(worker.id, MessageMode.NEXT, "second")
    store.finish_message(queued.id, state=DeliveryState.QUEUED, result=DeliveryResult.QUEUED)
    await supervisor._record_provider_event(worker.id, "turn.failed", {"error": "bad"}, None)
    await _wait_arm_done(store, arm["id"])
    assert output.read_text() == "failed 1 bad"
    stopped = store.create_worker(name="stopped", provider=Provider.CODEX, workspace=str(tmp_path))
    await supervisor.send(stopped.id, "start")
    arm2 = await supervisor.arm(stopped.id, [sys.executable, "-c", "pass"], str(tmp_path), 10)
    await supervisor.stop(stopped.id)
    await _wait_arm_done(store, arm2["id"])
    assert store.get_arm(arm2["id"]).outcome == "stopped"
    await supervisor.close()


@pytest.mark.asyncio
async def test_arm_late_deadline_cancel_and_second_arm(tmp_path) -> None:
    import sys

    store = Store(tmp_path / "state.sqlite3")
    supervisor = Supervisor(store, FakeFactory())
    worker = store.create_worker(name="idle", provider=Provider.CODEX, workspace=str(tmp_path))
    output = tmp_path / "out"
    command = [
        sys.executable,
        "-c",
        "import pathlib,sys; pathlib.Path(sys.argv[1]).touch()",
        str(output),
    ]
    first = await supervisor.arm(worker.id, command, str(tmp_path), 10)
    await _wait_arm_done(store, first["id"])
    assert store.get_arm(first["id"]).outcome == "completed"
    assert (await supervisor.disarm(worker.id))["state"] == "done"
    await supervisor.send(worker.id, "running")
    output.unlink()
    await supervisor.arm(worker.id, command, str(tmp_path), 10)
    with pytest.raises(ValueError, match="live arm"):
        await supervisor.arm(worker.id, command, str(tmp_path), 10)
    assert (await supervisor.disarm(worker.id))["state"] == "cancelled"
    await supervisor._record_provider_event(worker.id, "turn.completed", {}, None)
    await asyncio.sleep(0.03)
    assert not output.exists()
    await supervisor.send(worker.id, "again")
    third = await supervisor.arm(worker.id, command, str(tmp_path), 0.02)
    await _wait_arm_done(store, third["id"])
    assert store.get_arm(third["id"]).outcome == "deadline"
    await supervisor._record_provider_event(worker.id, "turn.completed", {}, None)
    assert store.get_arm(third["id"]).outcome == "deadline"
    await supervisor.close()


@pytest.mark.asyncio
async def test_arm_nonzero_and_restart_recovery(tmp_path) -> None:
    import sys
    from datetime import UTC, datetime, timedelta

    store = Store(tmp_path / "state.sqlite3")
    supervisor = Supervisor(store, FakeFactory())
    worker = store.create_worker(name="worker", provider=Provider.CODEX, workspace=str(tmp_path))
    await supervisor.send(worker.id, "running")
    arm = await supervisor.arm(
        worker.id, [sys.executable, "-c", "raise SystemExit(7)"], str(tmp_path), 10
    )
    await supervisor._record_provider_event(worker.id, "turn.completed", {}, None)
    await _wait_arm_done(store, arm["id"])
    assert store.get_arm(arm["id"]).exit_code == 7
    assert store.get_worker(worker.id).state is WorkerState.IDLE
    await supervisor.close()

    due = store.create_arm(
        worker.id,
        [sys.executable, "-c", "pass"],
        str(tmp_path),
        (datetime.now(UTC) + timedelta(hours=1)).isoformat(),
    )
    store.settle_arm(due.id, "completed")
    running = store.create_arm(
        worker.id,
        [sys.executable, "-c", "pass"],
        str(tmp_path),
        (datetime.now(UTC) + timedelta(hours=1)).isoformat(),
    )
    store.settle_arm(running.id, "completed")
    store.start_arm_attempt(running.id)
    overdue = store.create_arm(
        worker.id,
        [sys.executable, "-c", "pass"],
        str(tmp_path),
        (datetime.now(UTC) - timedelta(seconds=1)).isoformat(),
    )
    restarted = Supervisor(store, FakeFactory())
    await restarted.initialize()
    for item in (due, running, overdue):
        await _wait_arm_done(store, item.id)
    assert store.get_arm(overdue.id).outcome == "deadline"
    await restarted.close()


@pytest.mark.asyncio
async def test_arm_does_not_fire_during_claimed_delivery(tmp_path) -> None:
    import sys

    started = asyncio.Event()
    release = asyncio.Event()

    class BlockingAdapter(FakeAdapter):
        async def start(self, message) -> DeliveryAck:
            if message.body == "second":
                started.set()
                await release.wait()
            return await super().start(message)

    class BlockingFactory:
        def create(self, worker: Worker, event_sink: object) -> BlockingAdapter:
            return BlockingAdapter(worker, event_sink)

    store = Store(tmp_path / "state.sqlite3")
    supervisor = Supervisor(store, BlockingFactory())
    worker = store.create_worker(name="worker", provider=Provider.CODEX, workspace=str(tmp_path))
    await supervisor.send(worker.id, "first")
    output = tmp_path / "out"
    command = [
        sys.executable,
        "-c",
        "import pathlib,sys; pathlib.Path(sys.argv[1]).touch()",
        str(output),
    ]
    arm = await supervisor.arm(worker.id, command, str(tmp_path), 10)
    queued = store.accept_message(worker.id, MessageMode.NEXT, "second")
    store.finish_message(queued.id, state=DeliveryState.QUEUED, result=DeliveryResult.QUEUED)
    await supervisor._record_provider_event(worker.id, "turn.completed", {}, None)
    await asyncio.wait_for(started.wait(), timeout=1)
    assert store.get_message(queued.id).state is DeliveryState.DELIVERING
    await supervisor._record_provider_event(worker.id, "turn.completed", {}, None)
    await asyncio.sleep(0.02)
    assert not output.exists()
    release.set()
    for _ in range(100):
        if store.get_message(queued.id).state is DeliveryState.DELIVERED:
            break
        await asyncio.sleep(0.01)
    assert store.get_arm(arm["id"]).state == "armed"
    await supervisor._record_provider_event(worker.id, "turn.completed", {}, None)
    await _wait_arm_done(store, arm["id"])
    await supervisor.close()


@pytest.mark.asyncio
async def test_arm_timeout_is_recorded_without_retry(tmp_path, monkeypatch) -> None:
    import time

    import daemond.supervisor as supervisor_module

    monkeypatch.setattr(supervisor_module, "ARM_COMMAND_TIMEOUT_SECONDS", 0.02)
    store = Store(tmp_path / "state.sqlite3")
    supervisor = Supervisor(store, FakeFactory())
    worker = store.create_worker(name="worker", provider=Provider.CODEX, workspace=str(tmp_path))
    await supervisor.send(worker.id, "running")
    arm = await supervisor.arm(
        worker.id, ["/bin/sh", "-c", "echo before-timeout; sleep 10 & wait"], str(tmp_path), 10
    )
    started = time.monotonic()
    await supervisor._record_provider_event(worker.id, "turn.completed", {}, None)
    await _wait_arm_done(store, arm["id"])
    assert time.monotonic() - started < 2
    finished = store.get_arm(arm["id"])
    assert finished.error_json is not None
    assert finished.error_json["code"] == "timeout"
    assert "before-timeout" in (finished.output or "")
    started_at = finished.attempt_started_at
    await supervisor._notify_events()
    await asyncio.sleep(0.03)
    assert store.get_arm(arm["id"]).attempt_started_at == started_at
    assert store.get_worker(worker.id).state is WorkerState.IDLE
    await supervisor.close()


@pytest.mark.asyncio
async def test_arm_shutdown_kills_command_group(tmp_path) -> None:
    import os

    store = Store(tmp_path / "state.sqlite3")
    supervisor = Supervisor(store, FakeFactory())
    worker = store.create_worker(name="worker", provider=Provider.CODEX, workspace=str(tmp_path))
    pid_file = tmp_path / "hook.pid"
    arm = await supervisor.arm(
        worker.id,
        ["/bin/sh", "-c", 'echo "$$" > "$1"; sleep 10 & wait', "sh", str(pid_file)],
        str(tmp_path),
        10,
    )
    for _ in range(100):
        if pid_file.exists():
            break
        await asyncio.sleep(0.01)
    assert pid_file.exists()
    pid = int(pid_file.read_text().strip())
    await supervisor.close()
    assert store.get_arm(arm["id"]).state == "running"
    with pytest.raises(ProcessLookupError):
        os.kill(pid, 0)


@pytest.mark.asyncio
async def test_arm_cancel_wins_before_due_execution(tmp_path) -> None:
    import sys

    store = Store(tmp_path / "state.sqlite3")
    supervisor = Supervisor(store, FakeFactory())
    worker = store.create_worker(name="worker", provider=Provider.CODEX, workspace=str(tmp_path))
    await supervisor.send(worker.id, "running")
    output = tmp_path / "ran"
    arm = await supervisor.arm(
        worker.id,
        [
            sys.executable,
            "-c",
            "import pathlib,sys; pathlib.Path(sys.argv[1]).touch()",
            str(output),
        ],
        str(tmp_path),
        10,
    )
    supervisor._settle_arm(store.get_arm(arm["id"]), "completed")
    assert store.get_arm(arm["id"]).state == "due"
    cancelled = await supervisor.disarm(worker.id)
    assert cancelled["state"] == "cancelled"
    await asyncio.sleep(0.05)
    assert store.get_arm(arm["id"]).state == "cancelled"
    assert not output.exists()
    await supervisor.close()


@pytest.mark.asyncio
async def test_arm_output_is_bounded_while_reading(tmp_path) -> None:
    import sys

    store = Store(tmp_path / "state.sqlite3")
    supervisor = Supervisor(store, FakeFactory())
    worker = store.create_worker(name="worker", provider=Provider.CODEX, workspace=str(tmp_path))
    arm = await supervisor.arm(
        worker.id,
        [
            sys.executable,
            "-c",
            "import os; os.write(1, b'A' * 3000000); os.write(2, b'B' * 3000000)",
        ],
        str(tmp_path),
        10,
    )
    await _wait_arm_done(store, arm["id"])
    finished = store.get_arm(arm["id"])
    assert finished.exit_code == 0
    assert finished.output is not None
    assert len(finished.output) <= 4096
    assert finished.output.endswith("B" * 100)
    await supervisor.close()


@pytest.mark.asyncio
async def test_execute_arm_uses_caller_path_and_user_bins(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_home, extra_bin, dump = tmp_path / "home", tmp_path / "caller-bin", tmp_path / "dump.sh"
    dump.write_text('#!/bin/sh\nprintf "%s" "$PATH" > "$1"\n')
    dump.chmod(0o755)
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: fake_home))
    monkeypatch.setenv("PATH", "/usr/bin:/bin")
    store = Store(tmp_path / "state.sqlite3")
    supervisor = Supervisor(store, FakeFactory())
    try:
        out_c, out_d = tmp_path / "c.out", tmp_path / "d.out"
        spec = {"argv": [str(dump), str(out_c)], "cwd": str(tmp_path), "path": str(extra_bin)}
        spawned = await supervisor.spawn(
            name="w", provider=Provider.CODEX, workspace=str(tmp_path), arm=spec
        )
        wid = spawned["worker"]["id"]
        with pytest.raises(ValueError, match="arm path"):
            await supervisor.arm(wid, [str(dump)], str(tmp_path), 10, path="/a\0/b")
        await _wait_arm_done(store, spawned["arm"]["id"])
        bins = f"{fake_home / '.local' / 'bin'}:{fake_home / '.bin'}"
        assert out_c.read_text() == f"{extra_bin}:{bins}:/usr/bin:/bin"
        second = await supervisor.arm(wid, [str(dump), str(out_d)], str(tmp_path), 10)
        await _wait_arm_done(store, second["id"])
        assert out_d.read_text() == f"{bins}:/usr/bin:/bin"
    finally:
        await supervisor.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("complete_during_send", [False, True])
async def test_definite_delivery_failure_queues_a_running_workers_followup(
    tmp_path, complete_during_send
) -> None:
    from types import SimpleNamespace

    error = "provider refused steer during compaction"

    class RefusingSteerAdapter(FakeAdapter):
        capabilities = SimpleNamespace(live_steer=True)
        refused = False

        async def steer(self, message):
            if message.body == "follow-up" and not self.refused:
                self.refused = True
                if complete_during_send:
                    await self.event_sink("turn.completed", {"active_turn_id": "turn-1"})
                raise ProviderError(error, ambiguous=False)
            return await super().steer(message)

    class RefusingSteerFactory(FakeFactory):
        def create(self, worker, event_sink):
            adapter = RefusingSteerAdapter(worker, event_sink)
            self.adapters.append(adapter)
            return adapter

    factory = RefusingSteerFactory()
    supervisor = Supervisor(Store(tmp_path / "state.sqlite3"), factory, idle_provider_lease=0)
    try:
        spawned = await supervisor.spawn(
            name="claude", provider="claude", workspace=str(tmp_path), prompt="first"
        )
        worker_id = spawned["worker"]["id"]
        adapter = factory.adapters[0]

        queued = await supervisor.send(worker_id, "follow-up")

        assert queued.state is DeliveryState.QUEUED
        assert queued.result is DeliveryResult.QUEUED
        assert queued.provider_ack == {"reason": error}
        if not complete_during_send:
            worker = supervisor.store.get_worker(worker_id)
            assert worker.state is WorkerState.RUNNING
            assert worker.active_turn_id == "turn-1"
            assert not adapter.stopped
            await adapter.event_sink("turn.completed", {"active_turn_id": "turn-1"})
        for _ in range(50):
            if supervisor.store.get_message(queued.id).state is DeliveryState.DELIVERED:
                break
            await asyncio.sleep(0.01)
        assert supervisor.store.get_message(queued.id).state is DeliveryState.DELIVERED
        assert adapter.starts == ["first", "follow-up"]
        assert not adapter.stopped
    finally:
        await supervisor.close()


@pytest.mark.asyncio
async def test_rejected_ack_fails_worker_and_reaps_adapter(tmp_path) -> None:
    from types import SimpleNamespace

    detail = {"error": "ACP server rejected prompt", "submitted": False}

    class RejectingAdapter(FakeAdapter):
        capabilities = SimpleNamespace(live_steer=True)
        identity: ClassVar[dict[str, Any]] = {"pid": 4321, "process_start": "99"}

        async def start(self, message) -> DeliveryAck:
            return DeliveryAck(
                accepted=False,
                result=DeliveryResult.FAILED,
                provider_ack=detail,
            )

    class RejectingFactory(FakeFactory):
        def create(self, worker, event_sink):
            adapter = RejectingAdapter(worker, event_sink)
            self.adapters.append(adapter)
            return adapter

    factory = RejectingFactory()
    supervisor = Supervisor(Store(tmp_path / "state.sqlite3"), factory, idle_provider_lease=0)
    worker = supervisor.store.create_worker(
        name="claude", provider=Provider.CLAUDE, workspace=str(tmp_path)
    )
    try:
        message = await supervisor.send(worker.id, "unsubmitted")
        await asyncio.sleep(0)
        stored = supervisor.store.get_worker(worker.id)
        assert message.state is DeliveryState.FAILED
        assert message.result is DeliveryResult.FAILED
        assert message.error == detail
        assert stored.last_error == detail
        assert stored.state is WorkerState.FAILED
        assert stored.active_turn_id is None
        assert stored.provider_identity == RejectingAdapter.identity
        assert factory.adapters[0].stopped is True
        assert worker.id not in supervisor._adapters
    finally:
        await supervisor.close()


@pytest.mark.asyncio
async def test_a_refused_steer_fails_only_that_message(tmp_path) -> None:
    class RefusingAdapter(FakeAdapter):
        async def steer(self, message):
            raise ProviderError(
                "cannot steer a compact turn",
                ambiguous=False,
                detail={"pending_input": True, "reason": "compaction"},
            )

    class RefusingFactory(FakeFactory):
        def create(self, worker, event_sink):
            adapter = RefusingAdapter(worker, event_sink)
            self.adapters.append(adapter)
            return adapter

    supervisor = Supervisor(Store(tmp_path / "state.sqlite3"), RefusingFactory())
    try:
        spawned = await supervisor.spawn(
            name="codex", provider="codex", workspace=str(tmp_path), prompt="first"
        )
        worker_id = spawned["worker"]["id"]
        refused = await supervisor.send(worker_id, "now", mode="steer")
        assert refused.state is DeliveryState.FAILED
        assert refused.error is not None
        assert refused.error["code"] == "steer_refused"
        assert supervisor.store.get_worker(worker_id).state is WorkerState.RUNNING
    finally:
        await supervisor.close()


@pytest.mark.asyncio
async def test_one_message_per_turn_provider_queues_followups_and_refuses_steer(tmp_path) -> None:
    from types import SimpleNamespace

    class OneTurnAdapter(FakeAdapter):
        capabilities = SimpleNamespace(live_steer=False, terminal_delivery=False)

        async def steer(self, message):
            raise AssertionError("a one-turn provider is never asked to steer")

    class OneTurnFactory(FakeFactory):
        def create(self, worker, event_sink):
            adapter = OneTurnAdapter(worker, event_sink)
            self.adapters.append(adapter)
            return adapter

    factory = OneTurnFactory()
    supervisor = Supervisor(Store(tmp_path / "state.sqlite3"), factory)
    try:
        spawned = await supervisor.spawn(
            name="agy", provider="agy", workspace=str(tmp_path), prompt="first"
        )
        worker_id = spawned["worker"]["id"]
        adapter = factory.adapters[0]
        queued = await supervisor.send(worker_id, "follow-up")
        assert queued.state is DeliveryState.QUEUED
        refused = await supervisor.send(worker_id, "now", mode="steer")
        assert refused.state is DeliveryState.FAILED
        assert refused.error is not None
        assert refused.error["code"] == "steer_unsupported"
        assert supervisor.store.get_worker(worker_id).state is WorkerState.RUNNING

        await adapter.event_sink("turn.completed", {"active_turn_id": "turn-1"})
        for _ in range(50):
            if supervisor.store.get_message(queued.id).state is DeliveryState.DELIVERED:
                break
            await asyncio.sleep(0.01)
        assert adapter.starts == ["first", "follow-up"]
    finally:
        await supervisor.close()


@pytest.mark.asyncio
async def test_stop_cancels_wedged_delivery_and_rejects_queued_send(tmp_path) -> None:
    entered = asyncio.Event()
    never = asyncio.Event()

    class WedgedAdapter(FakeAdapter):
        async def start(self, message):
            if len(self.starts) == 0:
                return await super().start(message)
            entered.set()
            await never.wait()
            return await super().start(message)

    class WedgedFactory(FakeFactory):
        def create(self, worker, event_sink):
            adapter = WedgedAdapter(worker, event_sink)
            self.adapters.append(adapter)
            return adapter

    factory = WedgedFactory()
    supervisor = Supervisor(Store(tmp_path / "state.sqlite3"), factory)
    try:
        spawned = await supervisor.spawn(
            name="claude", provider="claude", workspace=str(tmp_path), prompt="first"
        )
        worker_id = spawned["worker"]["id"]
        adapter = factory.adapters[0]
        await adapter.event_sink("turn.completed", {"active_turn_id": "turn-1"})
        for _ in range(50):
            if supervisor.store.get_worker(worker_id).state is WorkerState.IDLE:
                break
            await asyncio.sleep(0.01)

        stuck_send = asyncio.create_task(supervisor.send(worker_id, "wedged paste"))
        await asyncio.wait_for(entered.wait(), timeout=2.0)
        queued_send = asyncio.create_task(supervisor.send(worker_id, "queued behind"))
        await asyncio.sleep(0.02)

        stopped = await asyncio.wait_for(supervisor.stop(worker_id), timeout=2.0)
        assert stopped.state is WorkerState.STOPPED
        assert adapter.stopped

        msg1 = await asyncio.wait_for(stuck_send, timeout=2.0)
        msg2 = await asyncio.wait_for(queued_send, timeout=2.0)
        assert msg1.state is DeliveryState.FAILED
        assert msg1.error is not None
        assert msg1.error["code"] == "stopped_during_delivery"
        assert msg2.state is DeliveryState.FAILED
        assert msg2.error is not None
        assert msg2.error["code"] == "worker_stopping"
    finally:
        await supervisor.close()


@pytest.mark.asyncio
async def test_status_listing_terminal_counts_limits_and_named_worker(tmp_path) -> None:
    store = Store(tmp_path / "state.sqlite3")
    for name, state in [
        ("idle", WorkerState.IDLE),
        ("running", WorkerState.RUNNING),
        ("stopped", WorkerState.STOPPED),
        ("failed", WorkerState.FAILED),
        ("interrupted", WorkerState.INTERRUPTED),
    ]:
        worker = store.create_worker(name=name, provider=Provider.CODEX, workspace=str(tmp_path))
        store.update_worker(worker.id, state=state)
    supervisor = Supervisor(store, FakeFactory())

    result = await supervisor.status()
    assert {row["name"] for row in result["workers"]} == {"idle", "running"}
    assert result["omitted_terminal"] == {"stopped": 1, "failed": 1, "interrupted": 1}
    result = await supervisor.status(include_all=True)
    assert len(result["workers"]) == 5
    assert result["omitted_terminal"] == {}
    result = await supervisor.status(include_all=True, limit=1)
    assert len(result["workers"]) == 1
    assert sum(result["omitted_terminal"].values()) in (2, 3)
    assert len((await supervisor.status(limit=1))["workers"]) == 1
    assert (await supervisor.status(state=WorkerState.STOPPED))["workers"][0]["name"] == "stopped"
    assert (await supervisor.status("stopped"))["worker"]["state"] == "stopped"
    with pytest.raises(ValueError, match="limit must be positive"):
        await supervisor.status(limit=0)
    with pytest.raises(ValueError, match="only valid when listing"):
        await supervisor.status("stopped", include_all=True)


@pytest.mark.asyncio
async def test_status_rows_and_counts_share_snapshot(tmp_path, monkeypatch):
    store = Store(tmp_path / "state.sqlite3")
    workers = [
        store.create_worker(name=f"w-{i}", provider=Provider.CODEX, workspace=str(tmp_path))
        for i in range(3)
    ]
    for worker in workers:
        store.update_worker(worker.id, state=WorkerState.STOPPED)
    original = store._worker_status_rows

    def update_after_read(connection, **kwargs):
        rows = original(connection, **kwargs)
        for worker in workers:
            store.update_worker(worker.id, state=WorkerState.IDLE)
        return rows

    monkeypatch.setattr(store, "_worker_status_rows", update_after_read)
    result = await Supervisor(store, FakeFactory()).status(state=WorkerState.STOPPED, limit=1)
    assert len(result["workers"]) == 1
    assert result["omitted_terminal"] == {"stopped": 2}


@pytest.mark.asyncio
async def test_status_all_does_not_limit_explicit_state(tmp_path):
    store = Store(tmp_path / "state.sqlite3")
    for index in range(105):
        worker = store.create_worker(
            name=f"w-{index}", provider=Provider.CODEX, workspace=str(tmp_path)
        )
        store.update_worker(worker.id, state=WorkerState.STOPPED)
    supervisor = Supervisor(store, FakeFactory())
    assert len((await supervisor.status(include_all=True))["workers"]) == 100
    assert (
        len((await supervisor.status(state=WorkerState.STOPPED, include_all=True))["workers"])
        == 105
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("limit", [True, False, 0, -1, 1.5, "1"])
async def test_status_rejects_invalid_limits(tmp_path, limit):
    supervisor = Supervisor(Store(tmp_path / "state.sqlite3"), FakeFactory())
    with pytest.raises(ValueError, match="limit must be positive"):
        await supervisor.status(limit=limit)
