from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import pytest

from daemond.models import (
    DeliveryAck,
    DeliveryResult,
    MessageMode,
    Provider,
    ReconcileResult,
    Worker,
    WorkerState,
    dispatcher_from_environment,
    provider_environment,
)
from daemond.store import Store
from daemond.supervisor import Supervisor


@dataclass
class ReportingAdapter:
    """Adapter that reports tokens the way its provider does."""

    worker: Worker
    event_sink: Any
    starts: list[str] = field(default_factory=list)
    stopped: bool = False

    async def start(self, message: Any) -> DeliveryAck:
        # A native adapter is handed the body; a factory adapter is handed the row.
        self.starts.append(getattr(message, "body", message))
        message_id = getattr(message, "id", None)
        turn_id = f"turn-{len(self.starts)}"
        await self._report(message_id, turn_id)
        await self.event_sink("turn.completed", {"active_turn_id": turn_id}, message_id)
        return DeliveryAck(
            accepted=True,
            result=DeliveryResult.NEW_TURN,
            provider_session_id="session-1",
            active_turn_id=turn_id,
            provider_ack={"method": "session/prompt"},
        )

    async def _report(self, message_id: str | None, turn_id: str) -> None:
        usage = (
            {"totalTokens": 100} if self.worker.provider is Provider.CODEX else {"outputTokens": 10}
        )
        await self.event_sink(
            "provider.usage",
            {
                "provider_event": "acp/turn_usage",
                "turn_id": turn_id,
                "usage": usage,
            },
            message_id,
        )

    async def steer(self, message: Any) -> DeliveryAck:
        return DeliveryAck(accepted=False, result=DeliveryResult.FAILED)

    async def interrupt(self, message: Any = None) -> DeliveryAck:
        return DeliveryAck(accepted=False, result=DeliveryResult.FAILED)

    async def stop(self) -> None:
        self.stopped = True

    async def alive(self) -> bool:
        return not self.stopped

    async def close(self) -> None:
        return None

    async def reconcile(self) -> ReconcileResult:
        return ReconcileResult(state=WorkerState.IDLE)


class ReportingFactory:
    def __init__(self) -> None:
        self.adapters: list[ReportingAdapter] = []

    def create(self, worker: Worker, event_sink: Any) -> ReportingAdapter:
        adapter = ReportingAdapter(worker, event_sink)
        self.adapters.append(adapter)
        return adapter


@pytest.mark.asyncio
async def test_spawn_tag_is_reported_and_reuse_keeps_it(tmp_path) -> None:
    supervisor = Supervisor(Store(tmp_path / "state.sqlite3"), ReportingFactory())
    spawned = await supervisor.spawn(
        name="tagged",
        provider=Provider.CODEX,
        workspace=str(tmp_path),
        prompt="first",
        attribution_tag="  team-alpha  ",
    )

    await supervisor.send("tagged", "second", MessageMode.AUTO)
    status = await supervisor.status("tagged")
    history = await supervisor.history("tagged")

    assert spawned["worker"]["attribution_tag"] == "team-alpha"
    assert status["workers"][0]["attribution"]["tag"] == "team-alpha"
    assert history["attribution"] == {
        "worker_id": spawned["worker"]["id"],
        "worker_name": "tagged",
        "tag": "team-alpha",
        "provider": "codex",
        "provider_session_id": "session-1",
        "provider_session_kind": "codex_thread_id",
        "dispatcher_session_id": None,
        "dispatcher_session_kind": None,
    }
    assert len(history["messages"]) == 2
    await supervisor.close()


@pytest.mark.asyncio
async def test_spawn_without_a_tag_reports_an_unknown_one(tmp_path) -> None:
    supervisor = Supervisor(Store(tmp_path / "state.sqlite3"), ReportingFactory())
    await supervisor.spawn(name="plain", provider=Provider.CLAUDE, workspace=str(tmp_path))

    history = await supervisor.history("plain")

    assert history["attribution"]["tag"] is None
    assert history["attribution"]["provider_session_kind"] == "claude_session_id"
    await supervisor.close()


@pytest.mark.asyncio
async def test_dispatcher_is_reported_in_status_and_history(tmp_path) -> None:
    supervisor = Supervisor(Store(tmp_path / "state.sqlite3"), ReportingFactory())
    await supervisor.spawn(
        name="delegated",
        provider=Provider.CODEX,
        workspace=str(tmp_path),
        dispatcher_session_id="dispatch-1",
        dispatcher_session_kind="claude_session_id",
    )

    status = await supervisor.status("delegated")
    history = await supervisor.history("delegated")

    assert status["workers"][0]["attribution"]["dispatcher_session_id"] == "dispatch-1"
    assert history["attribution"]["dispatcher_session_id"] == "dispatch-1"
    assert history["attribution"]["dispatcher_session_kind"] == "claude_session_id"
    assert history["worker"]["dispatcher_session_id"] == "dispatch-1"
    await supervisor.close()


@pytest.mark.asyncio
async def test_worker_spawned_without_a_dispatcher_reports_none(tmp_path) -> None:
    supervisor = Supervisor(Store(tmp_path / "state.sqlite3"), ReportingFactory())
    await supervisor.spawn(name="orphan", provider=Provider.CLAUDE, workspace=str(tmp_path))

    attribution = (await supervisor.history("orphan"))["attribution"]

    assert attribution["dispatcher_session_id"] is None
    assert attribution["dispatcher_session_kind"] is None
    await supervisor.close()


def test_a_provider_never_inherits_the_dispatcher_that_started_the_daemon() -> None:
    """A worker must name its own session, not the daemon's ancestry.

    The daemon is started on demand by whichever CLI first finds the socket
    dead, so it keeps that shell's session variables for its whole life and
    passes them to every provider it launches. A Codex worker running
    ``daemond spawn`` would otherwise read the stale Claude id sitting in its
    environment and report it as the dispatcher, in preference to its own
    thread.
    """

    daemon_environment = {
        "CLAUDE_CODE_SESSION_ID": "the-session-that-started-the-daemon",
        "CODEX_THREAD_ID": "a-thread-from-some-earlier-worker",
        "PATH": "/usr/bin",
    }

    worker_environment = provider_environment(daemon_environment)

    assert "CLAUDE_CODE_SESSION_ID" not in worker_environment
    assert "CODEX_THREAD_ID" not in worker_environment
    assert worker_environment["PATH"] == "/usr/bin"
    assert dispatcher_from_environment(worker_environment) == (None, None)


@pytest.mark.asyncio
async def test_dispatcher_survives_a_supervisor_restart(tmp_path) -> None:
    database = tmp_path / "state.sqlite3"
    supervisor = Supervisor(Store(database), ReportingFactory())
    await supervisor.spawn(
        name="durable-dispatch",
        provider=Provider.CODEX,
        workspace=str(tmp_path),
        prompt="first",
        dispatcher_session_id="dispatch-1",
        dispatcher_session_kind="codex_thread_id",
    )
    await supervisor.close()

    restarted = Supervisor(Store(database), ReportingFactory())
    attribution = (await restarted.history("durable-dispatch"))["attribution"]

    assert attribution["dispatcher_session_id"] == "dispatch-1"
    assert attribution["dispatcher_session_kind"] == "codex_thread_id"
    await restarted.close()


@pytest.mark.parametrize(
    ("environment", "expected"),
    [
        ({}, (None, None)),
        ({"CLAUDE_CODE_SESSION_ID": ""}, (None, None)),
        ({"CLAUDE_CODE_SESSION_ID": "claude-1"}, ("claude-1", "claude_session_id")),
        ({"CODEX_THREAD_ID": "codex-1"}, ("codex-1", "codex_thread_id")),
        (
            {"CLAUDE_CODE_SESSION_ID": "claude-1", "CODEX_THREAD_ID": "codex-1"},
            ("claude-1", "claude_session_id"),
        ),
        # An id nothing could join on is the same as having no dispatcher.
        ({"CLAUDE_CODE_SESSION_ID": "a b"}, (None, None)),
        ({"CLAUDE_CODE_SESSION_ID": "x" * 257}, (None, None)),
        (
            {"CLAUDE_CODE_SESSION_ID": "x" * 257, "CODEX_THREAD_ID": "codex-1"},
            ("codex-1", "codex_thread_id"),
        ),
    ],
)
def test_dispatcher_is_read_from_the_process_environment(
    environment: dict[str, str], expected: tuple[str | None, str | None]
) -> None:
    assert dispatcher_from_environment(environment) == expected


@pytest.mark.asyncio
async def test_multiline_tag_is_rejected_before_the_worker_exists(tmp_path) -> None:
    supervisor = Supervisor(Store(tmp_path / "state.sqlite3"), ReportingFactory())

    with pytest.raises(ValueError, match="single line"):
        await supervisor.spawn(
            name="bad",
            provider=Provider.CODEX,
            workspace=str(tmp_path),
            attribution_tag="team\nalpha",
        )

    assert supervisor.store.list_workers() == []
    await supervisor.close()


@pytest.mark.asyncio
async def test_acp_per_turn_usage_adds_up_across_turns(tmp_path) -> None:
    supervisor = Supervisor(Store(tmp_path / "state.sqlite3"), ReportingFactory())
    await supervisor.spawn(
        name="codex-worker", provider=Provider.CODEX, workspace=str(tmp_path), prompt="first"
    )
    await supervisor.send("codex-worker", "second", MessageMode.AUTO)

    usage = (await supervisor.history("codex-worker"))["usage"]

    assert usage["counters"] == {"total_tokens": 200}
    assert usage["reports"] == {"incremental": 2, "cumulative": 0}
    assert usage["turns"] == {"observed": 2, "without_usage": 0}
    await supervisor.close()


@pytest.mark.asyncio
async def test_claude_per_message_usage_adds_up_across_turns(tmp_path) -> None:
    supervisor = Supervisor(Store(tmp_path / "state.sqlite3"), ReportingFactory())
    await supervisor.spawn(
        name="claude-worker", provider=Provider.CLAUDE, workspace=str(tmp_path), prompt="first"
    )
    await supervisor.send("claude-worker", "second", MessageMode.AUTO)

    usage = (await supervisor.history("claude-worker"))["usage"]

    assert usage["counters"] == {"output_tokens": 20}
    assert usage["reports"] == {"incremental": 2, "cumulative": 0}
    await supervisor.close()


@pytest.mark.asyncio
async def test_history_survives_stop_and_a_supervisor_restart(tmp_path) -> None:
    database = tmp_path / "state.sqlite3"
    supervisor = Supervisor(Store(database), ReportingFactory())
    await supervisor.spawn(
        name="durable",
        provider=Provider.CODEX,
        workspace=str(tmp_path),
        prompt="first",
        attribution_tag="team-alpha",
    )
    await supervisor.stop("durable")
    await supervisor.close()

    restarted = Supervisor(Store(database), ReportingFactory())
    history = await restarted.history("durable")

    assert history["worker"]["state"] == WorkerState.STOPPED
    assert history["attribution"]["tag"] == "team-alpha"
    assert history["attribution"]["provider_session_id"] == "session-1"
    assert history["usage"]["counters"] == {"total_tokens": 100}
    assert [report["report_key"] for report in history["usage_reports"]] == ["acp:turn-1"]
    assert any(event["kind"] == "turn.completed" for event in history["events"])
    await restarted.close()


@pytest.mark.asyncio
async def test_tag_reaches_the_provider_process_configuration(tmp_path) -> None:
    configs: list[dict[str, Any]] = []

    def factory(**kwargs: Any) -> ReportingAdapter:
        configs.append(kwargs["config"])
        worker = Worker(
            id=kwargs["worker_id"],
            name="native",
            provider=Provider.CODEX,
            workspace=str(kwargs["workspace"]),
            state=WorkerState.IDLE,
        )
        return ReportingAdapter(worker, kwargs["event_sink"])

    supervisor = Supervisor(Store(tmp_path / "state.sqlite3"), factory)
    await supervisor.spawn(
        name="native",
        provider=Provider.CODEX,
        workspace=str(tmp_path),
        prompt="first",
        attribution_tag="team-alpha",
    )

    assert configs[0]["attribution_tag"] == "team-alpha"
    await supervisor.close()


@pytest.mark.asyncio
async def test_history_pages_events_from_a_cursor(tmp_path) -> None:
    supervisor = Supervisor(Store(tmp_path / "state.sqlite3"), ReportingFactory())
    await supervisor.spawn(
        name="paged", provider=Provider.CODEX, workspace=str(tmp_path), prompt="first"
    )

    first = await supervisor.history("paged", limit=1)
    rest = await supervisor.history("paged", after=first["cursor"])

    assert len(first["events"]) == 1
    assert first["cursor"] < first["latest_cursor"]
    assert [event["id"] for event in rest["events"]] == list(
        range(first["cursor"] + 1, first["latest_cursor"] + 1)
    )
    await supervisor.close()
