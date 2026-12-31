from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from daemond import cli as cli_module
from daemond.daemon import Daemon, daemon_info_path
from daemond.models import DeliveryAck, DeliveryResult, ReconcileResult, Worker, WorkerState
from daemond.store import Store
from daemond.supervisor import Supervisor


@dataclass
class StubAdapter:
    worker: Worker
    event_sink: Any
    auto_reply: str | None = None
    auto_tokens: tuple[int, int] | None = None
    interrupt_tokens: tuple[int, int] | None = None
    starts: list[str] = field(default_factory=list)
    capabilities: Any = None
    stopped: bool = False

    async def start(self, message: Any) -> DeliveryAck:
        self.starts.append(message.body)
        tid = f"turn-{len(self.starts)}"
        ack = DeliveryAck(
            accepted=True,
            result=DeliveryResult.NEW_TURN,
            provider_session_id=self.worker.provider_session_id or f"sess-{self.worker.name}",
            active_turn_id=tid,
            provider_ack={"method": "turn/start"},
        )
        if self.auto_reply is not None:
            reply, tokens = self.auto_reply, self.auto_tokens
            asyncio.get_running_loop().call_soon(
                lambda: asyncio.create_task(self.complete(reply=reply, tokens=tokens, turn_id=tid))
            )
        return ack

    async def emit_usage(
        self, input_tokens: int, output_tokens: int = 0, *, turn_id: str | None = None
    ) -> None:
        tid = turn_id or f"turn-{max(1, len(self.starts))}"
        await self.event_sink(
            "provider.event",
            {
                "provider_event": "acp/turn_usage",
                "active_turn_id": tid,
                "usage": {"inputTokens": input_tokens, "outputTokens": output_tokens},
            },
            None,
        )

    async def complete(
        self,
        *,
        reply: str | None = None,
        tokens: tuple[int, int] | None = None,
        turn_id: str | None = None,
    ) -> None:
        tid = turn_id or f"turn-{max(1, len(self.starts))}"
        if reply is not None:
            await self.event_sink("assistant.message", {"text": reply, "active_turn_id": tid}, None)
        if tokens is not None:
            await self.emit_usage(tokens[0], tokens[1], turn_id=tid)
        await self.event_sink("turn.completed", {"active_turn_id": tid}, None)

    async def steer(self, message: Any) -> DeliveryAck:
        del message
        return DeliveryAck(
            accepted=True,
            result=DeliveryResult.ACTIVE_TURN_STEER,
            provider_session_id=self.worker.provider_session_id,
            active_turn_id=self.worker.active_turn_id,
            provider_ack={"method": "turn/steer"},
        )

    async def interrupt(self, message: Any = None) -> DeliveryAck:
        del message
        if self.interrupt_tokens is not None:
            await self.emit_usage(self.interrupt_tokens[0], self.interrupt_tokens[1])
            await self.event_sink(
                "turn.interrupted",
                {"active_turn_id": f"turn-{max(1, len(self.starts))}"},
                None,
            )
        return DeliveryAck(
            accepted=True,
            result=DeliveryResult.INTERRUPTED_REPLACEMENT,
            provider_session_id=self.worker.provider_session_id,
            provider_ack={"method": "turn/interrupt"},
        )

    async def open_session(self) -> dict[str, Any]:
        return {"provider_session_id": self.worker.provider_session_id}

    async def fork(
        self, source_session_id: str, *, send_system_prompt: bool = False
    ) -> dict[str, Any]:
        del source_session_id, send_system_prompt
        return {"provider_session_id": f"forked-{self.worker.name}"}

    async def stop(self) -> None:
        self.stopped = True

    async def close(self) -> None:
        pass

    async def alive(self) -> bool:
        return not self.stopped

    async def reconcile(self) -> ReconcileResult:
        return ReconcileResult(state=WorkerState.IDLE)


class StubFactory:
    def __init__(
        self,
        *,
        auto_reply: str | None = None,
        auto_tokens: tuple[int, int] | None = None,
    ) -> None:
        self.auto_reply = auto_reply
        self.auto_tokens = auto_tokens
        self.by_name: dict[str, StubAdapter] = {}

    def create(self, worker: Worker, event_sink: Any) -> StubAdapter:
        adapter = StubAdapter(
            worker=worker,
            event_sink=event_sink,
            auto_reply=self.auto_reply,
            auto_tokens=self.auto_tokens,
        )
        self.by_name[worker.name] = adapter
        return adapter


async def start_test_daemon(
    state_dir: Path, factory: StubFactory
) -> tuple[Daemon, asyncio.Task[None], Store]:
    store = Store(state_dir / "daemond.sqlite3")
    daemon = Daemon(state_dir, supervisor=Supervisor(store, adapter_factory=factory))
    task = asyncio.create_task(daemon.serve())
    for _ in range(200):
        if daemon_info_path(state_dir).exists():
            return daemon, task, store
        await asyncio.sleep(0.01)
    raise AssertionError("daemon did not start")


def run_cli_capture(state_dir: Path, capsys: Any, *argv: str) -> tuple[int, dict[str, Any]]:
    capsys.readouterr()
    try:
        code = cli_module.main(["--state-dir", str(state_dir), *argv])
    except SystemExit as exc:
        code = int(exc.code) if isinstance(exc.code, int) else 1
    captured = capsys.readouterr()
    return code, json.loads(captured.out if code == 0 else captured.err)
