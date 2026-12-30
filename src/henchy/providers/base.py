"""Narrow provider interface; durable mailbox policy belongs to the supervisor."""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Protocol

type JsonObject = dict[str, Any]
type ProviderIdentity = Mapping[str, Any]
type DeliveryKind = Literal[
    "new_turn",
    "active_turn_steer",
    "interrupted_replacement",
    "failed",
]


@dataclass(frozen=True, slots=True)
class ProviderCapabilities:
    """Provider operations that the supervisor may select explicitly."""

    live_steer: bool
    explicit_interrupt: bool
    cold_resume: bool


@dataclass(frozen=True, slots=True)
class ProviderEvent:
    """One raw or normalized provider observation."""

    kind: str
    payload: JsonObject = field(default_factory=dict)
    provider_event: str | None = None


type EventSink = Callable[[ProviderEvent], Awaitable[None]]


@dataclass(frozen=True, slots=True)
class DeliveryAck:
    """Provider acknowledgement boundary for one already-durable inbox row."""

    accepted: bool
    delivery: DeliveryKind
    provider_identity: JsonObject = field(default_factory=dict)
    detail: JsonObject = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class ReconcileResult:
    """Observed state of a provider lease after supervisor startup."""

    state: Literal["idle", "running", "stopped", "gone", "foreign", "blocked"]
    provider_identity: JsonObject = field(default_factory=dict)
    detail: JsonObject = field(default_factory=dict)


class ProviderAdapter(Protocol):
    """Transient process lease for one durable logical worker."""

    @property
    def capabilities(self) -> ProviderCapabilities: ...

    @property
    def identity(self) -> JsonObject: ...

    async def start(self, message: str) -> DeliveryAck: ...

    async def steer(self, message: str) -> DeliveryAck: ...

    async def interrupt(self) -> DeliveryAck: ...

    async def stop(self) -> None: ...

    async def alive(self) -> bool: ...

    async def reconcile(self) -> ReconcileResult: ...


class ProviderFactory(Protocol):
    """Create an adapter without importing supervisor or store types."""

    def __call__(
        self,
        worker_id: str,
        workspace: Path,
        persisted_identity: ProviderIdentity,
        config: ProviderIdentity,
        event_sink: EventSink,
    ) -> ProviderAdapter: ...
