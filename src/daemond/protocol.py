from __future__ import annotations

import json
from collections.abc import Awaitable, Callable
from typing import Any, Protocol, cast

from .models import DeliveryAck, Event, InboxMessage, JsonObject, ReconcileResult, Worker

EventSink = Callable[[str, JsonObject, str | None], Awaitable[Event]]


class ProviderError(RuntimeError):
    """A provider operation failed with a known acknowledgement boundary."""

    def __init__(self, message: str, *, ambiguous: bool = True, detail: JsonObject | None = None):
        super().__init__(message)
        self.ambiguous = ambiguous
        self.detail = detail or {}


class ProviderAdapter(Protocol):
    async def start(self, message: InboxMessage) -> DeliveryAck: ...

    async def steer(self, message: InboxMessage) -> DeliveryAck: ...

    async def interrupt(self, message: InboxMessage | None = None) -> DeliveryAck: ...

    async def stop(self) -> None: ...

    async def alive(self) -> bool: ...

    async def reconcile(self) -> ReconcileResult: ...


class AdapterFactory(Protocol):
    def create(self, worker: Worker, event_sink: EventSink) -> ProviderAdapter: ...


MAX_FRAME_BYTES = 8 * 1024 * 1024
# Leaves headroom for the response envelope inside MAX_FRAME_BYTES.
MAX_RESULT_BYTES = 6 * 1024 * 1024
MAX_EVENT_BYTES = 1024 * 1024
_MAX_EVENT_STRING_BYTES = 16 * 1024


def _compact_json_bytes(value: Any) -> bytes:
    return json.dumps(value, separators=(",", ":"), sort_keys=True).encode()


def _truncate_event_strings(value: Any) -> Any:
    if isinstance(value, str):
        encoded = value.encode()
        if len(encoded) <= _MAX_EVENT_STRING_BYTES:
            return value
        prefix = encoded[:_MAX_EVENT_STRING_BYTES].decode(errors="ignore")
        omitted = len(encoded) - len(prefix.encode())
        return f"{prefix}…[daemond truncated {omitted} bytes]"
    if isinstance(value, list):
        return [_truncate_event_strings(item) for item in value]
    if isinstance(value, dict):
        return {key: _truncate_event_strings(item) for key, item in value.items()}
    return value


def constrain_event_payload(payload: JsonObject) -> JsonObject:
    """Return a payload small enough to persist and return through the daemon."""

    encoded = _compact_json_bytes(payload)
    if len(encoded) <= MAX_EVENT_BYTES:
        return payload

    metadata = {"original_bytes": len(encoded)}
    truncated = cast(JsonObject, _truncate_event_strings(payload))
    truncated["daemond_truncated"] = metadata
    if len(_compact_json_bytes(truncated)) <= MAX_EVENT_BYTES:
        return truncated

    scalar_types = (str, int, float, bool, type(None))
    scalars: JsonObject = {
        key: value
        for key, value in truncated.items()
        if key != "daemond_truncated" and isinstance(value, scalar_types)
    }
    scalars["daemond_truncated"] = metadata
    while len(_compact_json_bytes(scalars)) > MAX_EVENT_BYTES:
        removable = next((key for key in reversed(scalars) if key != "daemond_truncated"), None)
        if removable is None:
            break
        del scalars[removable]
    return scalars


def encode_frame(value: dict[str, Any]) -> bytes:
    return json.dumps(value, separators=(",", ":"), sort_keys=True).encode() + b"\n"


def decode_frame(value: bytes) -> dict[str, Any]:
    if len(value) > MAX_FRAME_BYTES:
        raise ValueError("request exceeds maximum frame size")
    decoded = json.loads(value)
    if not isinstance(decoded, dict):
        raise ValueError("request must be a JSON object")
    return decoded
