"""Provider lifecycle adapters for host-local Daemond workers."""

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from .base import (
    DeliveryAck,
    EventSink,
    ProviderAdapter,
    ProviderCapabilities,
    ProviderEvent,
    ProviderFactory,
    ReconcileResult,
)


def create_adapter(
    worker_id: str,
    workspace: Path,
    persisted_identity: Mapping[str, Any],
    config: Mapping[str, Any],
    event_sink: EventSink,
    *,
    provider: str | None = None,
) -> ProviderAdapter:
    """Create the ACP adapter for ``provider`` without importing supervisor types."""

    provider_name = str(
        provider or config.get("provider") or persisted_identity.get("provider") or ""
    )
    if provider_name not in {"claude", "codex", "agy"}:
        raise ValueError("config.provider must be 'claude', 'codex', or 'agy'")
    from .acp import AcpAdapter

    return AcpAdapter(
        worker_id,
        workspace,
        persisted_identity,
        config,
        event_sink,
        provider=provider_name,
    )


__all__ = [
    "DeliveryAck",
    "EventSink",
    "ProviderAdapter",
    "ProviderCapabilities",
    "ProviderEvent",
    "ProviderFactory",
    "ReconcileResult",
    "create_adapter",
]
