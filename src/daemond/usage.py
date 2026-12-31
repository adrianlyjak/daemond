"""Normalize ACP turn token reports into one comparable per-worker record.

Counters are renamed, never re-derived. A provider that omits a counter leaves
it out rather than reporting a zero, and the raw report is kept alongside the
normalized counters.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from .models import JsonObject, Provider, UsageBasis, UsageScope

#: Standard ACP ``session/prompt`` response ``usage`` counter names.
ACP_COUNTERS: dict[str, str] = {
    "inputTokens": "input_tokens",
    "outputTokens": "output_tokens",
    "cachedReadTokens": "cached_input_tokens",
    "cachedWriteTokens": "cache_write_input_tokens",
    "thoughtTokens": "reasoning_output_tokens",
    "totalTokens": "total_tokens",
}


@dataclass(frozen=True, slots=True)
class UsageObservation:
    """One report, ready to persist against a worker."""

    scope: UsageScope
    basis: UsageBasis
    report_key: str
    counters: JsonObject
    source: JsonObject


def usage_observation(
    provider: Provider, kind: str, payload: Mapping[str, Any]
) -> UsageObservation | None:
    """Return the usage an ACP event carries, or None when it carries none."""

    del provider, kind
    if payload.get("provider_event") != "acp/turn_usage":
        return None
    raw = payload.get("usage")
    if not isinstance(raw, Mapping):
        return None
    counters = {
        ACP_COUNTERS[key]: value
        for key, value in raw.items()
        if key in ACP_COUNTERS and isinstance(value, int) and not isinstance(value, bool)
    }
    if not counters:
        return None
    turn_id = payload.get("turn_id") or payload.get("active_turn_id")
    if not isinstance(turn_id, str) or not turn_id:
        return None
    return UsageObservation(
        scope=UsageScope.TURN,
        basis=UsageBasis.INCREMENTAL,
        report_key=f"acp:{turn_id}",
        counters=counters,
        source={"provider_event": "acp/turn_usage", "raw": dict(raw)},
    )
