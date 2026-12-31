from __future__ import annotations

from daemond.models import Provider, UsageBasis, UsageScope
from daemond.usage import usage_observation


def test_acp_turn_usage_is_incremental_across_all_providers() -> None:
    payload = {
        "provider_event": "acp/turn_usage",
        "turn_id": "turn-42",
        "usage": {
            "inputTokens": 200,
            "cachedReadTokens": 120,
            "cachedWriteTokens": 30,
            "outputTokens": 45,
            "thoughtTokens": 15,
            "totalTokens": 395,
        },
    }
    for provider in (Provider.AGY, Provider.CLAUDE, Provider.CODEX):
        observation = usage_observation(provider, "provider.usage", payload)
        assert observation is not None
        assert observation.scope is UsageScope.TURN
        assert observation.basis is UsageBasis.INCREMENTAL
        assert observation.report_key == "acp:turn-42"
        assert observation.counters == {
            "input_tokens": 200,
            "cached_input_tokens": 120,
            "cache_write_input_tokens": 30,
            "output_tokens": 45,
            "reasoning_output_tokens": 15,
            "total_tokens": 395,
        }


def test_events_without_usage_report_nothing() -> None:
    assert usage_observation(Provider.CODEX, "assistant.delta", {"text": "hello"}) is None
    assert (
        usage_observation(
            Provider.CLAUDE,
            "provider.usage",
            {"provider_event": "acp/turn_usage", "turn_id": "t-1", "usage": {}},
        )
        is None
    )
    assert (
        usage_observation(
            Provider.AGY,
            "provider.usage",
            {"provider_event": "acp/turn_usage", "usage": {"inputTokens": 10}},
        )
        is None
    )
