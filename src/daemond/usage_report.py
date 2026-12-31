"""Read-only usage rollup and Codex weekly-quota estimation over daemond.sqlite3."""

from __future__ import annotations

import json
import os
import re
import sqlite3
from collections.abc import Mapping, Sequence
from contextlib import closing
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from .models import JsonObject, Provider, SelectorKind, UsageBasis
from .store import Store

PRICING_VERSION = "published-api-2026-12-29"
DEFAULT_CODEX_USD_PER_WEEKLY_POINT = 20.0
CODEX_WEEKLY_WINDOW_MINUTES = 10080

_RELATIVE_DURATION_RE = re.compile(r"^(\d+(?:\.\d+)?)(ms|s|m|h|d)$")
_GEMINI_EFFORT_RE = re.compile(
    r"^(gemini-[a-z0-9.]+(?:-[a-z0-9.]+)*)-(?:low|medium|high|xhigh|max)$"
)
_CLAUDE_SHORTHAND: dict[str, str] = {
    "fable": "claude-fable-5-2",
    "opus": "claude-opus-5-6",
    "sonnet": "claude-sonnet-5-6",
    "haiku": "claude-haiku-5-5",
}


@dataclass(frozen=True, slots=True)
class TokenPrice:
    """Published API USD per million tokens."""

    input: float
    cached_input: float
    output: float
    cache_write: float | None = None


PRICES: dict[str, TokenPrice] = {
    "gpt-5.2-codex": TokenPrice(1.75, 0.175, 14.0),
    "gpt-5.3-codex": TokenPrice(1.75, 0.175, 14.0),
    "gpt-5.4": TokenPrice(2.50, 0.25, 15.0),
    "gpt-5.4-mini": TokenPrice(0.75, 0.075, 4.50),
    "gpt-5.5": TokenPrice(5.0, 0.50, 30.0),
    "gpt-5.6-sol": TokenPrice(4.0, 0.40, 20.0),
    "gpt-5.6-terra": TokenPrice(2.0, 0.20, 12.0),
    "gpt-5.6-luna": TokenPrice(0.20, 0.02, 1.20),
    "gpt-6-sol": TokenPrice(2.0, 0.20, 10.0),
    "gpt-6-luna": TokenPrice(0.10, 0.01, 0.50),
    "gpt-6-astra": TokenPrice(10.0, 1.0, 50.0),
    "gpt-6.1-terra": TokenPrice(1.0, 0.05, 5.0),
    "gpt-6.2-sol": TokenPrice(2.0, 0.10, 10.0),
    "gpt-6.3-astra": TokenPrice(8.0, 0.40, 40.0),
    "claude-fable-5-2": TokenPrice(8.0, 0.20, 40.0, 10.0),
    "claude-fable-5-1": TokenPrice(10.0, 0.25, 50.0, 12.50),
    "claude-fable-5": TokenPrice(10.0, 1.0, 50.0, 12.50),
    "claude-opus-5-6": TokenPrice(4.0, 0.20, 20.0, 5.0),
    "claude-opus-5-5": TokenPrice(4.0, 0.20, 20.0, 5.0),
    "claude-opus-5": TokenPrice(5.0, 0.50, 25.0, 6.25),
    "claude-opus-4-8": TokenPrice(5.0, 0.50, 25.0, 6.25),
    "claude-opus-4-6": TokenPrice(5.0, 0.50, 25.0, 6.25),
    "claude-sonnet-5-6": TokenPrice(2.0, 0.10, 10.0, 2.50),
    "claude-sonnet-5-5": TokenPrice(2.0, 0.10, 10.0, 2.50),
    "claude-sonnet-5": TokenPrice(3.0, 0.30, 15.0, 3.75),
    "claude-haiku-5-5": TokenPrice(0.10, 0.01, 0.50, 0.125),
    "claude-haiku-4-5-20251001": TokenPrice(1.0, 0.10, 5.0, 1.25),
    "gemini-4-carbon": TokenPrice(4.0, 0.20, 20.0),
    "gemini-4-argon": TokenPrice(4.0, 0.20, 20.0),
    "gemini-4-neon": TokenPrice(3.0, 0.15, 15.0),
    "gemini-4-hydrogen": TokenPrice(1.50, 0.075, 7.50),
    "gemini-3.8-flash": TokenPrice(0.75, 0.075, 3.75),
    "gemini-3.7-flash": TokenPrice(0.75, 0.075, 3.75),
    "gemini-3.6-flash": TokenPrice(1.50, 0.15, 3.75),
}


def canonical_model_id(model: str | None) -> str | None:
    """Normalize provider effort/context suffixes to a pricing table key."""
    if not isinstance(model, str):
        return None
    cleaned = model.strip()
    if not cleaned:
        return None
    lowered = cleaned.lower()
    lowered = lowered.removesuffix("[1m]")
    if lowered in _CLAUDE_SHORTHAND:
        return _CLAUDE_SHORTHAND[lowered]
    if match := _GEMINI_EFFORT_RE.fullmatch(lowered):
        return match.group(1)
    return lowered


def estimate_api_cost_breakdown(
    model: str | None,
    *,
    new_input: int,
    cached_input: int,
    cache_write: int,
    output: int,
) -> tuple[float, float] | None:
    """Return ``(total_usd, cached_input_usd)`` or ``None`` if model is unpriced."""
    canonical = canonical_model_id(model)
    if canonical is None:
        return None
    price = PRICES.get(canonical)
    if price is None:
        return None
    cache_write_rate = price.cache_write if price.cache_write is not None else price.input
    cached_usd = (cached_input * price.cached_input) / 1_000_000.0
    total_usd = (
        new_input * price.input
        + cached_input * price.cached_input
        + cache_write * cache_write_rate
        + output * price.output
    ) / 1_000_000.0
    return total_usd, cached_usd


def parse_timestamp(value: str) -> datetime:
    """Parse an ISO-8601 UTC timestamp stored in SQLite or rollout JSONL."""
    text = value.strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    parsed = datetime.fromisoformat(text)
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=UTC)
    return parsed.astimezone(UTC)


def format_iso_utc(value: datetime) -> str:
    return value.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"


def parse_time_bound(value: str, *, now: datetime) -> datetime:
    """Parse either an ISO-8601 timestamp/date or a relative duration like ``2h`` or ``7d``."""
    cleaned = value.strip()
    if match := _RELATIVE_DURATION_RE.fullmatch(cleaned):
        amount = float(match.group(1))
        unit = match.group(2)
        scale = {"ms": 0.001, "s": 1.0, "m": 60.0, "h": 3600.0, "d": 86400.0}[unit]
        return now - timedelta(seconds=amount * scale)
    try:
        return parse_timestamp(cleaned)
    except ValueError as error:
        raise ValueError(
            f"invalid time bound {value!r} "
            "(expected ISO-8601 timestamp or duration like 2h, 30m, 7d)"
        ) from error


def _codex_sessions_dirs() -> tuple[Path, ...]:
    from .providers.acp import default_bare_dir

    codex_home = os.environ.get("CODEX_HOME")
    primary = (Path(codex_home).expanduser() if codex_home else Path.home() / ".codex") / "sessions"
    bare = default_bare_dir(Provider.CODEX) / "sessions"
    if bare == primary:
        return (primary,)
    return (primary, bare)


def _find_codex_rollout(
    session_id: str, created_at: datetime, sessions_dirs: Sequence[Path]
) -> Path | None:
    if not session_id:
        return None
    pattern = f"rollout-*-{session_id}.jsonl"
    for sessions_dir in sessions_dirs:
        if not sessions_dir.is_dir():
            continue
        for day_offset in (0, -1, 1):
            day = created_at + timedelta(days=day_offset)
            day_dir = sessions_dir / f"{day.year:04d}" / f"{day.month:02d}" / f"{day.day:02d}"
            if not day_dir.is_dir():
                continue
            matches = sorted(day_dir.glob(pattern))
            if matches:
                return matches[-1]
    return None


@dataclass(slots=True)
class CodexRolloutStats:
    model: str | None = None
    effort: str | None = None
    new_input: int = 0
    cached_input: int = 0
    output: int = 0
    reasoning_output: int = 0
    total_tokens: int = 0
    events_in_window: int = 0
    first_used_percent: float | None = None
    last_used_percent: float | None = None
    resets_at: int | None = None


def _extract_weekly_rate_limit(rate_limits: Mapping[str, Any]) -> tuple[float, int | None] | None:
    for slot in ("primary", "secondary"):
        window = rate_limits.get(slot)
        if not isinstance(window, Mapping):
            continue
        if window.get("window_minutes") != CODEX_WEEKLY_WINDOW_MINUTES:
            continue
        used = window.get("used_percent")
        if isinstance(used, (int, float)) and not isinstance(used, bool):
            resets_at = window.get("resets_at")
            resets_int = (
                int(resets_at)
                if isinstance(resets_at, (int, float)) and not isinstance(resets_at, bool)
                else None
            )
            return float(used), resets_int
    return None


def read_codex_rollout(
    path: Path,
    *,
    since: datetime | None = None,
    until: datetime | None = None,
) -> CodexRolloutStats:
    """Read token deltas and weekly rate-limit snapshots from one Codex rollout file."""
    stats = CodexRolloutStats()
    prev_in = 0
    prev_cached = 0
    prev_out = 0
    prev_reas = 0
    try:
        with path.open("r", encoding="utf-8", errors="replace") as handle:
            for line in handle:
                if '"turn_context"' not in line and '"token_count"' not in line:
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if not isinstance(obj, dict):
                    continue
                rec_type = obj.get("type")
                payload = obj.get("payload")
                if not isinstance(payload, dict):
                    continue
                if rec_type == "turn_context":
                    model = payload.get("model")
                    if isinstance(model, str) and model.strip():
                        stats.model = model.strip()
                    effort = payload.get("effort")
                    if not isinstance(effort, str):
                        collab = payload.get("collaboration_mode")
                        if isinstance(collab, dict):
                            settings = collab.get("settings")
                            if isinstance(settings, dict):
                                effort = settings.get("reasoning_effort")
                    if isinstance(effort, str) and effort.strip():
                        stats.effort = effort.strip()
                elif rec_type == "event_msg" and payload.get("type") == "token_count":
                    ts_raw = obj.get("timestamp")
                    ts = parse_timestamp(ts_raw) if isinstance(ts_raw, str) else None
                    in_window = True
                    if ts is not None:
                        if since is not None and ts < since:
                            in_window = False
                        if until is not None and ts > until:
                            in_window = False

                    info = payload.get("info")
                    tot = info.get("total_token_usage") if isinstance(info, dict) else None
                    if isinstance(tot, dict):
                        cur_in = int(tot.get("input_tokens") or 0)
                        cur_cached = int(tot.get("cached_input_tokens") or 0)
                        cur_out = int(tot.get("output_tokens") or 0)
                        cur_reas = int(tot.get("reasoning_output_tokens") or 0)
                        d_in = max(0, cur_in - prev_in)
                        d_cached = max(0, cur_cached - prev_cached)
                        d_new = max(0, d_in - d_cached)
                        d_out = max(0, cur_out - prev_out)
                        d_reas = max(0, cur_reas - prev_reas)
                        prev_in, prev_cached, prev_out, prev_reas = (
                            cur_in,
                            cur_cached,
                            cur_out,
                            cur_reas,
                        )
                        if in_window:
                            stats.new_input += d_new
                            stats.cached_input += d_cached
                            stats.output += d_out
                            stats.reasoning_output += d_reas
                            stats.total_tokens += d_new + d_cached + d_out
                            stats.events_in_window += 1

                    if in_window:
                        rate_limits = payload.get("rate_limits")
                        if isinstance(rate_limits, dict):
                            weekly = _extract_weekly_rate_limit(rate_limits)
                            if weekly is not None:
                                pct, resets_at = weekly
                                if stats.first_used_percent is None:
                                    stats.first_used_percent = pct
                                stats.last_used_percent = pct
                                if resets_at is not None:
                                    stats.resets_at = resets_at
    except OSError:
        return stats
    return stats


def _combine_usage_rows(rows: Sequence[sqlite3.Row]) -> tuple[dict[str, int], int]:
    """Sum incremental reports and keep latest cumulative report per key."""
    totals: dict[str, int] = {}
    latest_cumulative: dict[str, dict[str, int]] = {}
    turns = 0
    for row in rows:
        counters_raw = json.loads(row["counters_json"])
        if not isinstance(counters_raw, dict):
            continue
        counters = {
            str(k): int(v)
            for k, v in counters_raw.items()
            if isinstance(v, int) and not isinstance(v, bool)
        }
        if row["basis"] == UsageBasis.CUMULATIVE.value:
            latest_cumulative[str(row["report_key"])] = counters
        else:
            turns += 1
            for key, value in counters.items():
                totals[key] = totals.get(key, 0) + value
    for counters in latest_cumulative.values():
        for key, value in counters.items():
            totals[key] = totals.get(key, 0) + value
    return totals, turns + len(latest_cumulative)


def _round_opt(value: float | None, digits: int = 4) -> float | None:
    return None if value is None else round(value, digits)


def _empty_bucket() -> dict[str, Any]:
    return {
        "workers": 0,
        "turns": 0,
        "new_input_tokens": 0,
        "cached_input_tokens": 0,
        "cache_write_input_tokens": 0,
        "output_tokens": 0,
        "reasoning_output_tokens": 0,
        "total_tokens": 0,
        "wall_seconds": 0.0,
        "estimated_api_usd": 0.0,
        "cached_input_api_usd": 0.0,
        "priced_workers": 0,
        "unpriced_workers": 0,
        "estimated_codex_weekly_points": 0.0,
        "codex_priced_workers": 0,
    }


def _add_to_bucket(bucket: dict[str, Any], worker_row: Mapping[str, Any]) -> None:
    bucket["workers"] += 1
    bucket["turns"] += int(worker_row["turns"])
    bucket["new_input_tokens"] += int(worker_row["new_input_tokens"])
    bucket["cached_input_tokens"] += int(worker_row["cached_input_tokens"])
    bucket["cache_write_input_tokens"] += int(worker_row["cache_write_input_tokens"])
    bucket["output_tokens"] += int(worker_row["output_tokens"])
    bucket["reasoning_output_tokens"] += int(worker_row["reasoning_output_tokens"])
    bucket["total_tokens"] += int(worker_row["total_tokens"])
    bucket["wall_seconds"] += float(worker_row["wall_seconds"])
    usd = worker_row.get("estimated_api_usd")
    if isinstance(usd, (int, float)):
        bucket["estimated_api_usd"] += float(usd)
        bucket["priced_workers"] += 1
    else:
        bucket["unpriced_workers"] += 1
    cached_usd = worker_row.get("cached_input_api_usd")
    if isinstance(cached_usd, (int, float)):
        bucket["cached_input_api_usd"] += float(cached_usd)
    pts = worker_row.get("estimated_codex_weekly_points")
    if isinstance(pts, (int, float)):
        bucket["estimated_codex_weekly_points"] += float(pts)
        bucket["codex_priced_workers"] += 1


def _finalize_bucket(bucket: dict[str, Any], *, codex_points_method: str | None) -> JsonObject:
    total_usd = bucket["estimated_api_usd"] if bucket["priced_workers"] > 0 else None
    cached_usd = bucket["cached_input_api_usd"] if bucket["priced_workers"] > 0 else None
    cached_share = (
        round(cached_usd / total_usd, 4)
        if total_usd is not None and total_usd > 0 and cached_usd is not None
        else None
    )
    codex_pts = (
        round(bucket["estimated_codex_weekly_points"], 4)
        if bucket["codex_priced_workers"] > 0
        else None
    )
    return {
        "workers": bucket["workers"],
        "turns": bucket["turns"],
        "new_input_tokens": bucket["new_input_tokens"],
        "cached_input_tokens": bucket["cached_input_tokens"],
        "cache_write_input_tokens": bucket["cache_write_input_tokens"],
        "output_tokens": bucket["output_tokens"],
        "reasoning_output_tokens": bucket["reasoning_output_tokens"],
        "total_tokens": bucket["total_tokens"],
        "wall_seconds": round(bucket["wall_seconds"], 1),
        "estimated_api_usd": _round_opt(total_usd, 4),
        "cached_input_usd_share": cached_share,
        "priced_workers": bucket["priced_workers"],
        "unpriced_workers": bucket["unpriced_workers"],
        "estimated_codex_weekly_points": codex_pts,
        "codex_points_method": codex_points_method if codex_pts is not None else None,
    }


def query_usage(
    database: Path,
    *,
    workers: Sequence[str] = (),
    prefixes: Sequence[str] = (),
    tag: str | None = None,
    provider: str | None = None,
    since: str | None = None,
    until: str | None = None,
    include_rollout: bool = True,
    codex_usd_per_point: float = DEFAULT_CODEX_USD_PER_WEEKLY_POINT,
    codex_sessions_dir: Path | None = None,
    now: datetime | None = None,
) -> JsonObject:
    """Aggregate per-worker and grouped usage directly from ``daemond.sqlite3`` (read-only)."""
    if codex_usd_per_point <= 0:
        raise ValueError("--codex-usd-per-point must be positive")
    if not database.is_file():
        raise FileNotFoundError(f"Daemond database not found: {database}")

    current = now.astimezone(UTC) if now is not None else datetime.now(UTC)
    since_dt = parse_time_bound(since, now=current) if since is not None else None
    until_dt = parse_time_bound(until, now=current) if until is not None else None
    if since_dt is not None and until_dt is not None and since_dt > until_dt:
        raise ValueError("--since must be earlier than --until")
    since_iso = format_iso_utc(since_dt) if since_dt is not None else None
    until_iso = format_iso_utc(until_dt) if until_dt is not None else None

    clauses: list[str] = []
    params: list[Any] = []
    if workers:
        placeholders = ",".join("?" for _ in workers)
        clauses.append(f"(name IN ({placeholders}) OR id IN ({placeholders}))")
        params.extend(workers)
        params.extend(workers)
    if prefixes:
        prefix_clauses: list[str] = []
        for prefix in prefixes:
            if not prefix:
                continue
            clause, p_params = Store.prefix_clause(prefix)
            prefix_clauses.append(clause)
            params.extend(p_params)
        if prefix_clauses:
            clauses.append(f"({' OR '.join(prefix_clauses)})")
    if tag is not None:
        clauses.append("attribution_tag = ?")
        params.append(tag)
    if provider is not None:
        clauses.append("provider = ?")
        params.append(provider)
    if since_iso is not None and not workers:
        clauses.append("(updated_at >= ? OR state = 'running')")
        params.append(since_iso)

    where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    uri = f"file:{database.resolve()}?mode=ro"
    with closing(sqlite3.connect(uri, uri=True, timeout=30)) as connection:
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA busy_timeout=30000")
        worker_rows = connection.execute(
            "SELECT id, name, provider, state, config_json, attribution_tag, "  # noqa: S608
            "provider_session_id, created_at, updated_at "
            f"FROM workers {where} ORDER BY created_at, name",
            params,
        ).fetchall()

        worker_ids = [str(row["id"]) for row in worker_rows]
        reports_by_worker = Store.fetch_usage_reports(
            connection, worker_ids, since_iso=since_iso, until_iso=until_iso
        )

    sessions_dirs: tuple[Path, ...] = (
        (codex_sessions_dir,) if codex_sessions_dir is not None else _codex_sessions_dirs()
    )
    points_method = f"estimated_from_api_usd_at_{codex_usd_per_point:g}_usd_per_point"

    per_worker: list[JsonObject] = []
    totals_bucket = _empty_bucket()
    codex_bucket = _empty_bucket()
    grouped_buckets: dict[tuple[str, str | None, str | None], dict[str, Any]] = {}
    account_windows_by_reset: dict[int | None, list[tuple[float, float]]] = {}

    for row in worker_rows:
        wid = str(row["id"])
        prov = str(row["provider"])
        state = str(row["state"])
        cfg = json.loads(row["config_json"] or "{}")
        model = cfg.get("model") if isinstance(cfg.get("model"), str) else None
        effort = (
            cfg.get("reasoning_effort") if isinstance(cfg.get("reasoning_effort"), str) else None
        )
        created_dt = parse_timestamp(str(row["created_at"]))
        updated_dt = parse_timestamp(str(row["updated_at"]))
        end_dt = current if state == "running" else updated_dt
        if until_dt is not None and created_dt > until_dt and not workers:
            continue

        (new_in, cached_in, cache_write, output), reasoning, total, turns = _extract_usage_counters(
            reports_by_worker.get(wid, ())
        )
        usage_source = "usage_reports"

        codex_rl: JsonObject | None = None
        session_id = row["provider_session_id"]
        if include_rollout and prov == "codex" and isinstance(session_id, str) and session_id:
            rollout_path = _find_codex_rollout(session_id, created_dt, sessions_dirs)
            if rollout_path is not None:
                rstats = read_codex_rollout(rollout_path, since=since_dt, until=until_dt)
                if model is None and rstats.model is not None:
                    model = rstats.model
                if effort is None and rstats.effort is not None:
                    effort = rstats.effort
                if rstats.first_used_percent is not None and rstats.last_used_percent is not None:
                    codex_rl = {
                        "account_first_used_percent": rstats.first_used_percent,
                        "account_last_used_percent": rstats.last_used_percent,
                        "account_delta_percent": round(
                            rstats.last_used_percent - rstats.first_used_percent, 2
                        ),
                        "resets_at": rstats.resets_at,
                    }
                    account_windows_by_reset.setdefault(rstats.resets_at, []).append(
                        (rstats.first_used_percent, rstats.last_used_percent)
                    )
                if since_dt is None and until_dt is None:
                    if rstats.total_tokens > total:
                        new_in = rstats.new_input
                        cached_in = rstats.cached_input
                        cache_write = 0
                        output = rstats.output
                        reasoning = rstats.reasoning_output
                        total = rstats.total_tokens
                        usage_source = "usage_reports+rollout_live"
                elif (
                    rstats.events_in_window > 0
                    and (state == "running" or total == 0)
                    and rstats.total_tokens > total
                ):
                    new_in = rstats.new_input
                    cached_in = rstats.cached_input
                    cache_write = 0
                    output = rstats.output
                    reasoning = rstats.reasoning_output
                    total = rstats.total_tokens
                    usage_source = "rollout_window"

        # When filtering by a time window, skip workers with no activity inside it.
        if (since_dt is not None or until_dt is not None) and not workers and total == 0:
            overlaps = (since_dt is None or end_dt >= since_dt) and (
                until_dt is None or created_dt <= until_dt
            )
            if not overlaps:
                continue

        eff_start = max(created_dt, since_dt) if since_dt is not None else created_dt
        eff_end = min(end_dt, until_dt) if until_dt is not None else end_dt
        wall_seconds = max(0.0, (eff_end - eff_start).total_seconds())

        cost = estimate_api_cost_breakdown(
            model,
            new_input=new_in,
            cached_input=cached_in,
            cache_write=cache_write,
            output=output,
        )
        api_usd = cost[0] if cost is not None else None
        cached_usd = cost[1] if cost is not None else None
        codex_points = (
            api_usd / codex_usd_per_point if prov == "codex" and api_usd is not None else None
        )

        worker_entry: JsonObject = {
            "id": wid,
            "name": str(row["name"]),
            "provider": prov,
            "state": state,
            "model": model,
            "reasoning_effort": effort,
            "attribution_tag": row["attribution_tag"],
            "provider_session_id": session_id,
            "turns": turns,
            "new_input_tokens": new_in,
            "cached_input_tokens": cached_in,
            "cache_write_input_tokens": cache_write,
            "output_tokens": output,
            "reasoning_output_tokens": reasoning,
            "total_tokens": total,
            "wall_seconds": round(wall_seconds, 1),
            "created_at": str(row["created_at"]),
            "updated_at": str(row["updated_at"]),
            "estimated_api_usd": _round_opt(api_usd, 4),
            "cached_input_api_usd": _round_opt(cached_usd, 4),
            "estimated_codex_weekly_points": _round_opt(codex_points, 4),
            "codex_points_method": points_method if codex_points is not None else None,
            "token_source": usage_source,
            "codex_rate_limit_window": codex_rl,
        }
        per_worker.append(worker_entry)
        _add_to_bucket(totals_bucket, worker_entry)
        if prov == "codex":
            _add_to_bucket(codex_bucket, worker_entry)
        group_key = (prov, model, effort)
        group_bucket = grouped_buckets.setdefault(group_key, _empty_bucket())
        _add_to_bucket(group_bucket, worker_entry)

    # Sort outputs by API cost descending so the biggest consumers sit at the top.
    per_worker.sort(
        key=lambda item: (
            -(item["estimated_api_usd"] or 0.0),
            -int(item["total_tokens"]),
            str(item["name"]),
        )
    )
    by_group: list[JsonObject] = []
    for (prov, model, effort), bucket in grouped_buckets.items():
        summary = _finalize_bucket(bucket, codex_points_method=points_method)
        by_group.append(
            {
                "provider": prov,
                "model": model,
                "reasoning_effort": effort,
                **summary,
            }
        )
    by_group.sort(
        key=lambda item: (
            -(item["estimated_api_usd"] or 0.0),
            -int(item["total_tokens"]),
            str(item["provider"]),
        )
    )

    # Strip internal cached_input_api_usd helper from per-worker rows for tighter JSON,
    # keeping cached_input_usd_share where useful.
    for item in per_worker:
        cached_usd_val = item.pop("cached_input_api_usd", None)
        total_usd_val = item.get("estimated_api_usd")
        item["cached_input_usd_share"] = (
            round(float(cached_usd_val) / float(total_usd_val), 4)
            if isinstance(cached_usd_val, (int, float))
            and isinstance(total_usd_val, (int, float))
            and total_usd_val > 0
            else None
        )

    codex_account_windows: list[JsonObject] = []
    for resets_at, pairs in sorted(
        account_windows_by_reset.items(), key=lambda kv: (kv[0] is None, kv[0] or 0)
    ):
        first_pct = min(p[0] for p in pairs)
        last_pct = max(p[1] for p in pairs)
        codex_account_windows.append(
            {
                "resets_at": resets_at,
                "account_first_used_percent": first_pct,
                "account_last_used_percent": last_pct,
                "account_delta_percent": round(last_pct - first_pct, 2),
                "workers_observed": len(pairs),
                "scope": "account_wide_concurrent",
            }
        )

    return {
        "filters": {
            "workers": list(workers),
            "prefixes": list(prefixes),
            "tag": tag,
            "provider": provider,
            "since": since_iso,
            "until": until_iso,
            "include_rollout": include_rollout,
        },
        "pricing": {
            "version": PRICING_VERSION,
            "codex_usd_per_weekly_point": codex_usd_per_point,
            "codex_points_method": points_method,
            "cached_input_note": (
                "Empirically calibrated on Codex Pro weekly 1% transitions: weekly quota tracks "
                "API-equivalent USD (~$20-22 per 1.0 weekly point) with cached input charged at "
                "its published API rate (5% of uncached input on gpt-6.3-astra / gpt-6.2-sol)."
            ),
        },
        "totals": _finalize_bucket(totals_bucket, codex_points_method=points_method),
        "codex_totals": _finalize_bucket(codex_bucket, codex_points_method=points_method),
        "codex_account_windows": codex_account_windows,
        "by_provider_model_effort": by_group,
        "workers": per_worker,
        "notes": [
            "Child shell processes (such as ephemeral `codex exec --ephemeral` calls) are not "
            "attributed to Daemond worker counters and must be summed from tool logs separately.",
        ],
    }


def _fmt_tokens(count: int) -> str:
    if count >= 1_000_000:
        return f"{count / 1_000_000:.2f}M"
    if count >= 1_000:
        return f"{count / 1_000:.1f}K"
    return str(count)


def _fmt_wall(seconds: float) -> str:
    total = round(seconds)
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    if hours:
        return f"{hours}h{minutes:02d}m"
    if minutes:
        return f"{minutes}m{secs:02d}s"
    return f"{secs}s"


def format_usage_table(report: Mapping[str, Any]) -> str:
    """Format a usage report as a compact plain-text table."""
    totals = report["totals"]
    codex = report["codex_totals"]
    lines: list[str] = []
    pts_text = (
        f"{codex['estimated_codex_weekly_points']:.2f} pts "
        f"({report['pricing']['codex_points_method']})"
        if codex.get("estimated_codex_weekly_points") is not None
        else "n/a"
    )
    usd_text = (
        f"${totals['estimated_api_usd']:.2f}"
        if totals.get("estimated_api_usd") is not None
        else "n/a"
    )
    cache_share = totals.get("cached_input_usd_share")
    cache_text = f" ({cache_share * 100:.0f}% cached)" if isinstance(cache_share, float) else ""
    lines.append(
        f"Total: {totals['workers']} workers, {totals['turns']} turns, "
        f"new={_fmt_tokens(totals['new_input_tokens'])} "
        f"cached={_fmt_tokens(totals['cached_input_tokens'])} "
        f"out={_fmt_tokens(totals['output_tokens'])} "
        f"wall={_fmt_wall(totals['wall_seconds'])} "
        f"api={usd_text}{cache_text} codex={pts_text}"
    )
    lines.extend(
        f"Account Codex weekly window (concurrent): "
        f"{win['account_first_used_percent']:g}% -> {win['account_last_used_percent']:g}% "
        f"(+{win['account_delta_percent']:g} pts across {win['workers_observed']} workers)"
        for win in report.get("codex_account_windows") or ()
    )
    groups = report.get("by_provider_model_effort") or ()
    if groups:
        lines.append("")
        lines.append(
            f"{'PROVIDER':<8} {'MODEL':<22} {'EFFORT':<7} {'N':>4} {'NEW_IN':>8} "
            f"{'CACHED':>9} {'OUT':>8} {'API_USD':>8} {'CODEX_PT':>8}"
        )
        for group in groups:
            g_usd = (
                f"${group['estimated_api_usd']:.2f}"
                if group.get("estimated_api_usd") is not None
                else "-"
            )
            g_pts = (
                f"{group['estimated_codex_weekly_points']:.2f}"
                if group.get("estimated_codex_weekly_points") is not None
                else "-"
            )
            lines.append(
                f"{group['provider']!s:<8} {group['model'] or '-'!s:<22} "
                f"{group['reasoning_effort'] or '-'!s:<7} {int(group['workers']):>4} "
                f"{_fmt_tokens(int(group['new_input_tokens'])):>8} "
                f"{_fmt_tokens(int(group['cached_input_tokens'])):>9} "
                f"{_fmt_tokens(int(group['output_tokens'])):>8} {g_usd:>8} {g_pts:>8}"
            )
    return "\n".join(lines)


def _extract_usage_counters(
    rows: Sequence[sqlite3.Row],
) -> tuple[tuple[int, int, int, int], int, int, int]:
    counters, turns = _combine_usage_rows(rows)
    billable = (
        counters.get("input_tokens", 0),
        counters.get("cached_input_tokens", 0),
        counters.get("cache_write_input_tokens", 0),
        counters.get("output_tokens", 0),
    )
    reasoning = counters.get("reasoning_output_tokens", 0)
    total = counters.get("total_tokens", sum(billable))
    return billable, reasoning, total, turns


@dataclass(slots=True)
class _CachedWorkerSpend:
    updated_at: str
    config_model: str | None
    session_id: str | None
    usage_counters: tuple[int, int, int, int]
    usage_usd: float
    usage_total_tokens: int
    priced: bool
    rollout_model: str | None = None
    rollout_path: Path | None = None
    rollout_stat: tuple[int, int] | None = None
    rollout_usd: float = 0.0
    rollout_total_tokens: int = 0

    @property
    def effective_usd(self) -> float:
        return (
            self.rollout_usd
            if self.rollout_total_tokens > self.usage_total_tokens
            else self.usage_usd
        )


def _price_counters(model: str | None, counters: tuple[int, int, int, int]) -> tuple[float, bool]:
    new_in, cached_in, cache_write, output = counters
    cost = estimate_api_cost_breakdown(
        model,
        new_input=new_in,
        cached_input=cached_in,
        cache_write=cache_write,
        output=output,
    )
    return (cost[0], True) if cost is not None else (0.0, False)


class SpendCache:
    """Per-worker cached API-USD accounting matching ``query_usage`` semantics."""

    def __init__(self, *, codex_sessions_dir: Path | None = None) -> None:
        self._codex_sessions_dir = codex_sessions_dir
        self._entries: dict[str, _CachedWorkerSpend] = {}

    def invalidate(self, worker_id: str) -> None:
        self._entries.pop(worker_id, None)

    def _sessions_dirs(self) -> tuple[Path, ...]:
        if self._codex_sessions_dir is not None:
            return (self._codex_sessions_dir,)
        return _codex_sessions_dirs()

    def selector_spend_summary(
        self,
        store: Store,
        selector_kind: SelectorKind,
        selector_value: str,
        provider: Provider | None = None,
    ) -> tuple[float, int]:
        """Return ``(estimated_api_usd, unpriced_workers)`` matching ``query_usage``."""
        rows = store.selector_workers(selector_kind, selector_value, provider)
        if not rows:
            return 0.0, 0

        stale_ids = [
            str(row["id"])
            for row in rows
            if (entry := self._entries.get(str(row["id"]))) is None
            or entry.updated_at != str(row["updated_at"])
            or entry.session_id != (row["provider_session_id"] or None)
        ]
        reports_by_worker = store.usage_reports_by_worker_ids(stale_ids) if stale_ids else {}
        sessions_dirs: tuple[Path, ...] | None = None
        total_usd = 0.0
        unpriced = 0

        for row in rows:
            wid = str(row["id"])
            updated_at = str(row["updated_at"])
            session_id = (
                str(row["provider_session_id"])
                if isinstance(row["provider_session_id"], str) and row["provider_session_id"]
                else None
            )
            entry = self._entries.get(wid)
            refreshed = (
                entry is None or entry.updated_at != updated_at or entry.session_id != session_id
            )
            if refreshed:
                cfg = json.loads(row["config_json"] or "{}")
                cfg_model = cfg.get("model") if isinstance(cfg.get("model"), str) else None
                usage_counters, _, usage_total, _ = _extract_usage_counters(
                    reports_by_worker.get(wid, ())
                )
                same_session = entry is not None and entry.session_id == session_id
                same_pricing = same_session and entry.config_model == cfg_model
                rollout_model = entry.rollout_model if same_session else None
                usage_usd, usage_priced = _price_counters(
                    cfg_model or rollout_model, usage_counters
                )
                prev_rollout_usd = entry.rollout_usd if same_pricing else 0.0
                prev_rollout_total = entry.rollout_total_tokens if same_pricing else 0
                entry = _CachedWorkerSpend(
                    updated_at=updated_at,
                    config_model=cfg_model,
                    session_id=session_id,
                    usage_counters=usage_counters,
                    usage_usd=usage_usd,
                    usage_total_tokens=usage_total,
                    priced=usage_priced
                    or (same_pricing and prev_rollout_total > 0 and entry.priced),
                    rollout_model=rollout_model,
                    rollout_path=entry.rollout_path if same_session else None,
                    rollout_stat=entry.rollout_stat if same_pricing else None,
                    rollout_usd=prev_rollout_usd,
                    rollout_total_tokens=prev_rollout_total,
                )
                self._entries[wid] = entry

            state = str(row["state"])
            if str(row["provider"]) == "codex" and session_id and (refreshed or state == "running"):
                if entry.rollout_path is None:
                    if sessions_dirs is None:
                        sessions_dirs = self._sessions_dirs()
                    entry.rollout_path = _find_codex_rollout(
                        session_id, parse_timestamp(str(row["created_at"])), sessions_dirs
                    )
                if entry.rollout_path is not None:
                    try:
                        st = entry.rollout_path.stat()
                        sig = (st.st_mtime_ns, st.st_size)
                    except OSError:
                        sig = None
                    if sig is not None and sig != entry.rollout_stat:
                        rstats = read_codex_rollout(entry.rollout_path)
                        if rstats.model is not None:
                            entry.rollout_model = rstats.model
                        eff_model = entry.config_model or entry.rollout_model
                        entry.usage_usd, u_priced = _price_counters(eff_model, entry.usage_counters)
                        r_usd, r_priced = _price_counters(
                            eff_model,
                            (rstats.new_input, rstats.cached_input, 0, rstats.output),
                        )
                        entry.rollout_stat = sig
                        entry.rollout_total_tokens = rstats.total_tokens
                        entry.rollout_usd = r_usd
                        entry.priced = u_priced or r_priced

            total_usd += entry.effective_usd
            if not entry.priced:
                unpriced += 1
        return round(total_usd, 6), unpriced
