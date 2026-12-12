"""`make demo` status: what the running stack is doing, read from Prometheus.

Everything here comes from the metrics the services export (ADR-0008), so the summary
shows the same numbers as the Grafana dashboards. Standard library only.
"""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any

PROMETHEUS = "http://localhost:9090"
GRAFANA = "http://localhost:3000"

_QUERIES = {
    "events": "sum by (outcome) (riskpulse_scorer_events_total)",
    "decisions": "sum by (decision) (riskpulse_scorer_decisions_total)",
    "engine": "riskpulse_scorer_engine_info == 1",
    "parity": "riskpulse_scorer_native_parity_max_abs_diff",
    "rate": "sum(rate(riskpulse_scorer_events_total[1m]))",
    "batch_p99_s": (
        "histogram_quantile(0.99, sum by (le) (rate(riskpulse_scorer_batch_seconds_bucket[1m])))"
    ),
    "model_p99_s": (
        "histogram_quantile(0.99, sum by (le) "
        '(rate(riskpulse_scorer_stage_seconds_bucket{stage="model"}[1m])))'
    ),
    "persisted": "sum by (table) (riskpulse_persist_rows_total)",
    "t2_events": "sum(riskpulse_t2_events_total)",
    "up": 'up{job="riskpulse", deployment="container"}',
}


def _query(base: str, q: str) -> list[dict[str, Any]]:
    url = f"{base}/api/v1/query?{urllib.parse.urlencode({'query': q})}"
    with urllib.request.urlopen(url, timeout=5) as resp:  # noqa: S310 -- local Prometheus URL
        body = json.loads(resp.read())
    result: list[dict[str, Any]] = body.get("data", {}).get("result", [])
    return result


def _by(rows: list[dict[str, Any]], label: str) -> dict[str, float]:
    return {r["metric"].get(label, ""): float(r["value"][1]) for r in rows}


def _scalar(rows: list[dict[str, Any]]) -> float | None:
    if not rows:
        return None
    v = float(rows[0]["value"][1])
    return None if v != v else v  # NaN (no data in the window) -> None  # noqa: PLR0124


def snapshot(base: str = PROMETHEUS) -> dict[str, Any]:
    """Current pipeline state. Raises ``urllib.error.URLError`` if Prometheus is down."""
    r = {k: _query(base, q) for k, q in _QUERIES.items()}
    events = _by(r["events"], "outcome")
    return {
        "scored": events.get("scored", 0.0) + events.get("degraded", 0.0),
        "events": events,
        "decisions": _by(r["decisions"], "decision"),
        "engines": [
            {k: row["metric"].get(k) for k in ("role", "engine", "model_id")} for row in r["engine"]
        ],
        "native_parity_max_abs_diff": _by(r["parity"], "role"),
        "txn_per_s_1m": _scalar(r["rate"]),
        "batch_p99_ms_1m": None if (v := _scalar(r["batch_p99_s"])) is None else v * 1e3,
        "model_p99_ms_1m": None if (v := _scalar(r["model_p99_s"])) is None else v * 1e3,
        "persisted_rows": _by(r["persisted"], "table"),
        "t2_events": _scalar(r["t2_events"]),
        "services_up": _by(r["up"], "service"),
    }


def _fmt(v: float | None, unit: str = "", digits: int = 1) -> str:
    return "n/a" if v is None else f"{v:,.{digits}f}{unit}"


def render(s: dict[str, Any], prometheus: str = PROMETHEUS, grafana: str = GRAFANA) -> str:
    decisions = s["decisions"]
    total = sum(decisions.values()) or 1.0
    lines = [
        "RiskPulse demo",
        f"  services up      : {', '.join(f'{k}={int(v)}' for k, v in sorted(s['services_up'].items())) or 'none'}",  # noqa: E501
        f"  scored           : {s['scored']:,.0f} transactions ({_fmt(s['txn_per_s_1m'], '/s')} over 1 min)",  # noqa: E501
        "  decisions        : "
        + ", ".join(f"{k} {v:,.0f} ({v / total:.2%})" for k, v in sorted(decisions.items())),
        "  engine           : "
        + (
            ", ".join(f"{e['role']}={e['engine']} ({e['model_id']})" for e in s["engines"]) or "n/a"
        ),
        f"  native parity    : {s['native_parity_max_abs_diff'] or 'n/a'} (load-time self-check)",
        f"  latency p99 (1m) : batch {_fmt(s['batch_p99_ms_1m'], ' ms', 2)}, "
        f"model {_fmt(s['model_p99_ms_1m'], ' ms', 3)}",
        f"  T2 events        : {_fmt(s['t2_events'], '', 0)}",
        "  persisted rows   : "
        + (", ".join(f"{k} {v:,.0f}" for k, v in sorted(s["persisted_rows"].items())) or "n/a"),
        f"  dashboards       : {grafana} (RiskPulse folder: Scoring, Pipeline)",
        f"  metrics          : {prometheus}",
    ]
    return "\n".join(lines)


def wait_for_scoring(
    base: str = PROMETHEUS, *, timeout_s: float = 300.0, min_scored: int = 1000, poll_s: float = 5.0
) -> dict[str, Any] | None:
    """Poll until ``min_scored`` transactions are scored; None on timeout."""
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        try:
            s = snapshot(base)
        except (urllib.error.URLError, OSError, ValueError):
            s = None
        if s is not None and s["scored"] >= min_scored and s["txn_per_s_1m"]:
            return s
        time.sleep(min(poll_s, max(0.0, deadline - time.monotonic())))
    return None
