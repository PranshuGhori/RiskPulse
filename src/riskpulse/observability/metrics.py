"""Prometheus metrics conventions.

Naming follows Prometheus best practice: the ``riskpulse_`` prefix, then the component, then
base units (``_seconds``, ``_bytes``), with ``_total`` on counters. Latency histograms share
one bucket layout, from 50 µs to 5 s, so dashboards can compare components directly.
"""

from __future__ import annotations

from prometheus_client import CollectorRegistry, Info, start_http_server

from riskpulse import __version__

# Fine-grained at the low end: the scoring-latency targets are in the 50 µs - 15 ms range.
LATENCY_BUCKETS_S: tuple[float, ...] = (
    0.00005, 0.0001, 0.00025, 0.0005, 0.001, 0.0025, 0.005, 0.01,
    0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0,
)  # fmt: skip


def build_info(service: str, registry: CollectorRegistry | None = None) -> Info:
    """Expose ``riskpulse_build_info`` so every scrape identifies the running version."""
    kwargs = {"registry": registry} if registry is not None else {}
    info = Info("riskpulse_build", "RiskPulse build information", **kwargs)  # type: ignore[arg-type]
    info.info({"service": service, "version": __version__})
    return info


def serve_metrics(port: int) -> None:
    """Start the ``/metrics`` HTTP endpoint on a daemon thread."""
    start_http_server(port)
