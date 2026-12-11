"""Wall-clock pacing for streaming replay.

* ``RatePacer``: a fixed number of events per second, for throughput benchmarks.
* ``SpeedupPacer``: replays event time N times faster than real time (``3600`` means one
  simulated hour per second). This keeps the stream's natural burstiness: card-testing
  bursts stay bursts.
* ``UnpacedPacer``: as fast as possible, for maximum-throughput benchmarks.

Pacers sleep only when they are more than ``slack_s`` ahead of schedule. This bounds the
number of sleep calls; per-event sleeps would dominate at high rates.
"""

from __future__ import annotations

import time
from typing import Protocol


class Pacer(Protocol):
    def wait(self, event_ts_ms: int) -> None: ...


class UnpacedPacer:
    def wait(self, event_ts_ms: int) -> None:  # noqa: ARG002 - Pacer protocol signature
        return None


class RatePacer:
    def __init__(self, events_per_second: float, slack_s: float = 0.002) -> None:
        if events_per_second <= 0:
            raise ValueError("events_per_second must be > 0")
        self.interval = 1.0 / events_per_second
        self.slack = slack_s
        self.start: float | None = None
        self.count = 0

    def wait(self, event_ts_ms: int) -> None:  # noqa: ARG002 - rate ignores event time
        now = time.perf_counter()
        if self.start is None:
            self.start = now
        due = self.start + self.count * self.interval
        self.count += 1
        if due - now > self.slack:
            time.sleep(due - now)


class SpeedupPacer:
    def __init__(self, speedup: float, slack_s: float = 0.002) -> None:
        if speedup <= 0:
            raise ValueError("speedup must be > 0")
        self.speedup = speedup
        self.slack = slack_s
        self.origin: tuple[float, int] | None = None

    def wait(self, event_ts_ms: int) -> None:
        now = time.perf_counter()
        if self.origin is None:
            self.origin = (now, event_ts_ms)
            return
        wall0, ev0 = self.origin
        due = wall0 + (event_ts_ms - ev0) / 1000.0 / self.speedup
        if due - now > self.slack:
            time.sleep(due - now)
