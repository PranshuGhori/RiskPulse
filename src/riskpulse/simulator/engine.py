"""Day-by-day simulation driver.

**Determinism.** Every random draw comes from a ``SeedSequence`` keyed by
``(seed, phase, day, stream)``. Each component of each day (legitimate traffic, travel, each
fraud scenario, ids, labels) has its own stream, which gives two properties:

1. The same seed and config produce byte-identical output, whatever the sink.
2. Changing one scenario's configuration doesn't perturb the others. The legitimate traffic
   for seed 42 is the same with or without a drift phase, so experiments compare like with
   like.

**Event-time ordering.** An incident that starts late on day *d* can run into day *d+1*.
Such transactions are carried over in a pending buffer and emitted in the next day's
time-ordered output, so every sink receives one global, monotonically ordered stream.

**Labels.** All transactions of one fraud incident share a single report decision and
label timestamp, as when a cardholder reports a card and the bank charges back the whole
episode. A label time is always after its transaction's time.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, fields
from datetime import UTC, date, datetime, timedelta
from enum import IntEnum

import numpy as np
from numpy.typing import NDArray

from riskpulse.simulator.columns import Txns
from riskpulse.simulator.config import FRAUD_CODES, FraudType, SimulatorConfig
from riskpulse.simulator.fraud import HOUR_MS, FraudEngine
from riskpulse.simulator.legit import (
    DAY_MS,
    TravelState,
    advance_devices,
    advance_travel,
    generate_legit,
)
from riskpulse.simulator.population import Population, build_population


class Stream(IntEnum):
    """Independent RNG streams per simulated day. Append only: never renumber."""

    LEGIT = 1
    TRAVEL = 2
    COMPROMISE = 3
    CARD_TESTING = 4
    ACCOUNT_TAKEOVER = 5
    STOLEN_CARD_POS = 6
    FRAUD_RING = 7
    MIMICRY = 8
    IDS_LEGIT = 9
    IDS_FRAUD = 10
    LABELS = 11
    FRIENDLY = 12
    DEVICES = 13


@dataclass(slots=True)
class LabelRows:
    """Ground truth for every fraudulent or disputed transaction generated on a day."""

    id_hi: NDArray[np.uint64]
    id_lo: NDArray[np.uint64]
    card: NDArray[np.int64]
    merchant: NDArray[np.int64]
    txn_ts_ms: NDArray[np.int64]
    label_ts_ms: NDArray[np.int64]
    fraud_code: NDArray[np.int8]
    incident: NDArray[np.int64]
    reported: NDArray[np.bool_]  # True -> a LabelEvent is published at label_ts
    true_fraud: NDArray[np.bool_]  # False for friendly fraud (label noise)

    def __len__(self) -> int:
        return int(self.id_hi.shape[0])

    @classmethod
    def concat(cls, parts: list[LabelRows]) -> LabelRows:
        return cls(
            **{f.name: np.concatenate([getattr(p, f.name) for p in parts]) for f in fields(cls)}
        )

    def take(self, idx: NDArray[np.int64] | NDArray[np.bool_]) -> LabelRows:
        return LabelRows(**{f.name: getattr(self, f.name)[idx] for f in fields(self)})


@dataclass(slots=True)
class DayOutput:
    day: int
    date: date
    txns: Txns  # transactions whose event time falls on this day, ordered by time
    labels: LabelRows  # ground truth for transactions *generated* on this day


def epoch_ms(d: date) -> int:
    return int(datetime(d.year, d.month, d.day, tzinfo=UTC).timestamp() * 1000)


class Simulator:
    def __init__(self, cfg: SimulatorConfig) -> None:
        self.cfg = cfg
        self.pop: Population = build_population(cfg.population, self._rng(0))
        self.travel = TravelState.initial(cfg.population.n_customers)
        self.fraud = FraudEngine(cfg, self.pop, self._rng(1))
        self.start_ms = epoch_ms(cfg.start_date)
        self.end_ms = self.start_ms + cfg.days * DAY_MS
        self._pending = Txns.empty()

    def _rng(self, *key: int) -> np.random.Generator:
        return np.random.default_rng(np.random.SeedSequence([self.cfg.seed, *key]))

    def _day_rng(self, day: int, stream: Stream) -> np.random.Generator:
        return self._rng(2, day, int(stream))

    def run(self) -> Iterator[DayOutput]:
        for day in range(self.cfg.days):
            yield self._simulate_day(day)

    # ------------------------------------------------------------------ one day
    def _simulate_day(self, day: int) -> DayOutput:
        cfg = self.cfg
        d = cfg.start_date + timedelta(days=day)
        day_start = self.start_ms + day * DAY_MS
        day_end = day_start + DAY_MS

        away = advance_travel(
            self.pop, self.travel, cfg.population, day, self._day_rng(day, Stream.TRAVEL)
        )
        advance_devices(self.pop, cfg.population, self._day_rng(day, Stream.DEVICES))
        legit = generate_legit(
            self.pop,
            self.travel,
            away,
            day_start_ms=day_start,
            dow=d.weekday(),
            spend_multiplier=cfg.spend_multiplier(day),
            ecom_multiplier=cfg.ecom_multiplier(day),
            one_off_device_prob=cfg.population.one_off_device_prob,
            rng=self._day_rng(day, Stream.LEGIT),
        ).with_ids(self._day_rng(day, Stream.IDS_LEGIT))

        fe = self.fraud
        fe.compromise(legit, day, self._day_rng(day, Stream.COMPROMISE))
        fraud = Txns.concat(
            [
                fe.card_testing(day, day_start, self._day_rng(day, Stream.CARD_TESTING)),
                fe.account_takeover(day, day_start, self._day_rng(day, Stream.ACCOUNT_TAKEOVER)),
                fe.stolen_card_pos(day, day_start, self._day_rng(day, Stream.STOLEN_CARD_POS)),
                fe.fraud_ring(day, day_start, self._day_rng(day, Stream.FRAUD_RING)),
                fe.mimicry(day, day_start, self._day_rng(day, Stream.MIMICRY)),
            ]
        )
        # Incidents that would run past the end of the simulation are truncated, so that
        # every label refers to a transaction that was actually emitted.
        fraud = fraud.take(fraud.ts_ms < self.end_ms).with_ids(self._day_rng(day, Stream.IDS_FRAUD))

        labels = LabelRows.concat(
            [
                self._fraud_labels(fraud, self._day_rng(day, Stream.LABELS)),
                self._friendly_fraud(legit, self._day_rng(day, Stream.FRIENDLY)),
            ]
        )

        pool = Txns.concat([self._pending, legit, fraud])
        due = pool.ts_ms < day_end
        self._pending = pool.take(~due)
        return DayOutput(day=day, date=d, txns=pool.take(due).sorted(), labels=labels)

    # ------------------------------------------------------------------ labels
    def _delays(self, rng: np.random.Generator, n: int) -> NDArray[np.int64]:
        lc = self.cfg.labels
        raw = rng.lognormal(np.log(lc.delay_median_days * DAY_MS), lc.delay_sigma, n)
        return np.clip(raw, lc.min_delay_hours * HOUR_MS, lc.max_delay_days * DAY_MS).astype(
            np.int64
        )

    def _fraud_labels(self, fraud: Txns, rng: np.random.Generator) -> LabelRows:
        if len(fraud) == 0:
            return _empty_labels()
        incidents, first, inv = np.unique(fraud.incident, return_index=True, return_inverse=True)
        k = incidents.shape[0]
        last_ts = np.full(k, np.iinfo(np.int64).min, dtype=np.int64)
        np.maximum.at(last_ts, inv, fraud.ts_ms)
        codes = fraud.fraud_code[first]
        p_report = np.array([self.fraud.report_prob(int(c)) for c in codes])
        reported = rng.random(k) < p_report
        label_ts = last_ts + self._delays(rng, k)
        return LabelRows(
            id_hi=fraud.id_hi,
            id_lo=fraud.id_lo,
            card=fraud.card,
            merchant=fraud.merchant,
            txn_ts_ms=fraud.ts_ms,
            label_ts_ms=label_ts[inv],
            fraud_code=fraud.fraud_code,
            incident=fraud.incident,
            reported=reported[inv],
            true_fraud=np.ones(len(fraud), dtype=np.bool_),
        )

    def _friendly_fraud(self, legit: Txns, rng: np.random.Generator) -> LabelRows:
        """Legitimate online purchases that the cardholder disputes anyway."""
        rate = self.cfg.labels.friendly_fraud_rate
        chosen = np.flatnonzero(legit.ecom & (rng.random(len(legit)) < rate))
        n = chosen.shape[0]
        sub = legit.take(chosen)
        return LabelRows(
            id_hi=sub.id_hi,
            id_lo=sub.id_lo,
            card=sub.card,
            merchant=sub.merchant,
            txn_ts_ms=sub.ts_ms,
            label_ts_ms=sub.ts_ms + self._delays(rng, n),
            fraud_code=np.full(n, FRAUD_CODES[FraudType.FRIENDLY_FRAUD], dtype=np.int8),
            incident=np.full(n, -1, dtype=np.int64),
            reported=np.ones(n, dtype=np.bool_),
            true_fraud=np.zeros(n, dtype=np.bool_),
        )


def _empty_labels() -> LabelRows:
    z = np.empty(0, dtype=np.int64)
    return LabelRows(
        id_hi=np.empty(0, np.uint64),
        id_lo=np.empty(0, np.uint64),
        card=z,
        merchant=z,
        txn_ts_ms=z,
        label_ts_ms=z,
        fraud_code=np.empty(0, np.int8),
        incident=z,
        reported=np.empty(0, np.bool_),
        true_fraud=np.empty(0, np.bool_),
    )
