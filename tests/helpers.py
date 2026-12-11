"""Shared test helpers (importable as ``tests.helpers``)."""

from __future__ import annotations

import pyarrow as pa

from riskpulse.features.engine import FeatureEngine, LabelIn, TxnIn
from riskpulse.simulator.config import PopulationConfig, SimulatorConfig
from riskpulse.simulator.engine import DayOutput, Simulator
from riskpulse.simulator.output import Formatter


def tiny_config(**overrides: object) -> SimulatorConfig:
    base: dict[str, object] = {
        "name": "tiny",
        "seed": 11,
        "days": 10,
        "population": PopulationConfig(n_customers=2_000, n_merchants=1_000),
        # A tiny population would see only ~1 incident of the rarer scenarios. Raise the rates so
        # every signature is exercised, while keeping prevalence realistic (<1%).
        "scenarios": {
            "card_testing": {"rate_per_10k": 3.0},
            "account_takeover": {"rate_per_10k": 3.0},
            "stolen_card_pos": {"rate_per_10k": 3.0},
            "mimicry": {"rate_per_10k": 4.0},
        },
        "fraud_ring": {"rings_per_100k": 50, "rate_per_10k": 3.0},
    }
    base.update(overrides)
    return SimulatorConfig.model_validate(base)


class SimRun:
    def __init__(self, cfg: SimulatorConfig) -> None:
        self.cfg = cfg
        self.sim = Simulator(cfg)
        self.fmt = Formatter(self.sim.pop, cfg.seed)
        self.days: list[DayOutput] = list(self.sim.run())
        self.transactions = pa.concat_tables([self.fmt.transactions(d.txns) for d in self.days])
        self.truth = pa.concat_tables([self.fmt.truth(d.labels) for d in self.days])
        self.labels = pa.concat_tables([self.fmt.labels(d.labels) for d in self.days])


def canonical_events(run: SimRun) -> tuple[list[TxnIn], list[LabelIn]]:
    """Transactions in canonical (event_ts, txn_id) order and labels in label-time order."""
    t = run.transactions.sort_by([("event_ts", "ascending"), ("txn_id", "ascending")])
    ts = t.column("event_ts").cast(pa.int64()).to_pylist()
    cols = {n: t.column(n).to_pylist() for n in t.column_names}
    txns = [
        TxnIn(
            cols["txn_id"][i],
            ts[i],
            cols["card_id"][i],
            cols["merchant_id"][i],
            cols["mcc"][i],
            cols["amount_cents"][i],
            cols["channel"][i] == "ecom",
            cols["lat"][i],
            cols["lon"][i],
            cols["issuer_country"][i],
            cols["merchant_country"][i],
            cols["device_id"][i],
            cols["ip_address"][i],
        )
        for i in range(t.num_rows)
    ]
    lab = run.labels.sort_by([("label_ts", "ascending"), ("txn_id", "ascending")])
    lts = lab.column("label_ts").cast(pa.int64()).to_pylist()
    labels = [
        LabelIn(tid, lts[i], card, merch)
        for i, (tid, card, merch) in enumerate(
            zip(
                lab.column("txn_id").to_pylist(),
                lab.column("card_id").to_pylist(),
                lab.column("merchant_id").to_pylist(),
                strict=True,
            )
        )
    ]
    return txns, labels


def reference_features(txns: list[TxnIn], labels: list[LabelIn]) -> list[tuple[float, ...]]:
    """The specification: the reference engine over the canonical stream."""
    eng = FeatureEngine(dedupe_ttl_ms=None)
    out, li = [], 0
    for t in txns:
        while li < len(labels) and labels[li].ts <= t.ts:
            eng.on_label(labels[li])
            li += 1
        out.append(eng.on_transaction(t))
    return out
