"""Shared test helpers (importable as ``tests.helpers``)."""

from __future__ import annotations

import pyarrow as pa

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
