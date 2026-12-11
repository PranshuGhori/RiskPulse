"""Simulator configuration.

One YAML file fully determines a dataset. Together with the seed and the package version, it
is recorded in the dataset manifest, so any dataset can be regenerated exactly.

Fraud incident rates are given **per 10,000 customers per day**, so a configuration keeps the
same fraud prevalence when the population is resized.
"""

from __future__ import annotations

from datetime import date
from enum import StrEnum
from pathlib import Path
from typing import Any, Self

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator


class FraudType(StrEnum):
    CARD_TESTING = "card_testing"
    ACCOUNT_TAKEOVER = "account_takeover"
    STOLEN_CARD_POS = "stolen_card_pos"
    FRAUD_RING = "fraud_ring"
    MIMICRY = "mimicry"
    FRIENDLY_FRAUD = "friendly_fraud"  # label noise: legitimate transaction disputed as fraud


# Integer codes used in the columnar arrays (0 = legitimate).
FRAUD_CODES: dict[FraudType, int] = {ft: i + 1 for i, ft in enumerate(FraudType)}
FRAUD_NAMES: dict[int, str] = {v: k.value for k, v in FRAUD_CODES.items()}


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class PopulationConfig(_Strict):
    n_customers: int = Field(default=50_000, ge=100)
    n_merchants: int = Field(default=8_000, ge=100)
    online_merchant_share: float = Field(default=0.25, gt=0, lt=1)
    mean_daily_txns: float = Field(default=1.6, gt=0)
    second_card_prob: float = Field(default=0.2, ge=0, le=1)
    travel_start_prob: float = Field(default=0.004, ge=0, le=1)
    travel_days: tuple[int, int] = (2, 7)
    international_travel_prob: float = Field(default=0.15, ge=0, le=1)
    # Legitimate device novelty. Without it, "new device" would identify fraud perfectly.
    device_churn_prob: float = Field(default=0.003, ge=0, le=1)  # per customer per day
    one_off_device_prob: float = Field(default=0.004, ge=0, le=1)  # per online transaction


class ScenarioConfig(_Strict):
    rate_per_10k: float = Field(ge=0, description="Expected incidents per 10k customers per day")
    report_prob: float = Field(default=0.9, ge=0, le=1)
    active_from_day: int = Field(default=0, ge=0)
    active_until_day: int | None = None

    def active(self, day: int) -> bool:
        return day >= self.active_from_day and (
            self.active_until_day is None or day < self.active_until_day
        )


class ScenariosConfig(_Strict):
    card_testing: ScenarioConfig = ScenarioConfig(rate_per_10k=2.5, report_prob=0.75)
    account_takeover: ScenarioConfig = ScenarioConfig(rate_per_10k=1.5)
    stolen_card_pos: ScenarioConfig = ScenarioConfig(rate_per_10k=1.0)
    mimicry: ScenarioConfig = ScenarioConfig(rate_per_10k=0.8, report_prob=0.85)


class FraudRingConfig(_Strict):
    rings_per_100k: float = Field(default=6.0, ge=0)
    # Total ring incidents scale with the population (like every other scenario). They are
    # spread over the rings, so a small population doesn't get one over-active ring.
    rate_per_10k: float = Field(default=1.2, ge=0)
    devices_per_ring: tuple[int, int] = (2, 4)
    device_rotation_prob: float = Field(default=0.05, ge=0, le=1)
    report_prob: float = Field(default=0.9, ge=0, le=1)
    active_from_day: int = Field(default=0, ge=0)


class CompromiseConfig(_Strict):
    """Merchant breaches. They put cards into a stolen pool that other scenarios draw from."""

    rate_per_10k: float = Field(default=0.1, ge=0)
    capture_prob: float = Field(default=0.6, ge=0, le=1)
    lag_days: tuple[int, int] = (1, 14)
    pool_usage_prob: float = Field(default=0.7, ge=0, le=1)


class LabelConfig(_Strict):
    delay_median_days: float = Field(default=5.0, gt=0)
    delay_sigma: float = Field(default=0.7, ge=0)
    min_delay_hours: float = Field(default=6.0, ge=0)
    max_delay_days: float = Field(default=60.0, gt=0)
    friendly_fraud_rate: float = Field(default=0.0004, ge=0, le=1)


class DriftPhase(_Strict):
    """A window of days in which behaviour shifts (for testing drift monitoring)."""

    name: str
    start_day: int = Field(ge=0)
    end_day: int = Field(gt=0)
    spend_multiplier: float = Field(default=1.0, gt=0)
    ecom_multiplier: float = Field(default=1.0, gt=0)
    fraud_multipliers: dict[FraudType, float] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _order(self) -> Self:
        if self.end_day <= self.start_day:
            raise ValueError(f"drift phase {self.name!r}: end_day must be > start_day")
        return self


class SimulatorConfig(_Strict):
    name: str = "default"
    seed: int = Field(default=42, ge=0)
    start_date: date = date(2026, 1, 5)  # a Monday
    days: int = Field(default=56, ge=1)
    population: PopulationConfig = PopulationConfig()
    scenarios: ScenariosConfig = ScenariosConfig()
    fraud_ring: FraudRingConfig = FraudRingConfig()
    compromise: CompromiseConfig = CompromiseConfig()
    labels: LabelConfig = LabelConfig()
    drift: tuple[DriftPhase, ...] = ()

    @model_validator(mode="after")
    def _drift_in_range(self) -> Self:
        for phase in self.drift:
            if phase.start_day >= self.days:
                raise ValueError(f"drift phase {phase.name!r} starts after the simulation ends")
        return self

    def _phases(self, day: int) -> list[DriftPhase]:
        return [p for p in self.drift if p.start_day <= day < p.end_day]

    def fraud_multiplier(self, fraud_type: FraudType, day: int) -> float:
        m = 1.0
        for p in self._phases(day):
            m *= p.fraud_multipliers.get(fraud_type, 1.0)
        return m

    def spend_multiplier(self, day: int) -> float:
        m = 1.0
        for p in self._phases(day):
            m *= p.spend_multiplier
        return m

    def ecom_multiplier(self, day: int) -> float:
        m = 1.0
        for p in self._phases(day):
            m *= p.ecom_multiplier
        return m

    @classmethod
    def from_yaml(cls, path: str | Path, **overrides: Any) -> SimulatorConfig:
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        return cls.model_validate(_deep_merge(raw, overrides))


def _deep_merge(base: dict[str, Any], overrides: dict[str, Any]) -> dict[str, Any]:
    """Merge ``overrides`` into ``base``. Dotted keys address nested fields
    (``population.n_customers``), and ``None`` values are skipped."""
    out = dict(base)
    for key, value in overrides.items():
        if value is None:
            continue
        head, _, rest = key.partition(".")
        if rest:
            out[head] = _deep_merge(dict(out.get(head) or {}), {rest: value})
        else:
            out[head] = value
    return out
