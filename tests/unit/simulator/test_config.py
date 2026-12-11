from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from riskpulse.simulator.config import FraudType, SimulatorConfig

CONFIGS = Path(__file__).parents[3] / "configs" / "simulator"


@pytest.mark.parametrize("name", ["default", "small", "drift"])
def test_shipped_configs_load(name: str) -> None:
    cfg = SimulatorConfig.from_yaml(CONFIGS / f"{name}.yaml")
    assert cfg.name == name


def test_overrides_use_dotted_paths_and_skip_none() -> None:
    cfg = SimulatorConfig.from_yaml(
        CONFIGS / "small.yaml", seed=99, days=None, **{"population.n_customers": 500}
    )
    assert cfg.seed == 99
    assert cfg.days == 14  # None override ignored
    assert cfg.population.n_customers == 500
    assert cfg.population.n_merchants == 1500  # sibling preserved


def test_unknown_keys_rejected() -> None:
    with pytest.raises(ValidationError):
        SimulatorConfig.model_validate({"populaton": {}})


def test_drift_multipliers_compose() -> None:
    cfg = SimulatorConfig.from_yaml(CONFIGS / "drift.yaml")
    assert cfg.spend_multiplier(10) == 1.0
    assert cfg.spend_multiplier(30) == 1.25
    assert cfg.fraud_multiplier(FraudType.MIMICRY, 30) == 1.0
    assert cfg.fraud_multiplier(FraudType.MIMICRY, 36) == 3.0
    assert cfg.ecom_multiplier(41) == 1.3
    assert cfg.ecom_multiplier(42) == 1.0


def test_drift_phase_validation() -> None:
    with pytest.raises(ValidationError, match="end_day"):
        SimulatorConfig.model_validate({"drift": [{"name": "x", "start_day": 5, "end_day": 5}]})
    with pytest.raises(ValidationError, match="after the simulation ends"):
        SimulatorConfig.model_validate(
            {"days": 7, "drift": [{"name": "x", "start_day": 9, "end_day": 10}]}
        )
