"""Reproducibility guarantees (ARCHITECTURE §3, 'Reproducibility')."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from riskpulse.simulator.columns import format_uuids, random_uuid4_halves
from riskpulse.simulator.output import opaque
from riskpulse.simulator.sinks.parquet import generate_dataset, load_manifest
from tests.helpers import tiny_config


def test_same_seed_gives_byte_identical_dataset(tmp_path: Path) -> None:
    cfg = tiny_config(days=4)
    a = generate_dataset(cfg, tmp_path / "a")
    b = generate_dataset(cfg, tmp_path / "b")
    assert a["files"] == b["files"]
    assert a["fingerprint"] == b["fingerprint"]
    assert load_manifest(tmp_path / "a")["fingerprint"] == a["fingerprint"]


def test_different_seed_changes_dataset(tmp_path: Path) -> None:
    a = generate_dataset(tiny_config(days=2, seed=1), tmp_path / "a")
    b = generate_dataset(tiny_config(days=2, seed=2), tmp_path / "b")
    assert a["fingerprint"] != b["fingerprint"]


def test_refuses_to_overwrite_without_flag(tmp_path: Path) -> None:
    cfg = tiny_config(days=1)
    generate_dataset(cfg, tmp_path / "a")
    with pytest.raises(FileExistsError):
        generate_dataset(cfg, tmp_path / "a")
    generate_dataset(cfg, tmp_path / "a", overwrite=True)


def test_legit_traffic_independent_of_fraud_config() -> None:
    """Independent RNG streams: changing fraud settings must not perturb legitimate traffic,
    so that drift experiments compare like with like."""
    from riskpulse.simulator.engine import Simulator  # noqa: PLC0415

    base = Simulator(tiny_config(days=3))
    noisy = Simulator(tiny_config(days=3, scenarios={"card_testing": {"rate_per_10k": 40.0}}))
    for da, db in zip(base.run(), noisy.run(), strict=True):
        la, lb = da.txns.take(da.txns.fraud_code == 0), db.txns.take(db.txns.fraud_code == 0)
        np.testing.assert_array_equal(la.id_hi, lb.id_hi)
        np.testing.assert_array_equal(la.amount_cents, lb.amount_cents)
        np.testing.assert_array_equal(la.ts_ms, lb.ts_ms)


def test_uuid_formatting() -> None:
    hi, lo = random_uuid4_halves(np.random.default_rng(0), 3)
    ids = format_uuids(hi, lo)
    assert all(len(i) == 36 and i[14] == "4" and i[19] in "89ab" for i in ids)


@settings(max_examples=50)
@given(st.lists(st.integers(min_value=0, max_value=2**62), min_size=2, max_size=200, unique=True))
def test_opaque_ids_are_collision_free(ids: list[int]) -> None:
    """SplitMix64's finaliser is a bijection, so distinct ids always stay distinct."""
    out = opaque(np.array(ids, dtype=np.int64), salt=12345)
    assert len(set(out.tolist())) == len(ids)


def test_opaque_ids_hide_ordering() -> None:
    out = opaque(np.arange(1000, dtype=np.int64), salt=1).astype(np.float64)
    corr = np.corrcoef(np.arange(1000), out)[0, 1]
    assert abs(corr) < 0.1
