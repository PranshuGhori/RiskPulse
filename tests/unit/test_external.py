"""Public-dataset plumbing, tested on synthetic fixtures in each source's format.

The fixtures imitate column layouts only. They contain no real data, so the tests run in
CI without downloads or credentials.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest

from riskpulse.external import adapters
from riskpulse.external.registry import (
    DATASETS,
    DatasetUnavailableError,
    fetch,
    sha256_of,
    verify,
)
from riskpulse.external.tabular import run_tabular, time_split
from riskpulse.features.backfill import FEATURES_FILE, backfill
from riskpulse.simulator.sinks.parquet import load_manifest

DAY_S = 86_400


def _tabformer_csv(path: Path, n_users: int = 30, days: int = 120, seed: int = 0) -> None:
    rng = np.random.default_rng(seed)
    rows = []
    base = pd.Timestamp("2018-01-01")
    for user in range(n_users):
        for _ in range(days * 2):
            t = base + pd.Timedelta(seconds=int(rng.integers(0, days * DAY_S)))
            fraud = rng.random() < 0.01
            amount = rng.lognormal(3.5, 1.0) * (-1 if rng.random() < 0.01 else 1)
            rows.append(
                {
                    "User": user, "Card": int(rng.integers(0, 2)), "Year": t.year,
                    "Month": t.month, "Day": t.day, "Time": f"{t.hour:02d}:{t.minute:02d}",
                    "Amount": f"${amount:.2f}",
                    "Use Chip": "Online Transaction" if fraud or rng.random() < 0.2
                    else "Swipe Transaction",
                    "Merchant Name": str(int(rng.integers(-(10**9), 10**9))),
                    "Merchant City": "X",
                    "Merchant State": "CA" if rng.random() < 0.95 else "Italy",
                    "Zip": 90000.0, "MCC": int(rng.choice([5411, 5812, 5999])), "Errors?": "",
                    "Is Fraud?": "Yes" if fraud else "No",
                }
            )  # fmt: skip
    pd.DataFrame(rows).to_csv(path, index=False)


def _ieee_csvs(root: Path, n: int = 4000, seed: int = 1) -> tuple[Path, Path]:
    rng = np.random.default_rng(seed)
    tx = pd.DataFrame(
        {
            "TransactionID": np.arange(2_987_000, 2_987_000 + n),
            "isFraud": (rng.random(n) < 0.03).astype(int),
            "TransactionDT": np.sort(rng.integers(86_400, 86_400 * 90, n)),
            "TransactionAmt": np.round(rng.lognormal(4, 1, n), 3),
            "ProductCD": rng.choice(list("WHCSR"), n),
            "card1": rng.integers(1000, 1100, n),
            "card2": rng.choice([np.nan, 111.0, 222.0], n),
            "card3": 150.0,
            "card5": 226.0,
            "addr1": rng.choice([np.nan, 315.0], n),
            "addr2": 87.0,
            "P_emaildomain": "example.com",
            "V1": 1.0,  # extra columns must be ignored
        }
    )
    ident = pd.DataFrame(
        {"TransactionID": tx["TransactionID"][::3], "DeviceInfo": "Windows", "id_01": 0.0}
    )
    a, b = root / "train_transaction.csv", root / "train_identity.csv"
    tx.to_csv(a, index=False)
    ident.to_csv(b, index=False)
    return a, b


# --------------------------------------------------------------------------- registry
def test_registry_entries_record_licence_and_citation() -> None:
    for ds in DATASETS.values():
        assert ds.licence
        assert ds.citation
        assert ds.files
        if ds.acquisition == "automatic":
            assert ds.url
            assert set(ds.sha256) == set(ds.files)  # automatic downloads are pinned
        else:
            assert ds.instructions


def test_verify_reports_missing_and_tampered(tmp_path: Path) -> None:
    with pytest.raises(DatasetUnavailableError, match="riskpulse external"):
        verify(DATASETS["tabformer"], tmp_path)
    d = tmp_path / "ulb"
    d.mkdir()
    (d / "dataset_1597.pq").write_bytes(b"tampered")
    with pytest.raises(DatasetUnavailableError, match="pinned"):
        verify(DATASETS["ulb"], tmp_path)


def test_fetch_verifies_pinned_hash(tmp_path: Path) -> None:
    src = tmp_path / "src.pq"
    src.write_bytes(b"payload")
    good = dataclasses.replace(
        DATASETS["ulb"], url=src.as_uri(), sha256={"dataset_1597.pq": sha256_of(src)}
    )
    out = fetch(good, tmp_path / "ext")
    assert out.read_bytes() == b"payload"
    bad = dataclasses.replace(good, sha256={"dataset_1597.pq": "0" * 64})
    with pytest.raises(DatasetUnavailableError, match="pinned"):
        fetch(bad, tmp_path / "ext2")
    assert not list((tmp_path / "ext2" / "ulb").glob("*"))  # nothing half-written kept
    with pytest.raises(DatasetUnavailableError, match="manual"):
        fetch(DATASETS["ieee_cis"], tmp_path)


# --------------------------------------------------------------------------- adapters
def test_tabformer_adapter_to_backfill(tmp_path: Path) -> None:
    csv = tmp_path / "card_transaction.v1.csv"
    _tabformer_csv(csv)
    df = adapters.tabformer_frame(csv)
    assert set(adapters.CANONICAL) <= set(df.columns)
    m1 = adapters.write_canonical(df, tmp_path / "c1", dataset="tabformer", sources={"x": "1"})
    m2 = adapters.write_canonical(df, tmp_path / "c2", dataset="tabformer", sources={"x": "1"})
    assert m1["fingerprint"] == m2["fingerprint"]  # deterministic ids and files
    assert m1["rows"] < len(df)  # refunds dropped
    assert "is_new_device" in m1["degraded_features"]
    labels = pq.read_table(tmp_path / "c1" / "labels").to_pandas()
    txns = pq.read_table(tmp_path / "c1" / "transactions").to_pandas()
    merged = labels.merge(txns[["txn_id", "event_ts"]], on="txn_id")
    delay = (merged["label_ts"] - merged["event_ts"]).dt.total_seconds() / DAY_S
    assert np.allclose(delay, 30.0)
    assert load_manifest(tmp_path / "c1")["config"]["start_date"] == "2018-01-01"
    man = backfill(tmp_path / "c1", tmp_path / "f")
    assert man["rows"] == m1["rows"]
    assert pq.read_metadata(tmp_path / "f" / FEATURES_FILE).num_rows == m1["rows"]


def test_tabformer_window_and_user_filters(tmp_path: Path) -> None:
    csv = tmp_path / "t.csv"
    _tabformer_csv(csv, n_users=10, days=60)
    df = adapters.tabformer_frame(csv, start="2018-01-15", end="2018-02-01", max_users=5)
    ts = pd.to_datetime(df["event_ts_ms"], unit="ms", utc=True)
    assert ts.min() >= pd.Timestamp("2018-01-15", tz="UTC")
    assert ts.max() < pd.Timestamp("2018-02-01", tz="UTC")
    assert df["customer_id"].nunique() <= 5
    with pytest.raises(ValueError, match="no TabFormer rows"):
        adapters.tabformer_frame(csv, start="2030-01-01")


def test_ieee_adapter(tmp_path: Path) -> None:
    a, b = _ieee_csvs(tmp_path)
    df = adapters.ieee_frame(a, b)
    assert len(df) == 4000
    assert df["channel"].eq("ecom").all()
    assert df["device_id"].notna().sum() == len(range(0, 4000, 3))
    assert df["card_id"].str.startswith("K").all()
    assert df["card_id"].str.count("-").eq(4).all()
    assert df["card_id"].str.contains("NA").any()  # missing parts are explicit
    m = adapters.write_canonical(df, tmp_path / "c", dataset="ieee_cis", sources={})
    assert m["days"] >= 89
    no_ident = adapters.ieee_frame(a, None)
    assert no_ident["device_id"].isna().all()


def test_write_canonical_rejects_missing_columns(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="lacks columns"):
        adapters.write_canonical(pd.DataFrame({"card_id": []}), tmp_path, dataset="x", sources={})


@pytest.mark.parametrize(("days", "delay"), [(182, 30.0), (120, 30.0), (365, 45.0)])
def test_split_days_for(days: int, delay: float) -> None:
    tr, va, te, cutoff = adapters.split_days_for(days, delay)
    assert tr[0] >= 7
    assert tr[1] == va[0]
    assert va[1] <= cutoff == te[0]
    assert te[1] == days
    assert cutoff - va[1] >= min(delay, days - 7 - va[1])


def test_split_days_for_rejects_short_datasets() -> None:
    with pytest.raises(ValueError, match="too short"):
        adapters.split_days_for(20, 30.0)


# --------------------------------------------------------------------------- tabular
def test_time_split_is_ordered() -> None:
    t = np.random.default_rng(0).permutation(1000).astype(float)
    a, b, c = time_split(t)
    assert t[a].max() < t[b].min()
    assert t[b].max() < t[c].min()
    assert len(a) + len(b) + len(c) == 1000


def test_run_tabular_on_synthetic_data() -> None:
    rng = np.random.default_rng(0)
    n = 6000
    y = (rng.random(n) < 0.03).astype(np.int8)
    X = rng.normal(size=(n, 5))
    X[:, 0] += 2.5 * y
    X[:, 4] = np.log1p(rng.lognormal(3, 1, n))
    r = run_tabular(X, y, np.arange(n, dtype=float), np.expm1(X[:, 4]), amount_col=4, n_boot=10)
    models = r["models"]
    assert models["logreg"]["test_ranking"]["pr_auc"]["value"] > 0.3
    assert models["prior"]["test_ranking"]["pr_auc"]["value"] < 0.1
    assert r["champion"] != "prior"
    assert 0 <= r["ablation_random_split"]["pr_auc"] <= 1
