"""Adapters: public transaction logs -> the RiskPulse canonical dataset layout.

Output is the same directory layout the simulator writes (``transactions/``, ``labels/``,
``ground_truth/``, ``manifest.json``), so the unchanged feature backfill and experiment run
on it. Everything an adapter has to *assume* is recorded in the manifest and the report:

* **Label timing.** Public datasets carry a fraud flag but no report time. Labels are
  given ``label_ts = event_ts + label_delay_days`` (default 30 days, a conservative
  chargeback horizon). Training labels as of the cutoff then include only fraud at least
  that old, as in production.
* **Missing fields.** Fields the source lacks (coordinates, device, IP, MCC) become neutral
  values. Features built from them are then constant and carry no signal. The report shows
  which features were degraded, so nothing silently pretends to work.
* **Ids** are deterministic: UUIDv5 over (dataset, source row key), so re-running an
  adapter reproduces the dataset byte for byte (manifest fingerprint).
"""

from __future__ import annotations

import hashlib
import json
import uuid
from collections.abc import Iterable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from riskpulse.external.registry import sha256_of
from riskpulse.simulator.output import LABEL_SCHEMA, TRANSACTION_SCHEMA, TRUTH_SCHEMA
from riskpulse.simulator.sinks.parquet import MANIFEST

DAY_MS = 86_400_000
_NS = uuid.UUID("6f1c1d2e-5b0a-4c55-9a0e-6a8f1b2c3d4e")  # RiskPulse adapter namespace

CANONICAL = [
    "event_ts_ms", "card_id", "customer_id", "merchant_id", "mcc", "amount_cents",
    "channel", "lat", "lon", "issuer_country", "merchant_country", "device_id",
    "ip_address", "is_fraud", "row_key",
]  # fmt: skip

# Feature degradations per adapter, reported with results.
DEGRADED: dict[str, list[str]] = {
    "tabformer": [
        "log_km_from_last", "log_speed_kmh", "log_km_from_centroid",  # no coordinates
        "is_new_device", "card_log_devices", "device_cards_24h", "ip_cards_24h",  # no device/IP
    ],
    "ieee_cis": [
        "mcc", "log_km_from_last", "log_speed_kmh", "log_km_from_centroid",
        "ip_cards_24h", "is_new_country", "is_cross_border",
    ],
}  # fmt: skip


def _opt_str(col: pd.Series) -> list[str | None]:
    """Optional string column -> list with real ``None`` (pandas may hold NaN/NA)."""
    return [None if pd.isna(v) else str(v) for v in col.tolist()]


def _txn_ids(dataset: str, keys: Iterable[str]) -> list[str]:
    return [str(uuid.uuid5(_NS, f"{dataset}:{k}")) for k in keys]


def write_canonical(
    df: pd.DataFrame,
    out: Path,
    *,
    dataset: str,
    sources: dict[str, str],
    label_delay_days: float = 30.0,
    params: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Write a canonical dataset from a frame with the ``CANONICAL`` columns."""
    missing = set(CANONICAL) - set(df.columns)
    if missing:
        raise ValueError(f"adapter frame lacks columns {sorted(missing)}")
    df = df[df["amount_cents"] > 0].copy()  # refunds/reversals are not authorisations
    df["txn_id"] = _txn_ids(dataset, df["row_key"].astype(str))
    df = df.sort_values(["event_ts_ms", "txn_id"], kind="mergesort").reset_index(drop=True)
    start_ms = int(df["event_ts_ms"].min() // DAY_MS * DAY_MS)
    df["day"] = (df["event_ts_ms"] - start_ms) // DAY_MS
    delay_ms = int(label_delay_days * DAY_MS)

    out.mkdir(parents=True, exist_ok=True)
    files: list[Path] = []
    ts_type = pa.timestamp("ms", tz="UTC")
    for day in sorted(df["day"].unique().tolist()):
        g = df[df["day"] == day]
        date = datetime.fromtimestamp((start_ms + int(day) * DAY_MS) / 1000, UTC).date()
        part = f"date={date.isoformat()}"
        txn = pa.Table.from_pydict(
            {
                "txn_id": g["txn_id"].tolist(),
                "event_ts": pa.array(g["event_ts_ms"].to_numpy(), pa.int64()).cast(ts_type),
                "card_id": g["card_id"].tolist(),
                "customer_id": g["customer_id"].tolist(),
                "merchant_id": g["merchant_id"].tolist(),
                "mcc": pa.array(g["mcc"].to_numpy(), pa.int16()),
                "amount_cents": pa.array(g["amount_cents"].to_numpy(), pa.int64()),
                "currency": ["USD"] * len(g),
                "channel": g["channel"].tolist(),
                "lat": pa.array(g["lat"].to_numpy(), pa.float64()),
                "lon": pa.array(g["lon"].to_numpy(), pa.float64()),
                "issuer_country": g["issuer_country"].tolist(),
                "merchant_country": g["merchant_country"].tolist(),
                "device_id": _opt_str(g["device_id"]),
                "ip_address": _opt_str(g["ip_address"]),
            },
            schema=TRANSACTION_SCHEMA,
        )
        fraud = g[g["is_fraud"].astype(bool)]
        label_ts = pa.array(fraud["event_ts_ms"].to_numpy() + delay_ms, pa.int64()).cast(ts_type)
        labels = pa.Table.from_pydict(
            {
                "txn_id": fraud["txn_id"].tolist(),
                "card_id": fraud["card_id"].tolist(),
                "merchant_id": fraud["merchant_id"].tolist(),
                "label_ts": label_ts,
                "is_fraud": [True] * len(fraud),
                "source": ["chargeback"] * len(fraud),
            },
            schema=LABEL_SCHEMA,
        )
        truth = pa.Table.from_pydict(
            {
                "txn_id": fraud["txn_id"].tolist(),
                "card_id": fraud["card_id"].tolist(),
                "event_ts": pa.array(fraud["event_ts_ms"].to_numpy(), pa.int64()).cast(ts_type),
                "fraud_type": ["unknown"] * len(fraud),
                "is_true_fraud": [True] * len(fraud),
                "incident_id": pa.array(np.arange(len(fraud)), pa.int64()),
                "reported": [True] * len(fraud),
                "label_ts": label_ts,
            },
            schema=TRUTH_SCHEMA,
        )
        for sub, table in (("transactions", txn), ("labels", labels), ("ground_truth", truth)):
            path = out / sub / part / "part-0.parquet"
            path.parent.mkdir(parents=True, exist_ok=True)
            pq.write_table(table, path, compression="zstd")
            files.append(path)

    h = hashlib.sha256()
    h.update(json.dumps({"sources": sources, "delay": label_delay_days, "params": params},
                        sort_keys=True).encode())  # fmt: skip
    for f in sorted(files):
        h.update(f.relative_to(out).as_posix().encode())
        h.update(sha256_of(f).encode())
    manifest = {
        "dataset": dataset,
        "fingerprint": h.hexdigest(),
        "adapter": True,
        "sources_sha256": sources,
        "label_delay_days": label_delay_days,
        "params": params or {},
        "degraded_features": DEGRADED.get(dataset, []),
        "rows": len(df),
        "frauds": int(df["is_fraud"].sum()),
        "days": int(df["day"].max()) + 1,
        "config": {
            "name": dataset,
            "start_date": datetime.fromtimestamp(start_ms / 1000, UTC).date().isoformat(),
        },
    }
    (out / MANIFEST).write_text(json.dumps(manifest, indent=2) + "\n", "utf-8")
    return manifest


# --------------------------------------------------------------------------- TabFormer
def tabformer_frame(
    csv: Path, *, start: str | None = None, end: str | None = None, max_users: int | None = None
) -> pd.DataFrame:
    """Map IBM TabFormer ``card_transaction.v1.csv`` to canonical columns.

    ``start``/``end`` (ISO dates) select a window and ``max_users`` keeps the lowest user
    ids, so a laptop can run a representative slice of the 24M rows.
    """
    cols = ["User", "Card", "Year", "Month", "Day", "Time", "Amount", "Use Chip",
            "Merchant Name", "Merchant State", "MCC", "Is Fraud?"]  # fmt: skip
    chunks = []
    reader = pd.read_csv(csv, usecols=cols, chunksize=1_000_000, dtype={"Merchant Name": str})
    for raw in reader:
        chunk = raw if max_users is None else raw[raw["User"] < max_users]
        hhmm = chunk["Time"].str.split(":", expand=True).astype(int)
        ts = pd.to_datetime(
            {"year": chunk["Year"], "month": chunk["Month"], "day": chunk["Day"],
             "hour": hhmm[0], "minute": hhmm[1]},
            utc=True,
        )  # fmt: skip
        if start is not None:
            keep = ts >= pd.Timestamp(start, tz="UTC")
            chunk, ts = chunk[keep], ts[keep]
        if end is not None:
            keep = ts < pd.Timestamp(end, tz="UTC")
            chunk, ts = chunk[keep], ts[keep]
        if chunk.empty:
            continue
        online = chunk["Use Chip"].str.contains("Online", na=False)
        state = chunk["Merchant State"].fillna("")
        us = state.str.fullmatch(r"[A-Z]{2}") | online
        amount = chunk["Amount"].str.replace("$", "", regex=False).astype(float)
        chunks.append(
            pd.DataFrame(
                {
                    "event_ts_ms": ts.dt.as_unit("ms").astype(
                        "int64"
                    ),  # explicit unit: pandas 3 defaults to us
                    "card_id": "U" + chunk["User"].astype(str) + "-" + chunk["Card"].astype(str),
                    "customer_id": "U" + chunk["User"].astype(str),
                    "merchant_id": "M" + chunk["Merchant Name"].astype(str),
                    "mcc": chunk["MCC"].astype(int),
                    "amount_cents": np.round(amount * 100).astype(np.int64),
                    "channel": np.where(online, "ecom", "pos"),
                    "lat": 0.0,
                    "lon": 0.0,
                    "issuer_country": "US",
                    "merchant_country": np.where(us, "US", state.str[:2].str.upper()),
                    "device_id": None,
                    "ip_address": None,
                    "is_fraud": (chunk["Is Fraud?"] == "Yes").to_numpy(),
                    "row_key": chunk.index.astype(str),
                }
            )
        )
    if not chunks:
        raise ValueError("no TabFormer rows in the selected window")
    return pd.concat(chunks, ignore_index=True)


# --------------------------------------------------------------------------- IEEE-CIS
IEEE_REFERENCE = "2017-12-01"  # TransactionDT is seconds from an undisclosed reference


def ieee_frame(transaction_csv: Path, identity_csv: Path | None) -> pd.DataFrame:
    """Map IEEE-CIS train files to canonical columns.

    The card key follows a common reconstruction (card1, card2, card3, card5, addr1). It is
    an approximation: the competition does not publish card ids. ``ProductCD`` stands in
    for the merchant, and ``DeviceInfo`` (identity table) for the device.
    """
    cols = ["TransactionID", "isFraud", "TransactionDT", "TransactionAmt", "ProductCD",
            "card1", "card2", "card3", "card5", "addr1", "addr2", "P_emaildomain"]  # fmt: skip
    t = pd.read_csv(transaction_csv, usecols=cols)
    if identity_csv is not None and identity_csv.exists():
        ident = pd.read_csv(identity_csv, usecols=["TransactionID", "DeviceInfo"])
        t = t.merge(ident, on="TransactionID", how="left")
    else:
        t["DeviceInfo"] = None
    ref_ms = int(pd.Timestamp(IEEE_REFERENCE, tz="UTC").value // 1_000_000)
    # Missing parts become "NA" explicitly (pandas 3 keeps NA through astype(str)).
    parts = [
        t[c].astype("Int64").astype("string").fillna("NA")
        for c in ("card1", "card2", "card3", "card5", "addr1")
    ]
    card = parts[0].str.cat(pd.concat(parts[1:], axis=1), sep="-")
    return pd.DataFrame(
        {
            "event_ts_ms": ref_ms + t["TransactionDT"].astype(np.int64) * 1000,
            "card_id": "K" + card,
            "customer_id": "K" + card,
            "merchant_id": "P" + t["ProductCD"].astype(str),
            "mcc": 0,
            "amount_cents": np.round(t["TransactionAmt"] * 100).astype(np.int64),
            "channel": "ecom",
            "lat": 0.0,
            "lon": 0.0,
            "issuer_country": "US",
            "merchant_country": "US",
            "device_id": t["DeviceInfo"].where(t["DeviceInfo"].notna(), None),
            "ip_address": None,
            "is_fraud": t["isFraud"].astype(bool).to_numpy(),
            "row_key": t["TransactionID"].astype(str),
        }
    )


def split_days_for(n_days: int, label_delay_days: float) -> tuple[
    tuple[int, int], tuple[int, int], tuple[int, int], int
]:  # fmt: skip
    """Temporal split for an adapted dataset of ``n_days``.

    Burn-in ~8%, train to 55%, validation to 70%. The cutoff is placed after validation by
    the assumed label delay, so validation labels are fully matured at training time. Test
    runs from the cutoff to the end.
    """
    burn = max(7, n_days // 12)
    train_end = int(n_days * 0.55)
    valid_end = int(n_days * 0.70)
    cutoff = min(n_days - 7, valid_end + int(np.ceil(label_delay_days)))
    if not burn < train_end < valid_end <= cutoff < n_days:
        raise ValueError(f"{n_days} days is too short for the temporal protocol")
    return (burn, train_end), (train_end, valid_end), (cutoff, n_days), cutoff
