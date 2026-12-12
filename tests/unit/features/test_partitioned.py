"""The entity-partitioned plan (ADR-0023) reproduces the reference backfill bit for bit."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pyarrow.compute as pc
import pyarrow.parquet as pq
import pytest

from riskpulse.features.backfill import FEATURES_FILE
from riskpulse.features.partitioned import load_inputs, replay_partitioned
from riskpulse.features.spec import FEATURE_NAMES


def test_partitioned_replay_is_bit_identical_to_the_reference(features_dir: Path) -> None:
    txns, labels = load_inputs(features_dir.parent / "sim")
    assert labels["merchant_id"].notna().any()  # the merchant chargeback path is exercised
    assert txns["device_id"].isna().any()  # and so is the no-device default
    got = replay_partitioned(txns, labels)
    ref = pq.read_table(features_dir / FEATURES_FILE, columns=["txn_id", *FEATURE_NAMES])
    assert got["txn_id"].tolist() == ref.column("txn_id").to_pylist()  # canonical order
    for name in FEATURE_NAMES:
        a = got[name].to_numpy(np.float32)
        b = ref.column(name).to_numpy()
        assert a.dtype == b.dtype == np.float32
        # Bitwise: the same code computed both, so no tolerance applies.
        assert np.array_equal(a.view(np.uint32), b.view(np.uint32)), name


def test_partitioned_replay_does_not_depend_on_input_order(features_dir: Path) -> None:
    txns, labels = load_inputs(features_dir.parent / "sim")
    a = replay_partitioned(txns, labels)
    shuffled = txns.sample(frac=1.0, random_state=7)
    b = replay_partitioned(shuffled, labels.sample(frac=1.0, random_state=8))
    assert a.equals(b)


@pytest.mark.parametrize("column", ["card_id", "merchant_id"])
def test_every_row_has_its_entity(features_dir: Path, column: str) -> None:
    txns, _ = load_inputs(features_dir.parent / "sim")
    assert txns[column].notna().all()


def test_compare_backfills_detects_a_one_ulp_change_and_reordering(
    features_dir: Path, tmp_path: Path
) -> None:
    import shutil

    import pyarrow as pa

    from riskpulse.features.backfill import OUTPUT_SCHEMA
    from riskpulse.features.spark_backfill import compare_backfills

    same = compare_backfills(features_dir, features_dir)
    assert same["identical"]
    assert same["columns"]["label_ts_ms"]["rows_differing"] == 0  # nulls compare equal

    t = pq.read_table(features_dir / FEATURES_FILE)

    def variant(name: str, table: pa.Table) -> Path:
        d = tmp_path / name
        shutil.copytree(features_dir, d)
        pq.write_table(table.cast(OUTPUT_SCHEMA), d / FEATURES_FILE)
        return d

    col = "merchant_cb_rate_30d"
    x = t.column(col).to_numpy().copy()
    x[5] = np.nextafter(x[5], np.float32(np.inf))  # one unit in the last place
    one_ulp = compare_backfills(features_dir, variant("ulp", t.set_column(
        t.schema.get_field_index(col), col, pa.array(x, pa.float32()))))  # fmt: skip
    assert not one_ulp["identical"]
    assert one_ulp["columns"][col]["rows_differing"] == 1
    assert 0 < one_ulp["columns"][col]["max_abs_diff"] < 1e-6

    fraud = t.column("is_true_fraud").to_numpy(zero_copy_only=False).copy()
    fraud[0] = not fraud[0]
    meta = compare_backfills(features_dir, variant("meta", t.set_column(
        t.schema.get_field_index("is_true_fraud"), "is_true_fraud", pa.array(fraud))))  # fmt: skip
    assert meta["columns"]["is_true_fraud"]["rows_differing"] == 1

    day0 = t.filter(pc.equal(t.column("day"), 0))
    swapped = pa.concat_tables([day0.slice(1, 1), day0.slice(0, 1), t.slice(2)])
    order = compare_backfills(features_dir, variant("order", swapped))
    assert not order["identical"]
    assert order["columns"]["txn_id"]["rows_differing"] == 2


def test_backfill_refuses_to_replace_another_specs_output(
    features_dir: Path, tmp_path: Path
) -> None:
    import json
    import shutil

    from riskpulse.features.backfill import MANIFEST_FILE, backfill

    out = tmp_path / "old"
    shutil.copytree(features_dir, out)
    man = json.loads((out / MANIFEST_FILE).read_text())
    man["feature_spec_version"] = "2-old"
    (out / MANIFEST_FILE).write_text(json.dumps(man))
    before = (out / "features.parquet").read_bytes()
    with pytest.raises(FileExistsError, match="spec 2-old"):
        backfill(features_dir.parent / "sim", out)
    assert (out / "features.parquet").read_bytes() == before  # untouched
