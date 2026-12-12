"""ADR-0025 label views and the decomposition, on rows whose answers are known by hand."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from riskpulse.features.backfill import DAY_MS
from riskpulse.ml.data import NEVER_LABELLED, SplitData
from riskpulse.ml.decision import APPROVE, DECLINE, REVIEW
from riskpulse.ml.label_audit import (
    decompose,
    fpr_views,
    labelled_by,
    labelled_within,
    maturity_curve,
    window_audit,
)

D = DAY_MS


def _split(ts_days: list[float], label_days: list[float | None], truth: list[int]) -> SplitData:
    n = len(ts_days)
    ts = (np.asarray(ts_days) * D).astype(np.int64)
    lab = np.array(
        [NEVER_LABELLED if x is None else int(x * D) for x in label_days], dtype=np.int64
    )
    ev = (lab != NEVER_LABELLED).astype(np.int8)
    return SplitData(
        name="t", X=np.zeros((n, 1), np.float32), y_asof=ev, y_eventual=ev,
        y_true=np.asarray(truth, np.int8), weight=np.ones(n), ts_ms=ts,
        day=(ts // D).astype(np.int16), amount_cents=np.zeros(n, np.int64),
        card=np.arange(n, dtype=np.int64), fraud_type=np.array([None] * n, dtype=object),
        label_ts_ms=lab,
    )  # fmt: skip


# rows: 0 legit; 1 fraud labelled on day 3 (age 2); 2 fraud labelled day 20 (age 19);
# 3 fraud never reported; 4 friendly fraud (legit, labelled day 4); 5 legit
S = _split(
    [1, 1, 1, 1, 1, 1],
    [None, 3, 20, None, 4, None],
    [0, 1, 1, 1, 0, 0],
)
#                 legit   fraud   fraud    fraud   friendly legit
CODES = np.array([DECLINE, DECLINE, DECLINE, DECLINE, REVIEW, APPROVE], np.int8)


def test_label_views() -> None:
    assert labelled_by(S, 10 * D).tolist() == [False, True, False, False, True, False]
    assert labelled_within(S, 7 * D).tolist() == [False, True, False, False, True, False]
    assert labelled_within(S, 30 * D).tolist() == [False, True, True, False, True, False]


def test_decomposition_as_of_day_10() -> None:
    d = decompose(S, CODES, asof_ms=10 * D)["decline"]
    # Operator at day 10 sees rows 0, 2, 3, 5 as legitimate; 0, 2, 3 are declined.
    assert d["operator_false_positives"] == 3
    assert (d["legitimate"], d["fraud_labelled_later"], d["fraud_never_reported"]) == (1, 1, 1)
    assert d["operator_fpr"] == round(3 / 4, 7)
    assert d["fpr_without_immature"] == round(2 / 3, 7)  # row 2 leaves both sides
    assert d["fpr_without_any_fraud"] == round(1 / 2, 7)  # only true legits remain: 0 and 5
    review = decompose(S, CODES, asof_ms=10 * D)["review"]
    assert review["friendly_labelled_flagged"] == 1  # row 4: labelled fraud, really legit


def test_fpr_views_and_eventual_decomposition() -> None:
    v = fpr_views(S, CODES, asof_ms=10 * D, horizons_days=(7.0,))["decline"]
    assert v["asof"] == 0.75
    assert v["horizon_7d"] == 0.75  # same rows unlabelled within 7 days
    assert v["eventual"] == round(2 / 3, 7)  # rows 0, 3, 5 never labelled; 0 and 3 declined
    assert v["truth"] == round(1 / 3, 7)  # rows 0, 4, 5 legit; only 0 declined
    ev = decompose(S, CODES, asof_ms=None)
    assert ev["view"] == "eventual"
    assert ev["decline"]["fraud_labelled_later"] == 0


def test_maturity_curve_and_window_audit() -> None:
    mc = maturity_curve(S, (1.0, 7.0, 30.0))
    assert mc["true_fraud"]["labels"] == 2
    assert mc["true_fraud"]["share_known_by_day"] == {"1": 0.0, "7": 0.5, "30": 1.0}
    assert mc["friendly_fraud"]["labels"] == 1
    assert mc["true_fraud_reported_share"] == round(2 / 3, 5)
    w = window_audit(S, CODES, asof_ms=10 * D, horizons_days=(7.0,), ages_days=(7.0,))
    assert w["label_age_at_asof"] == {"min_days": 9.0, "max_days": 9.0}
    assert w["maturity_asof"] == round(2 / 3, 5)  # 2 of 3 eventual labels known at day 10


def test_rebuild_reproduces_a_recorded_run_and_detects_tampering(
    features_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import riskpulse.ml.promotion as promo
    from riskpulse.ml.experiment import ExperimentConfig, run_experiment
    from riskpulse.ml.label_audit import run_label_audit
    from tests.unit.ml.test_pipeline import SPLIT_V3, TINY_V3

    ledger = tmp_path / "ledger.jsonl"
    cfg = ExperimentConfig(
        split=SPLIT_V3, n_boot=20, n_jobs=1, ledger=str(ledger), run_ablations=False,
        policy_override=TINY_V3,
    )  # fmt: skip
    report = tmp_path / "report"
    run_experiment(features_dir, report, None, cfg)
    # The run was judged under the tiny windows; the audit rebuilds under the recorded major.
    monkeypatch.setitem(promo.POLICIES, 3, TINY_V3)
    out = run_label_audit(
        features_dir, report, tmp_path / "audit", ledger=ledger, names=("logreg", "hgb")
    )
    assert set(out["models"]) == {"logreg", "hgb"}
    assert (tmp_path / "audit" / "REPORT.md").read_text().startswith("# Label maturity")
    entry = json.loads(ledger.read_text().splitlines()[-1])
    assert entry["decision"] is None
    assert "OI-13" in entry["note"]
    g7 = out["models"]["hgb"]["g7_views"]["decline"]["asof"]
    assert g7["ratio_to_budget"] >= 0
    decision = json.loads((report / "DECISION.json").read_text())
    row = decision["champion"]["details"]["candidates"]["hgb"]["serving"]
    row["G7_threshold_stability"]["decline_fpr"] += 1e-6  # a record that does not match
    (report / "DECISION.json").write_text(json.dumps(decision))
    with pytest.raises(RuntimeError, match="differs from the recorded run"):
        run_label_audit(features_dir, report, tmp_path / "audit2", ledger=ledger, names=("hgb",))
