"""Novelty ablation: does the autoencoder help on fraud the labels never covered? (ADR-0018 §6)

For each attack type, the type's rows are removed from the training and validation windows,
as if the attack had not existed yet. The selected configurations are retrained, two stackers
are refit (with and without the autoencoder), and recall on the held-out type is measured in
the test window at the 1 % review threshold fixed on validation.

The test window is already burned (ADR-0015): this is reporting, and it decides nothing.
Thresholds are applied to raw scores. Every calibrator is monotone, so "the threshold that
gives 1 % FPR on validation" is the same alert set before and after calibration, apart from
isotonic ties, and raw scores avoid fitting five calibrators per type.
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np
from numpy.typing import NDArray

from riskpulse.ml import models as zoo
from riskpulse.ml.data import SplitData
from riskpulse.ml.deep import AutoencoderConfig, AutoencoderModel, MLPConfig, MLPModel
from riskpulse.ml.ensemble import StackedEnsemble, transform_score
from riskpulse.ml.metrics import threshold_for_fpr
from riskpulse.observability.logging import get_logger

log = get_logger(__name__)

NOVELTY_TYPES: tuple[str, ...] = (
    "card_testing",
    "account_takeover",
    "stolen_card_pos",
    "fraud_ring",
    "mimicry",
)
REVIEW_FPR = 0.01
REPORTED = ("hgb", "mlp", "autoencoder", "ensemble_without_ae", "ensemble")


def _fit(model: Any, d: SplitData) -> None:
    if isinstance(model, MLPModel | AutoencoderModel):
        model.fit(d.X, d.y_asof, d.weight, ts=d.ts_ms)
    else:
        model.fit(d.X, d.y_asof, d.weight)


def _recall_at_valid_threshold(
    raw_va: NDArray[Any], y_va: NDArray[Any], raw_te: NDArray[Any], te: SplitData, ft: str
) -> dict[str, float]:
    thr = threshold_for_fpr(y_va, raw_va, REVIEW_FPR)
    alert = raw_te > thr
    held = te.fraud_type == ft
    legit = te.y_true == 0
    # FPR-matched view: the threshold giving 1 % FPR on the test window's legitimate rows.
    # A model whose validation threshold does not hold on test (score drift) is otherwise
    # credited with recall it buys with false positives.
    thr_matched = threshold_for_fpr(te.y_true, raw_te, REVIEW_FPR)
    return {
        "recall_held_out_type": round(float(alert[held].mean()), 4),
        "test_fpr_legit": round(float(alert[legit].mean()), 5),
        "recall_at_test_fpr_1pct": round(float((raw_te > thr_matched)[held].mean()), 4),
    }


def _scores_for(
    models: dict[str, Any], d: SplitData
) -> tuple[dict[str, NDArray[np.float64]], dict[str, NDArray[np.float64]]]:
    """Raw scores per base and per stacker input column (scored once per window)."""
    raw = {n: np.asarray(m.score(d.X), dtype=np.float64) for n, m in models.items()}
    z = {n: transform_score(raw[n], models[n].produces_probability) for n in models}
    return raw, z


def run_novelty_ablation(
    splits: dict[str, SplitData],
    *,
    hgb_params: dict[str, Any],
    mlp_config: MLPConfig,
    ae_config: AutoencoderConfig,
    seen_models: dict[str, Any],
    seed: int,
    types: tuple[str, ...] = NOVELTY_TYPES,
) -> dict[str, Any]:
    tr, va, te = splits["train"], splits["valid"], splits["test"]
    out: dict[str, Any] = {"review_fpr": REVIEW_FPR, "types": {}}

    # Reference: the main run's models (hgb, mlp, autoencoder, ensemble), which saw every type.
    seen_raw_va = {n: np.asarray(m.score(va.X), np.float64) for n, m in seen_models.items()}
    seen_raw_te = {n: np.asarray(m.score(te.X), np.float64) for n, m in seen_models.items()}

    for ft in types:
        if not (te.fraud_type == ft).any():
            continue
        t0 = time.perf_counter()
        trx, vax = tr.subset(tr.fraud_type != ft), va.subset(va.fraud_type != ft)
        models: dict[str, Any] = {
            "hgb": zoo.hgb(seed=seed, **hgb_params),
            "mlp": MLPModel(mlp_config),
            "autoencoder": AutoencoderModel(ae_config),
        }
        for m in models.values():
            _fit(m, trx)
        raw_va, z_va = _scores_for(models, vax)
        raw_te, z_te = _scores_for(models, te)
        for name, cols in (("ensemble_without_ae", ("hgb", "mlp")), ("ensemble", tuple(models))):
            stack = StackedEnsemble({}).fit_matrix(
                np.column_stack([z_va[c] for c in cols]), vax.y_asof
            )
            raw_va[name] = stack.score_matrix(np.column_stack([z_va[c] for c in cols]))
            raw_te[name] = stack.score_matrix(np.column_stack([z_te[c] for c in cols]))
        held_out = {
            n: _recall_at_valid_threshold(raw_va[n], vax.y_asof, raw_te[n], te, ft)
            for n in REPORTED
        }
        seen = {
            n: _recall_at_valid_threshold(seen_raw_va[n], va.y_asof, seen_raw_te[n], te, ft)
            for n in seen_models
        }
        out["types"][ft] = {
            "test_rows_of_type": int((te.fraud_type == ft).sum()),
            "train_rows_removed": int((tr.fraud_type == ft).sum()),
            "valid_rows_removed": int((va.fraud_type == ft).sum()),
            "held_out": held_out,
            "seen_in_training": seen,
            "seconds": round(time.perf_counter() - t0, 1),
        }
        log.info(
            "novelty",
            fraud_type=ft,
            **{n: v["recall_held_out_type"] for n, v in held_out.items()},
        )
    return out
