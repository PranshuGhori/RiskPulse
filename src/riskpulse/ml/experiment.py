"""Baseline experiment: train, select, calibrate, decide, then evaluate the zoo.

Protocol (ADR-0010, ADR-0011, ADR-0012). Each step uses only data available at that point:

1. Fit every model on **train** with labels as of the cutoff (negatives downsampled with
   inverse-probability weights).
2. Select hyperparameters within each family by **validation** PR-AUC (as-of labels).
3. Fit a calibrator on validation. The method is chosen by temporal cross-fit.
4. Fix alert thresholds on calibrated validation scores for each target FPR.
5. **Decide** the champion and the degraded-mode model under the pre-registered promotion
   policy (ADR-0015), on validation only, and write the decision record to disk.
6. Only then score **test**, once, and log the opening in the evaluation ledger. Report
   ranking metrics with card-cluster bootstrap CIs, the *realised* operating points of the
   fixed thresholds, calibration, recall per fraud type and amount-weighted recall.

With ``deep=True`` (Phase 4, ADR-0018) the zoo adds the TensorFlow ``mlp`` and
``autoencoder`` and a stacked ``ensemble`` fit on validation, judged out of fold.

Two ablations quantify what the protocol guards against:

* ``oracle_labels``: the best model trained on ground truth instead of delayed, noisy
  chargebacks. The gap is the cost of label delay and friendly fraud.
* ``naive_random_split``: a random row split with eventual labels, the common mistake.
  Its optimism relative to the temporal test is the leakage a naive evaluation reports.
"""

from __future__ import annotations

import json
import platform
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from functools import partial
from importlib import metadata
from pathlib import Path
from typing import Any

import numpy as np
import sklearn
from numpy.typing import NDArray

from riskpulse import __version__
from riskpulse.features.backfill import DAY_MS, load_features_manifest
from riskpulse.features.spec import FEATURE_SPEC_VERSION, Tier
from riskpulse.ml import models as zoo
from riskpulse.ml.calibration import select_calibrator
from riskpulse.ml.data import SplitData, TemporalSplit, load_split, load_splits, start_ms_of
from riskpulse.ml.decision import DECLINE, ESCALATION_RULES, REVIEW, fit_policy
from riskpulse.ml.deep import AutoencoderConfig, AutoencoderModel, MLPConfig, MLPModel
from riskpulse.ml.ensemble import StackedEnsemble, crossfit_ensemble
from riskpulse.ml.metrics import (
    FPR_TARGETS,
    calibration,
    cluster_bootstrap,
    max_margin_threshold,
    operating_point,
    precision_at_k,
    ranking_metrics,
    threshold_for_fpr,
)
from riskpulse.ml.novelty import run_novelty_ablation
from riskpulse.ml.promotion import (
    POLICIES,
    POLICY,
    Decision,
    PromotionPolicy,
    challenge,
    crossfit_calibrated,
    first_selection,
    paired_bootstrap,
    policy_version,
    record_evaluation,
    robustness_check,
    serving_check,
    single_row_check,
    stability_check,
)
from riskpulse.ml.registry import Registry, Stage
from riskpulse.ml.scorer import Scorer
from riskpulse.monitoring.drift import build_profile
from riskpulse.observability.logging import get_logger

log = get_logger(__name__)

OPERATING_FPRS: tuple[float, ...] = (0.001, 0.01)
LEDGER = Path("reports/evaluation_ledger.jsonl")


def _log_loss(y: NDArray[Any], p: NDArray[Any]) -> float:
    pf = np.clip(np.asarray(p, dtype=np.float64), 1e-7, 1 - 1e-7)
    yf = np.asarray(y, dtype=np.float64)
    return float(-np.mean(yf * np.log(pf) + (1 - yf) * np.log(1 - pf)))


def _oof(scorer: Scorer, va: SplitData) -> NDArray[np.float64]:
    """Out-of-fold calibrated validation scores of the deployed function (ADR-0015 §2).

    For the ensemble the stacker is cross-fitted too (ADR-0018 §3).
    """
    if isinstance(scorer.model, StackedEnsemble):
        Z = scorer.model.base_matrix(va.X)
        return crossfit_ensemble(Z, va.y_asof, va.ts_ms, scorer.calibrator.method)
    return crossfit_calibrated(
        scorer.model.score(va.X), va.y_asof, va.ts_ms, scorer.calibrator.method
    )


def _ensemble_vs_best_single(boot: Any, eligible: list[str]) -> dict[str, Any]:
    """PLAN exit criterion: ensemble vs the best single model on PR-AUC (validation, OOF)."""
    singles = [n for n in eligible if n != "ensemble"]
    best = max(singles, key=lambda n: boot.point[n]["pr_auc"])
    out: dict[str, Any] = {"best_single_by_pr_auc": best}
    for metric in ("pr_auc", "recall_at_fpr_0.001", "recall_at_fpr_0.01"):
        d, lo, hi = boot.delta("ensemble", best, metric)
        out[metric] = {
            "ensemble": round(boot.point["ensemble"][metric], 5),
            "best_single": round(boot.point[best][metric], 5),
            "delta": round(d, 5),
            "p05": round(lo, 5),
            "p95": round(hi, 5),
            "significantly_better": lo > 0.0,
        }
    return out


def _feasibility(
    scorers: dict[str, Scorer],
    names: list[str],
    va: SplitData,
    stability: SplitData | None,
    policy: PromotionPolicy,
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    """G5; under v3 G6 and G7 (ADR-0020); under v4 G8 (ADR-0028).

    Returns (feasibility per model, G5 alone per model).
    """
    serving = {n: serving_check(scorers[n], va.X, policy) for n in names}
    if not policy.has_v3_gates:
        return serving, serving
    feas: dict[str, dict[str, Any]] = {}
    for n in names:
        gates = {
            "G5_serving": serving[n],
            "G6_single_row": single_row_check(scorers[n], va.X, policy),
            "G7_threshold_stability": stability_check(scorers[n], stability, policy),
        }
        if policy.has_v4_gates:
            gates["G8_decision_robustness"] = robustness_check(scorers[n], va, policy)
        feas[n] = {**gates, "passed": all(g["passed"] for g in gates.values())}
    return feas, serving


def _reference_profile(scorer: Scorer, va: SplitData, days: tuple[int, int]) -> dict[str, Any]:
    """ADR-0021: what serving is monitored against, frozen from the validation window."""
    p = scorer.predict_proba(va.X)
    profile = build_profile(
        va.X,
        window=f"valid days {days[0]}-{days[1]}",
        feature_spec_version=FEATURE_SPEC_VERSION,
        scores=p,
        decisions=scorer.decide(p, va.X),
        review_code=REVIEW,
        decline_code=DECLINE,
    )
    return profile.to_dict()


def _decide(
    scorers: dict[str, Scorer],
    va: SplitData,
    reg: Registry | None,
    *,
    policy: PromotionPolicy,
    stability: SplitData | None = None,
) -> tuple[Decision, Decision, dict[str, Any]]:
    """ADR-0015 on validation only (plus the stability window under v3, ADR-0020).

    Returns (champion decision, degraded decision, record).
    """
    names = [n for n in (*policy.eligible, *policy.degraded_eligible) if n in scorers]
    for n in names:
        scorers[n].single_threaded()  # the serving configuration is what gets judged
    oof = {n: _oof(scorers[n], va) for n in names}
    feasibility, serving = _feasibility(scorers, names, va, stability, policy)
    incumbent: str | None = None
    cid = reg.champion() if reg is not None else None
    if (
        reg is not None
        and cid is not None
        and (reg.get(cid).card.get("feature_spec_version") == FEATURE_SPEC_VERSION)
    ):
        inc = reg.load(cid).single_threaded()
        oof["incumbent"] = _oof(inc, va)
        incumbent = cid
    boot = paired_bootstrap(va.y_asof, oof, va.card)
    first = first_selection(boot, feasibility, policy.eligible, policy=policy)
    if incumbent is None or first.selected is None:
        decision = first
    else:
        log_loss = {n: _log_loss(va.y_asof, v) for n, v in oof.items()}
        sel = feasibility[first.selected]
        extra = (
            {g: v for g, v in sel.items() if g.startswith(("G6", "G7", "G8"))}
            if policy.has_v3_gates
            else None
        )
        decision = challenge(
            boot, first.selected, "incumbent", log_loss, serving[first.selected],
            policy=policy, extra_gates=extra,
        )  # fmt: skip
        decision.details["challenger_selection"] = first.to_dict()
        decision.details["incumbent_bundle"] = incumbent
        if decision.selected == "incumbent":
            decision.selected = None  # keep the registered champion
    degraded = first_selection(boot, feasibility, policy.degraded_eligible, policy=policy)
    record = {
        "policy_version": policy_version(policy),
        "validation_rows": va.n,
        "validation_positives_asof": int(va.y_asof.sum()),
        "champion": decision.to_dict(),
        "degraded": degraded.to_dict(),
    }
    eligible = [n for n in policy.eligible if n in scorers]
    if "ensemble" in eligible and len(eligible) > 1:
        record["ensemble_vs_best_single"] = _ensemble_vs_best_single(boot, eligible)
    return decision, degraded, record


@dataclass(frozen=True)
class ExperimentConfig:
    split: TemporalSplit = field(default_factory=TemporalSplit)
    neg_sample_rate: float = 0.2
    seed: int = 0
    n_boot: int = 200
    n_jobs: int = 4
    run_ablations: bool = True
    ledger: str = str(LEDGER)
    deep: bool = False  # Phase 4 TensorFlow families and the stacked ensemble (ADR-0018)
    novelty: bool = True  # with deep: the held-out-attack-type ablation (ADR-0018 §6)
    policy_major: int = 3  # promotion policy (ADR-0020); 2 reproduces the Phase 4 records
    # Tests only: the same gates with windows short enough for a 10-day fixture dataset.
    policy_override: PromotionPolicy | None = None

    @property
    def policy(self) -> PromotionPolicy:
        return self.policy_override or POLICIES[self.policy_major]


def check_layout(split: TemporalSplit, policy: PromotionPolicy) -> None:
    """Refuse a v3 run whose split lacks the stability window ADR-0020 §2-3 defines."""
    if not policy.has_v3_gates:
        return
    gap = policy.stability_gap_days or 0
    length = policy.stability_days or 0
    maturity = policy.stability_maturity_days or 0
    want = (split.valid_days[1] + gap, split.valid_days[1] + gap + length)
    if split.stability_days is None or tuple(split.stability_days) != want:
        raise ValueError(
            f"policy {policy_version(policy)} needs a stability window at days {list(want)} "
            f"(got {split.stability_days}); use TemporalSplit.policy_v3() on a dataset with "
            "no burned windows, or --policy 2 to reproduce the Phase 4 records (ADR-0020 §4)"
        )
    if want[1] + maturity > split.label_cutoff_day:
        raise ValueError(
            f"the stability window must end {maturity} days before the label cutoff "
            f"(ends {want[1]}, cutoff {split.label_cutoff_day})"
        )


Factory = Callable[[], zoo.ScoreModel]


def _candidates(cfg: ExperimentConfig) -> dict[str, list[tuple[dict[str, Any], Factory]]]:
    s, j = cfg.seed, cfg.n_jobs
    hgb_grid: list[dict[str, Any]] = [
        {"learning_rate": 0.05, "max_iter": 400, "max_leaf_nodes": 31},
        {"learning_rate": 0.1, "max_iter": 200, "max_leaf_nodes": 31},
        {"learning_rate": 0.1, "max_iter": 300, "max_leaf_nodes": 63},
    ]
    out: dict[str, list[tuple[dict[str, Any], Factory]]] = {
        "prior": [({}, zoo.PriorModel)],
        "amount_lr": [({}, zoo.amount_lr)],
        "rules": [({}, zoo.RulesModel)],
        "logreg": [({"alpha": a}, partial(zoo.logreg, a)) for a in (1.0, 10.0)],
        "random_forest": [({}, lambda: zoo.random_forest(s, j))],
        "isolation_forest": [({}, lambda: zoo.isolation_forest(s, j))],
        "hgb": [(g, partial(zoo.hgb, "hgb", seed=s, **g)) for g in hgb_grid],
    }
    if cfg.deep:  # ADR-0018 §1: the grid and the fixed autoencoder were set before training
        mlp_grid: list[dict[str, Any]] = [
            {"loss": "bce"},
            {"loss": "bce", "positive_weight": 5.0},
            {"loss": "focal", "focal_gamma": 2.0},
        ]
        out["mlp"] = [(g, partial(MLPModel, MLPConfig(seed=s, threads=j, **g))) for g in mlp_grid]
        out["autoencoder"] = [({}, partial(AutoencoderModel, AutoencoderConfig(seed=s, threads=j)))]
    return out


def _fit(model: zoo.ScoreModel, d: SplitData, y: NDArray[Any]) -> float:
    t0 = time.perf_counter()
    if isinstance(model, MLPModel | AutoencoderModel):  # early stopping needs event time
        model.fit(d.X, y, d.weight, ts=d.ts_ms)
    else:
        model.fit(d.X, y, d.weight)
    return time.perf_counter() - t0


def _score_timed(model: zoo.ScoreModel, X: NDArray[Any]) -> tuple[NDArray[np.float64], float]:
    t0 = time.perf_counter()
    s = model.score(X)
    return s, time.perf_counter() - t0


def _select(
    family: str,
    options: list[tuple[dict[str, Any], Factory]],
    splits: dict[str, SplitData],
) -> tuple[zoo.ScoreModel, dict[str, Any]]:
    tr, va = splits["train"], splits["valid"]
    best: tuple[float, zoo.ScoreModel, dict[str, Any]] | None = None
    trials = []
    for params, factory in options:
        model = factory()
        fit_s = _fit(model, tr, tr.y_asof)
        sv, _ = _score_timed(model, va.X)
        ap = ranking_metrics(va.y_asof, sv)["pr_auc"]
        trial = {"params": params, "valid_pr_auc": ap, "fit_seconds": round(fit_s, 2)}
        if isinstance(model, MLPModel | AutoencoderModel):
            trial["training"] = model.training
        trials.append(trial)
        log.info("trial", family=family, params=params, valid_pr_auc=round(ap, 4))
        if best is None or ap > best[0]:
            sel = {"params": params, "fit_seconds": round(fit_s, 2), "valid_pr_auc": round(ap, 5)}
            if isinstance(model, MLPModel | AutoencoderModel):
                sel["training"] = model.training
            best = (ap, model, sel)
    if best is None:  # pragma: no cover - every family has at least one option
        raise RuntimeError(f"no candidates for {family}")
    return best[1], {**best[2], "trials": trials}


def _calibrate(
    model: zoo.ScoreModel, va: SplitData, placement: str | None = None
) -> tuple[Scorer, dict[str, Any]]:
    """Calibrate on validation and fix the decision policy (``placement``: ADR-0028)."""
    sv = model.score(va.X)
    cal, cv = select_calibrator(sv, va.y_asof, va.ts_ms)
    pv = cal.predict(sv)
    thresholds = {f"{t:g}": threshold_for_fpr(va.y_asof, pv, t) for t in OPERATING_FPRS}
    if placement == "max_margin":
        thresholds = {k: max_margin_threshold(v, pv) for k, v in thresholds.items()}
    # Escalation rules need their features; T0-only (degraded) models never get rules, or
    # their review threshold would be raised for rules that cannot fire (ADR-0018 §5).
    rules = tuple(r for r in ESCALATION_RULES if r.feature in model.features)
    policy, policy_info = fit_policy(va.y_asof, pv, va.X, rules, placement=placement)
    info = {
        "method": cal.method,
        "crossfit_log_loss": {k: round(v, 6) for k, v in cv.items()},
        "valid": _calibration_brief(va.y_asof, pv),
        "decision_policy": policy_info,
    }
    return Scorer(model, cal, thresholds, policy), info


def _calibration_brief(y: NDArray[Any], p: NDArray[Any]) -> dict[str, Any]:
    c = calibration(y, p)
    c["reliability"] = c["reliability"][-5:]  # the high-risk tail is what matters
    return {k: (round(v, 6) if isinstance(v, float) else v) for k, v in c.items()}


def _evaluate(scorer: Scorer, te: SplitData, cfg: ExperimentConfig) -> dict[str, Any]:
    raw, secs = _score_timed(scorer.model, te.X)
    p = scorer.calibrator.predict(raw)
    # Monotone calibration preserves ranking, except isotonic, whose steps create ties.
    # Report the raw-score PR-AUC so that cost is visible.
    pr_auc_raw = ranking_metrics(te.y_eventual, raw)["pr_auc"]
    boot = cluster_bootstrap(te.y_eventual, p, te.card, n_boot=cfg.n_boot, seed=cfg.seed)
    vs_truth = ranking_metrics(te.y_true, p)
    ops = {}
    for key, thr in scorer.thresholds.items():
        op = operating_point(te.y_eventual, p, thr, float(key), te.amount_cents)
        op_true = operating_point(te.y_true, p, thr, float(key), te.amount_cents)
        alert = p > thr
        per_type = {}
        for ft in sorted({x for x in te.fraud_type if x}):
            m = te.fraud_type == ft
            per_type[ft] = {"n": int(m.sum()), "recall": round(float(alert[m].mean()), 4)}
        ops[key] = {
            "eventual_labels": op.as_dict(),
            "ground_truth": op_true.as_dict(),
            "recall_by_fraud_type": per_type,
        }
    k = max(1, len(p) // 1000)
    policy: dict[str, Any] = {}
    if scorer.policy is not None:
        codes = scorer.decide(p, te.X)
        flagged = codes >= REVIEW
        neg, pos = te.y_eventual == 0, te.y_eventual == 1
        hits = scorer.policy.rule_hits(te.X)
        policy = {
            "rules": [r.name for r in scorer.policy.rules],
            "review_or_decline_fpr": round(float(flagged[neg].mean()), 6),
            "review_or_decline_recall": round(float(flagged[pos].mean()), 5),
            "rule_only_alerts_per_10k": round(
                1e4 * float((hits & (p <= scorer.policy.review_threshold)).mean()), 2
            ),
        }
    return {
        "decision_policy": policy,
        "ranking_eventual": {k_: {m: round(v, 5) for m, v in d.items()} for k_, d in boot.items()},
        "ranking_ground_truth": {m: round(v, 5) for m, v in vs_truth.items()},
        "pr_auc_raw_score": round(pr_auc_raw, 5),
        "precision_at_top_0.1pct": round(precision_at_k(te.y_eventual, p, k), 4),
        "operating_points": ops,
        "calibration_eventual": _calibration_brief(te.y_eventual, p),
        "batch_score_us_per_row": round(1e6 * secs / max(1, te.n), 3),
    }


def _oracle_ablation(
    best_family: str, opts: list[tuple[dict[str, Any], Factory]], params: dict[str, Any],
    splits: dict[str, SplitData],
) -> dict[str, Any]:  # fmt: skip
    """Same model family and hyperparameters, trained on ground truth labels."""
    factory = next(f for p, f in opts if p == params)
    tr, va, te = splits["train"], splits["valid"], splits["test"]
    model = factory()
    _fit(model, tr, tr.y_true)
    sv = model.score(va.X)
    cal, _ = select_calibrator(sv, va.y_true, va.ts_ms)
    p = cal.predict(model.score(te.X))
    return {
        "model": best_family,
        "ranking_ground_truth": {m: round(v, 5) for m, v in ranking_metrics(te.y_true, p).items()},
        "ranking_eventual": {m: round(v, 5) for m, v in ranking_metrics(te.y_eventual, p).items()},
    }


def _naive_split_ablation(
    features_dir: Path, opts: list[tuple[dict[str, Any], Factory]], params: dict[str, Any],
    cfg: ExperimentConfig,
) -> dict[str, Any]:  # fmt: skip
    """Random 75/25 row split over all post-burn-in days, with eventual labels.

    This is the evaluation most fraud tutorials report. Future transactions inform past
    predictions through shared card and merchant state, and labels are "known" before they
    arrive. The resulting number is optimistic and not achievable in deployment.
    """
    sp = cfg.split
    whole = load_split(
        features_dir, "all", (sp.train_days[0], sp.test_days[1]), cutoff_ms=1 << 62,
        neg_sample_rate=cfg.neg_sample_rate, seed=cfg.seed,
    )  # fmt: skip
    rng = np.random.default_rng(cfg.seed + 1)
    is_train = rng.random(whole.n) < 0.75
    factory = next(f for p, f in opts if p == params)
    model = factory()
    model.fit(whole.X[is_train], whole.y_eventual[is_train], whole.weight[is_train])
    ev = ~is_train
    s = model.score(whole.X[ev])
    return {
        "rows": int(whole.n),
        "ranking_eventual": {
            m: round(v, 5)
            for m, v in ranking_metrics(whole.y_eventual[ev], s, whole.weight[ev]).items()
        },
    }


def _tier_ablations(
    params: dict[str, Any], splits: dict[str, SplitData], cfg: ExperimentConfig
) -> dict[str, tuple[Scorer, dict[str, Any], dict[str, Any]]]:
    out = {}
    tr = splits["train"]
    for name, tiers in (("hgb_t0", (Tier.T0,)), ("hgb_t0_t1", (Tier.T0, Tier.T1))):
        model = zoo.hgb(name, tiers, seed=cfg.seed, **params)
        fit_s = _fit(model, tr, tr.y_asof)
        va = splits["valid"]
        ap = ranking_metrics(va.y_asof, model.score(va.X))["pr_auc"]
        scorer, cal = _calibrate(model, va, cfg.policy.threshold_placement)
        sel = {"params": params, "fit_seconds": round(fit_s, 2), "valid_pr_auc": round(ap, 5)}
        out[name] = (scorer, sel, cal)
    return out


def _add_ensemble(
    scorers: dict[str, Scorer],
    results: dict[str, Any],
    va: SplitData,
    placement: str | None = None,
) -> None:
    """Fit the stacker on validation over the selected bases (ADR-0018 §3)."""
    t0 = time.perf_counter()
    ens = StackedEnsemble({n: scorers[n].model for n in ("hgb", "mlp", "autoencoder")})
    Z = ens.base_matrix(va.X)
    ens.fit_matrix(Z, va.y_asof)
    oof = crossfit_ensemble(Z, va.y_asof, va.ts_ms, "none")
    fit_s = time.perf_counter() - t0
    scorer, cal = _calibrate(ens, va, placement)
    scorers["ensemble"] = scorer
    results["ensemble"] = {
        "selection": {
            "params": {"bases": list(ens.bases)},
            "fit_seconds": round(fit_s, 2),
            "valid_pr_auc": round(ranking_metrics(va.y_asof, oof)["pr_auc"], 5),
            "valid_pr_auc_kind": "out-of-fold (stacker cross-fitted on validation halves)",
            "stacker_coefficients": ens.coefficients(),
        },
        "calibration": cal,
    }
    log.info("ensemble", **ens.coefficients())


def _ablations(
    features_dir: Path,
    *,
    candidates: dict[str, list[tuple[dict[str, Any], Factory]]],
    results: dict[str, Any],
    scorers: dict[str, Scorer],
    splits: dict[str, SplitData],
    cfg: ExperimentConfig,
) -> dict[str, Any]:
    ablations: dict[str, Any] = {}
    fam = "hgb"
    params = results[fam]["selection"]["params"]
    ablations["oracle_labels"] = _oracle_ablation(fam, candidates[fam], params, splits)
    ablations["naive_random_split"] = _naive_split_ablation(
        features_dir, candidates[fam], params, cfg
    )
    if cfg.deep and cfg.novelty:
        ablations["novelty"] = run_novelty_ablation(
            splits,
            hgb_params=results["hgb"]["selection"]["params"],
            mlp_config=scorers["mlp"].model.config,
            ae_config=scorers["autoencoder"].model.config,
            seen_models={n: scorers[n].model for n in ("hgb", "mlp", "autoencoder", "ensemble")},
            seed=cfg.seed,
        )
    ablations["temporal_reference"] = {
        "model": fam,
        "ranking_eventual": {
            m: v["value"] for m, v in results[fam]["test"]["ranking_eventual"].items()
        },
    }
    return ablations


def run_experiment(
    features_dir: Path,
    report_dir: Path,
    registry_root: Path | None = None,
    cfg: ExperimentConfig | None = None,
) -> dict[str, Any]:
    cfg = cfg or ExperimentConfig()
    policy = cfg.policy
    check_layout(cfg.split, policy)  # before any training (ADR-0020 §4)
    wall0 = time.perf_counter()
    fman = load_features_manifest(features_dir)
    if fman["feature_spec_version"] != FEATURE_SPEC_VERSION:
        raise RuntimeError(
            f"features were built with spec {fman['feature_spec_version']}, "
            f"code is {FEATURE_SPEC_VERSION}: re-run the backfill"
        )
    splits = load_splits(
        features_dir, cfg.split, neg_sample_rate=cfg.neg_sample_rate, seed=cfg.seed
    )
    log.info("splits loaded", **{k: v.summary()["rows"] for k, v in splits.items()})

    candidates = _candidates(cfg)
    results: dict[str, Any] = {}
    scorers: dict[str, Scorer] = {}
    for family, options in candidates.items():
        model, sel = _select(family, options, splits)
        scorer, cal = _calibrate(model, splits["valid"], cfg.policy.threshold_placement)
        scorers[family] = scorer
        results[family] = {"selection": sel, "calibration": cal}

    if cfg.deep:
        _add_ensemble(scorers, results, splits["valid"], cfg.policy.threshold_placement)

    best_hgb_params = results["hgb"]["selection"]["params"]
    for name, (scorer, sel, cal) in _tier_ablations(best_hgb_params, splits, cfg).items():
        scorers[name] = scorer
        results[name] = {"selection": sel, "calibration": cal}

    # ADR-0015: decide on validation and write the decision to disk before test is opened.
    reg = Registry(registry_root) if registry_root is not None else None
    decision, degraded, promotion = _decide(
        scorers, splits["valid"], reg, policy=policy, stability=splits.get("stability")
    )
    report_dir.mkdir(parents=True, exist_ok=True)
    (report_dir / "DECISION.json").write_text(
        json.dumps(promotion, indent=2, sort_keys=True, default=float) + "\n", "utf-8"
    )
    log.info("decision", champion=decision.selected, degraded=degraded.selected)

    te = splits["test"]
    ledger_entry = record_evaluation(
        Path(cfg.ledger),
        dataset_fingerprint=fman["dataset_fingerprint"],
        window=f"test_days={list(cfg.split.test_days)}",
        bundles={},
        decision=decision,
        policy=policy,
        note=(
            f"riskpulse train baselines ({len(scorers)} models"
            + (", novelty ablation" if cfg.deep and cfg.novelty and cfg.run_ablations else "")
            + ")"
        ),
    )
    for name, scorer in scorers.items():
        results[name]["test"] = _evaluate(scorer, te, cfg)
        log.info(
            "evaluated", model=name,
            test_pr_auc=results[name]["test"]["ranking_eventual"]["pr_auc"]["value"],
        )  # fmt: skip
    champion = decision.selected  # None: the registered incumbent stays champion

    ablations = (
        _ablations(
            features_dir,
            candidates=candidates,
            results=results,
            scorers=scorers,
            splits=splits,
            cfg=cfg,
        )
        if cfg.run_ablations
        else {}
    )

    start_ms = start_ms_of(features_dir)
    report: dict[str, Any] = {
        "riskpulse_version": __version__,
        "feature_spec_version": FEATURE_SPEC_VERSION,
        "dataset": fman["dataset"],
        "dataset_fingerprint": fman["dataset_fingerprint"],
        "split": asdict(cfg.split),
        "label_cutoff_ms": start_ms + cfg.split.label_cutoff_day * DAY_MS,
        "config": {k: v for k, v in asdict(cfg).items() if k != "split"},
        "splits": {k: v.summary() for k, v in splits.items()},
        "fpr_targets_ranking": list(FPR_TARGETS),
        "operating_fprs": list(OPERATING_FPRS),
        "models": results,
        "champion": champion,
        "degraded_model": degraded.selected,
        "promotion": promotion,
        "ledger": ledger_entry,
        "ablations": ablations,
        "host": {"platform": platform.platform(), "machine": platform.machine()},
        "wall_seconds": round(time.perf_counter() - wall0, 1),
    }

    if reg is not None:
        registered = {}
        roles: list[tuple[str, str | None]] = [
            ("champion", champion),
            ("degraded", degraded.selected),
        ]
        for role, model_name in roles:
            if model_name is None:
                continue
            card = bundle_card(
                name=model_name, role=role, scorer=scorers[model_name],
                result=results[model_name], fman=fman, split=cfg.split, policy=policy,
                decision=promotion[role], valid=splits["valid"], deep=cfg.deep,
                test_metrics=results[model_name]["test"]["ranking_eventual"],
            )  # fmt: skip
            bundle = reg.register(scorers[model_name], card)
            stage = Stage.CHAMPION if role == "champion" else Stage.DEGRADED
            reg.promote(bundle.bundle_id, stage, reason=f"ADR-0015 {promotion[role]['kind']}")
            registered[role] = bundle.bundle_id
        report["registered_bundles"] = registered

    (report_dir / "metrics.json").write_text(
        json.dumps(report, indent=2, default=float) + "\n", "utf-8"
    )
    (report_dir / "REPORT.md").write_text(render_markdown(report), "utf-8")
    return report


# --------------------------------------------------------------------------- report
def _ci(d: dict[str, float]) -> str:
    return f"{d['value']:.3f} [{d['ci_low']:.3f}, {d['ci_high']:.3f}]"


def _promotion_lines(p: dict[str, Any]) -> list[str]:
    out = [
        "## Promotion decision (ADR-0015, validation only, made before test was opened)",
        "",
        f"Policy `{p['policy_version']}`; {p['validation_rows']:,} validation rows, "
        f"{p['validation_positives_asof']:,} positives as of the cutoff. Primary metric: recall "
        "at FPR 0.1% of cross-fitted calibrated scores; Δ vs the leader from a paired "
        "card-cluster bootstrap (5th / 95th percentile).",
        "",
        "| role | candidate | recall @ 0.1% | Δ vs leader [p05, p95] | not sig. worse "
        "| 256-row batch p95 (1 thread) | serving gate |",
        "|---|---|---:|---|:-:|---:|:-:|",
    ]
    for role in ("champion", "degraded"):
        d = p[role]
        details = d["details"].get("challenger_selection", {}).get("details", d["details"])
        for name, row in details.get("candidates", {}).items():
            v = row["vs_leader"]
            sv = row["serving"]
            out.append(
                f"| {role} | {name} | {row['primary']:.3f} | {v['delta']:+.3f} "
                f"[{v['p05']:+.3f}, {v['p95']:+.3f}] "
                f"| {'yes' if row['not_significantly_worse'] else 'no'} "
                f"| {sv.get('p95_ms', float('nan')):.1f} ms "
                f"| {'pass' if sv.get('passed') else 'fail'} |"
            )
        out += ["", f"* **{role}**: {d['selected']}: {d['reason']}"]
        if d["kind"] == "challenge":
            for gate, g in d["details"].items():
                if gate.startswith("G"):
                    out.append(f"  * {gate}: {'pass' if g['passed'] else 'FAIL'} {g}")
        out.append("")
    return out


def _phase4_lines(r: dict[str, Any]) -> list[str]:
    models = r["models"]
    if "ensemble" not in models:
        return []
    out = [
        "## Phase 4 networks and stacked ensemble (ADR-0018)",
        "",
        "| model | config | valid PR-AUC | epochs run (best) | stopped early "
        "| fit / early-stop rows | train seconds |",
        "|---|---|---:|---:|:-:|---:|---:|",
    ]
    for n in ("mlp", "autoencoder"):
        for trial in models[n]["selection"]["trials"]:
            t = trial.get("training", {})
            out.append(
                f"| {n} | `{trial['params'] or 'fixed'}` | {trial['valid_pr_auc']:.3f} "
                f"| {t.get('epochs_run')} ({t.get('best_epoch')}) "
                f"| {'yes' if t.get('stopped_early') else 'no'} "
                f"| {t.get('fit_rows', 0):,} / {t.get('early_stop_rows', 0):,} "
                f"| {t.get('seconds')} |"
            )
    sel = models["mlp"]["selection"]["params"]
    coefs = models["ensemble"]["selection"]["stacker_coefficients"]
    out += [
        "",
        f"Selected `mlp` configuration: `{sel}` (raw validation PR-AUC, as for every family). "
        "The autoencoder has one fixed configuration and no label-based tuning; its "
        "validation PR-AUC is shown for reference only.",
        "",
        "Stacker (fit on validation): log-odds weight per standard deviation of each base's "
        "transformed score: "
        + ", ".join(f"{k} {v:+.3f}" for k, v in coefs.items() if k != "intercept")
        + f"; intercept {coefs['intercept']:+.3f}.",
    ]
    evb = r["promotion"].get("ensemble_vs_best_single")
    if evb:
        best = evb["best_single_by_pr_auc"]
        out += [
            "",
            f"**Ensemble against the best single model ({best}), validation, out of fold, "
            "paired card-cluster bootstrap:**",
            "",
            f"| metric | ensemble | {best} | Δ [p05, p95] | significantly better |",
            "|---|---:|---:|---|:-:|",
        ]
        for metric in ("pr_auc", "recall_at_fpr_0.001", "recall_at_fpr_0.01"):
            e = evb[metric]
            out.append(
                f"| {metric} | {e['ensemble']:.3f} | {e['best_single']:.3f} "
                f"| {e['delta']:+.3f} [{e['p05']:+.3f}, {e['p95']:+.3f}] "
                f"| {'yes' if e['significantly_better'] else 'no'} |"
            )
        te_e = models["ensemble"]["test"]["ranking_eventual"]["pr_auc"]
        te_b = models[best]["test"]["ranking_eventual"]["pr_auc"]
        out += [
            "",
            f"Test window (burned, reporting only): ensemble PR-AUC {_ci(te_e)}, "
            f"{best} {_ci(te_b)}.",
        ]
    return [*out, ""]


def _policy_lines(r: dict[str, Any]) -> list[str]:
    rows = [n for n in POLICY.eligible if n in r["models"]]
    out = [
        "## Decision policy and escalation rules (ADR-0018 §5)",
        "",
        "Rules can only raise APPROVE to REVIEW, inside the 1% review budget. A rule ships only "
        "if it does not lower validation recall at that budget.",
        "",
        "| model | rules shipped | valid review recall, model only → joint "
        "| rule fires on valid negatives / positives | test FPR, review or decline "
        "| test recall, review or decline | rule-only alerts per 10k (test) |",
        "|---|---|---|---|---:|---:|---:|",
    ]
    for n in rows:
        dp = r["models"][n]["calibration"].get("decision_policy", {})
        tp = r["models"][n]["test"].get("decision_policy", {})
        rule: dict[str, Any] = next(iter(dp.get("rules", {}).values()), {})
        joint = dp.get("joint", {})
        out.append(
            f"| {n} | {', '.join(tp.get('rules', [])) or 'none'} "
            f"| {dp.get('model_only', {}).get('review_recall', float('nan')):.4f} → "
            f"{joint.get('review_recall', float('nan')):.4f} "
            f"| {rule.get('fires_on_negatives', float('nan')):.4%} / "
            f"{rule.get('fires_on_positives', float('nan')):.4f} "
            f"| {tp.get('review_or_decline_fpr', float('nan')):.3%} "
            f"| {tp.get('review_or_decline_recall', float('nan')):.3f} "
            f"| {tp.get('rule_only_alerts_per_10k', float('nan')):.2f} |"
        )
    return [*out, ""]


def _novelty_lines(nov: dict[str, Any]) -> list[str]:
    cols = ("hgb", "mlp", "autoencoder", "ensemble_without_ae", "ensemble")
    head = "| held-out type | n (test) | " + " | ".join(cols) + " | seen: hgb | seen: ensemble |"
    sep = "|---|---:|" + "---:|" * (len(cols) + 2)

    def table(key: str) -> list[str]:
        rows = [head, sep]
        for ft, d in nov["types"].items():
            h, seen = d["held_out"], d["seen_in_training"]
            rows.append(
                f"| {ft} | {d['test_rows_of_type']} | "
                + " | ".join(f"{h[c][key]:.3f}" for c in cols)
                + f" | {seen['hgb'][key]:.3f} | {seen['ensemble'][key]:.3f} |"
            )
        return rows

    fpr_row = [head.replace("n (test)", "-"), sep]
    for ft, d in nov["types"].items():
        h, seen = d["held_out"], d["seen_in_training"]
        fpr_row.append(
            f"| {ft} | - | "
            + " | ".join(f"{h[c]['test_fpr_legit']:.2%}" for c in cols)
            + f" | {seen['hgb']['test_fpr_legit']:.2%} "
            f"| {seen['ensemble']['test_fpr_legit']:.2%} |"
        )
    has_matched = all(
        "recall_at_test_fpr_1pct" in v
        for d in nov["types"].values()
        for v in d["held_out"].values()
    )
    out = [
        "",
        "## Novelty ablation: attack types held out of training (ADR-0018 §6)",
        "",
        "Each type's rows are removed from train and validation; models and stackers are "
        "retrained. 'Seen' columns are the main run's models, which trained on the type. "
        "Test window: burned, reporting only.",
        "",
        f"**(a) Recall on the held-out type at the threshold giving {nov['review_fpr']:.0%} FPR "
        "on validation** (as pre-registered):",
        "",
        *table("recall_held_out_type"),
        "",
        "Realised FPR on the test window's legitimate rows at those thresholds. Where it is far "
        "above 1 %, the recall in (a) is bought with false positives and is not comparable:",
        "",
        *fpr_row,
    ]
    if has_matched:
        out += [
            "",
            "**(b) Recall on the held-out type at a matched 1% FPR on the test window's "
            "legitimate rows** (added after (a) showed the autoencoder's threshold does not "
            "hold on test; reporting only):",
            "",
            *table("recall_at_test_fpr_1pct"),
        ]
    return out


def rerun_novelty(
    features_dir: Path, report_dir: Path, ledger: Path = LEDGER, n_jobs: int = 4
) -> dict[str, Any]:
    """Re-run only the novelty ablation of an existing ``--deep`` report.

    The main run's models are retrained from the configurations recorded in ``metrics.json``
    (training is deterministic) and the stacker coefficients are checked against the
    recorded ones, so the re-run provably uses the same models. The promotion decision and
    the registry are not touched. The test opening is written to the ledger.
    """
    path = report_dir / "metrics.json"
    r: dict[str, Any] = json.loads(path.read_text("utf-8"))
    fman = load_features_manifest(features_dir)
    if (fman["dataset_fingerprint"], FEATURE_SPEC_VERSION) != (
        r["dataset_fingerprint"],
        r["feature_spec_version"],
    ):
        raise RuntimeError("features or feature spec differ from the report's")
    sp = r["split"]
    split = TemporalSplit(
        tuple(sp["train_days"]),
        tuple(sp["valid_days"]),
        tuple(sp["test_days"]),
        int(sp["label_cutoff_day"]),
        tuple(sp["stability_days"]) if sp.get("stability_days") else None,
    )
    seed = int(r["config"]["seed"])
    splits = load_splits(
        features_dir, split, neg_sample_rate=r["config"]["neg_sample_rate"], seed=seed
    )
    hgb_params = r["models"]["hgb"]["selection"]["params"]
    mlp_cfg = MLPConfig(seed=seed, threads=n_jobs, **r["models"]["mlp"]["selection"]["params"])
    ae_cfg = AutoencoderConfig(seed=seed, threads=n_jobs)
    seen: dict[str, Any] = {
        "hgb": zoo.hgb("hgb", seed=seed, **hgb_params),
        "mlp": MLPModel(mlp_cfg),
        "autoencoder": AutoencoderModel(ae_cfg),
    }
    tr, va = splits["train"], splits["valid"]
    for m in seen.values():
        _fit(m, tr, tr.y_asof)
    ens = StackedEnsemble(dict(seen)).fit(va.X, va.y_asof)
    recorded = r["models"]["ensemble"]["selection"]["stacker_coefficients"]
    if ens.coefficients() != recorded:
        raise RuntimeError(
            f"retrained models differ from the report's: {ens.coefficients()} != {recorded}"
        )
    seen["ensemble"] = ens
    entry = record_evaluation(
        ledger,
        dataset_fingerprint=fman["dataset_fingerprint"],
        window=f"test_days={list(split.test_days)}",
        bundles={},
        decision=None,
        note="novelty ablation re-run (FPR-matched view added); decides nothing",
    )
    r["ablations"]["novelty"] = run_novelty_ablation(
        splits,
        hgb_params=hgb_params,
        mlp_config=mlp_cfg,
        ae_config=ae_cfg,
        seen_models=seen,
        seed=seed,
    )
    r["ablations"]["novelty"]["ledger"] = entry
    path.write_text(json.dumps(r, indent=2, default=float) + "\n", "utf-8")
    (report_dir / "REPORT.md").write_text(render_markdown(r), "utf-8")
    out: dict[str, Any] = r["ablations"]["novelty"]
    return out


def bundle_card(
    *,
    name: str,
    role: str,
    scorer: Scorer,
    result: dict[str, Any],
    fman: dict[str, Any],
    split: TemporalSplit,
    policy: PromotionPolicy,
    decision: dict[str, Any],
    valid: SplitData,
    deep: bool,
    test_metrics: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """The model card registered with a bundle (lineage, decision, drift reference)."""
    card: dict[str, Any] = {
        "model": name,
        "role": role,
        "feature_spec_version": FEATURE_SPEC_VERSION,
        "features": list(scorer.features),
        "dataset": fman["dataset"],
        "dataset_fingerprint": fman["dataset_fingerprint"],
        "split": asdict(split),
        "selection": result["selection"],
        "calibration": result["calibration"]["method"],
        "thresholds": scorer.thresholds,
        "promotion_policy": policy_version(policy),
        "decision": decision,
        "test_metrics": test_metrics,
        "riskpulse_version": __version__,
        "sklearn_version": sklearn.__version__,
        "decision_policy": scorer.policy.to_dict() if scorer.policy is not None else None,
    }
    if deep:
        card["tensorflow_version_trained_with"] = metadata.version("tensorflow")
    card["reference_profile"] = _reference_profile(scorer, valid, split.valid_days)
    return card


def train_candidates(
    splits: dict[str, SplitData], cfg: ExperimentConfig, families: tuple[str, ...]
) -> tuple[dict[str, Scorer], dict[str, Any]]:
    """Select, fit and calibrate ``families`` exactly as a full run does (no test window).

    With ``hgb`` among them, the degraded-mode model ``hgb_t0`` is trained too, from the
    selected HGB configuration. ``ensemble`` needs ``hgb``, ``mlp`` and ``autoencoder``.
    """
    candidates = _candidates(cfg)
    scorers: dict[str, Scorer] = {}
    results: dict[str, Any] = {}
    for fam in families:
        if fam == "ensemble":
            continue
        model, sel = _select(fam, candidates[fam], splits)
        scorers[fam], cal = _calibrate(model, splits["valid"], cfg.policy.threshold_placement)
        results[fam] = {"selection": sel, "calibration": cal}
    if "ensemble" in families:
        _add_ensemble(scorers, results, splits["valid"], cfg.policy.threshold_placement)
    if "hgb" in families:
        tiers = _tier_ablations(results["hgb"]["selection"]["params"], splits, cfg)
        scorer, sel, cal = tiers["hgb_t0"]
        scorers["hgb_t0"], results["hgb_t0"] = scorer, {"selection": sel, "calibration": cal}
    return scorers, results


def decide_promotion(
    scorers: dict[str, Scorer],
    splits: dict[str, SplitData],
    reg: Registry | None,
    policy: PromotionPolicy,
) -> tuple[Decision, Decision, dict[str, Any]]:
    """ADR-0015/ADR-0020 decision on validation and the stability window (no test)."""
    return _decide(scorers, splits["valid"], reg, policy=policy, stability=splits.get("stability"))


def split_of(r: dict[str, Any]) -> TemporalSplit:
    """The :class:`TemporalSplit` a report recorded."""
    sp = r["split"]
    return TemporalSplit(
        tuple(sp["train_days"]),
        tuple(sp["valid_days"]),
        tuple(sp["test_days"]),
        int(sp["label_cutoff_day"]),
        tuple(sp["stability_days"]) if sp.get("stability_days") else None,
    )


def rebuild_scorers(
    features_dir: Path, report_dir: Path, names: tuple[str, ...], splits: dict[str, SplitData]
) -> dict[str, Scorer]:
    """Retrain a report's selected models from its recorded configurations (ADR-0025).

    Training is deterministic, so this reproduces the models a run judged without storing
    them. Proof, not trust: every rebuilt candidate must reproduce the run's recorded G7
    stability FPRs exactly, and the ensemble its stacker coefficients, or this raises.
    ``splits`` must be the run's own (``load_splits`` with its split and config).
    """
    r: dict[str, Any] = json.loads((report_dir / "metrics.json").read_text("utf-8"))
    fman = load_features_manifest(features_dir)
    if (fman["dataset_fingerprint"], FEATURE_SPEC_VERSION) != (
        r["dataset_fingerprint"],
        r["feature_spec_version"],
    ):
        raise RuntimeError("features or feature spec differ from the report's")
    c = r["config"]
    cfg = ExperimentConfig(
        split=split_of(r), seed=int(c["seed"]), n_jobs=int(c["n_jobs"]),
        deep=bool(c["deep"]), policy_major=int(c["policy_major"]),
    )  # fmt: skip
    candidates = _candidates(cfg)
    need = set(names) | ({"hgb", "mlp", "autoencoder"} if "ensemble" in names else set())
    scorers: dict[str, Scorer] = {}
    for fam in sorted(need - {"ensemble"}):
        params = r["models"][fam]["selection"]["params"]
        options = [o for o in candidates[fam] if o[0] == params]
        if len(options) != 1:
            raise RuntimeError(f"{fam}: recorded params {params} are not in the candidate grid")
        model = options[0][1]()
        _fit(model, splits["train"], splits["train"].y_asof)
        scorers[fam], _ = _calibrate(model, splits["valid"], cfg.policy.threshold_placement)
        log.info("rebuilt", model=fam, params=params)
    if "ensemble" in names:
        results: dict[str, Any] = {}
        _add_ensemble(scorers, results, splits["valid"], cfg.policy.threshold_placement)
        recorded = r["models"]["ensemble"]["selection"]["stacker_coefficients"]
        got = results["ensemble"]["selection"]["stacker_coefficients"]
        if got != recorded:
            raise RuntimeError(f"rebuilt stacker differs from the report's: {got} != {recorded}")
    decision = json.loads((report_dir / "DECISION.json").read_text("utf-8"))
    recorded_rows = decision["champion"]["details"]["candidates"]
    policy = cfg.policy
    for n in names:
        scorers[n].single_threaded()
        want = recorded_rows[n]["serving"]["G7_threshold_stability"]
        got_g7 = stability_check(scorers[n], splits["stability"], policy)
        for key in ("review_fpr", "decline_fpr"):
            if got_g7[key] != want[key]:
                raise RuntimeError(
                    f"rebuilt {n} differs from the recorded run: G7 {key} "
                    f"{got_g7[key]} != {want[key]}"
                )
    return {n: scorers[n] for n in names}


def render_markdown(r: dict[str, Any]) -> str:
    lines = [
        f"# Baseline report: `{r['dataset']}`",
        "",
        "Generated by `riskpulse train baselines`; do not edit by hand. Methodology: "
        "ADR-0010 (temporal validation), ADR-0011 (metrics), ADR-0012 (calibration).",
        "",
        f"* dataset fingerprint `{r['dataset_fingerprint'][:16]}`, "
        f"feature spec `{r['feature_spec_version']}`",
        f"* split (days) train {r['split']['train_days']}, valid {r['split']['valid_days']}, "
        f"test {r['split']['test_days']}, label cutoff day {r['split']['label_cutoff_day']}",
        f"* champion (ADR-0015 policy `{r['promotion']['policy_version']}`): "
        f"**{r['champion'] or 'incumbent kept'}**; degraded-mode model: "
        f"**{r['degraded_model']}**",
        f"* decision recorded at {r['promotion']['champion']['decided_at']}, before the test "
        f"set was opened ({r['ledger']['at']}); test set previously opened: "
        f"{'yes (burned, reporting only)' if r['ledger']['already_burned'] else 'no'}",
        "",
        "## Splits and label maturity",
        "",
        "| split | rows | positives as of cutoff | eventual | ground truth | maturity |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for k, s in r["splits"].items():
        lines.append(
            f"| {k} | {s['rows']:,} | {s['pos_asof']:,} | {s['pos_eventual']:,} "
            f"| {s['pos_true']:,} | {s['label_maturity']:.1%} |"
        )
    lines += [
        "",
        "Train rows are after negative downsampling (weights restore the distribution).",
        "",
        *_promotion_lines(r["promotion"]),
        "",
        *_phase4_lines(r),
        *_policy_lines(r),
        "## Test ranking quality (eventual labels, 95% card-cluster bootstrap CI)",
        "",
        "| model | valid PR-AUC | PR-AUC | ROC-AUC | recall @ FPR 0.1% | recall @ FPR 1% "
        "| PR-AUC (ground truth) | PR-AUC (raw score) |",
        "|---|---:|---|---|---|---|---:|---:|",
    ]
    order = sorted(
        r["models"], key=lambda n: -r["models"][n]["test"]["ranking_eventual"]["pr_auc"]["value"]
    )
    for n in order:
        t = r["models"][n]["test"]
        e = t["ranking_eventual"]
        lines.append(
            f"| {n} | {r['models'][n]['selection']['valid_pr_auc']:.3f} "
            f"| {_ci(e['pr_auc'])} | {e['roc_auc']['value']:.4f} "
            f"| {_ci(e['recall_at_fpr_0.001'])} | {_ci(e['recall_at_fpr_0.01'])} "
            f"| {t['ranking_ground_truth']['pr_auc']:.3f} | {t['pr_auc_raw_score']:.3f} |"
        )
    lines += [
        "",
        "## Operating points: thresholds fixed on validation, realised on test",
        "",
        "| model | target FPR | realised FPR | recall | precision | $ recall | alerts/10k |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for n in order:
        for key, op in r["models"][n]["test"]["operating_points"].items():
            o = op["eventual_labels"]
            lines.append(
                f"| {n} | {float(key):.1%} | {o['fpr']:.3%} | {o['recall']:.3f} "
                f"| {o['precision']:.3f} | {o['amount_recall']:.3f} | {o['alerts_per_10k']:.1f} |"
            )
    shown = [n for n in order if n not in {"prior", "amount_lr"}]
    types = list(
        r["models"][r["champion"] or "hgb"]["test"]["operating_points"]["0.01"][
            "recall_by_fraud_type"
        ]
    )
    lines += ["", "## Recall by fraud type (thresholds for FPR 1%, ground-truth type)", ""]
    lines += ["| model | " + " | ".join(types) + " |", "|---|" + "---:|" * len(types)]
    for n in shown:
        per = r["models"][n]["test"]["operating_points"]["0.01"]["recall_by_fraud_type"]
        lines.append(f"| {n} | " + " | ".join(f"{per[t]['recall']:.3f}" for t in types) + " |")
    lines.append("")
    counts = r["models"][r["champion"] or "hgb"]["test"]["operating_points"]["0.01"]
    lines.append(
        "n per type: " + ", ".join(f"{t} {counts['recall_by_fraud_type'][t]['n']}" for t in types)
    )
    lines += [
        "",
        "## Calibration (test, eventual labels)",
        "",
        "| model | method | ECE (adaptive) | Brier | log loss | expected / observed positives |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for n in order:
        m = r["models"][n]
        c = m["test"]["calibration_eventual"]
        lines.append(
            f"| {n} | {m['calibration']['method']} | {c['ece_adaptive']:.5f} | {c['brier']:.5f} "
            f"| {c['log_loss']:.5f} | {c['expected_positives']:.0f} / "
            f"{c['observed_positives']:.0f} |"
        )
    if r["ablations"]:
        a = r["ablations"]
        lines += [
            "",
            "## Ablations",
            "",
            "| variant | PR-AUC (eventual labels) | recall @ FPR 1% |",
            "|---|---:|---:|",
            f"| temporal protocol ({a['temporal_reference']['model']}) "
            f"| {a['temporal_reference']['ranking_eventual']['pr_auc']:.3f} "
            f"| {a['temporal_reference']['ranking_eventual']['recall_at_fpr_0.01']:.3f} |",
            f"| trained on ground truth (oracle labels) "
            f"| {a['oracle_labels']['ranking_eventual']['pr_auc']:.3f} "
            f"| {a['oracle_labels']['ranking_eventual']['recall_at_fpr_0.01']:.3f} |",
            f"| naive random row split (leaky) "
            f"| {a['naive_random_split']['ranking_eventual']['pr_auc']:.3f} "
            f"| {a['naive_random_split']['ranking_eventual']['recall_at_fpr_0.01']:.3f} |",
        ]
        if "novelty" in a:
            lines += _novelty_lines(a["novelty"])
    lines += [
        "",
        "## Cost (component level, this host)",
        "",
        "| model | fit seconds | batch scoring µs/row |",
        "|---|---:|---:|",
    ]
    for n in order:
        m = r["models"][n]
        lines.append(
            f"| {n} | {m['selection']['fit_seconds']} | {m['test']['batch_score_us_per_row']} |"
        )
    lines += [
        "",
        f"Host: {r['host']['platform']}. Total experiment wall time: {r['wall_seconds']} s. "
        "Single-row latency and end-to-end figures are in docs/BENCHMARKS.md.",
        "",
    ]
    return "\n".join(lines)
