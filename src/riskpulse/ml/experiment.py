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
from riskpulse.ml.metrics import (
    FPR_TARGETS,
    calibration,
    cluster_bootstrap,
    operating_point,
    precision_at_k,
    ranking_metrics,
    threshold_for_fpr,
)
from riskpulse.ml.promotion import (
    POLICY,
    POLICY_VERSION,
    Decision,
    challenge,
    crossfit_calibrated,
    first_selection,
    paired_bootstrap,
    record_evaluation,
    serving_check,
)
from riskpulse.ml.registry import Registry, Stage
from riskpulse.ml.scorer import Scorer
from riskpulse.observability.logging import get_logger

log = get_logger(__name__)

OPERATING_FPRS: tuple[float, ...] = (0.001, 0.01)
LEDGER = Path("reports/evaluation_ledger.jsonl")


def _log_loss(y: NDArray[Any], p: NDArray[Any]) -> float:
    pf = np.clip(np.asarray(p, dtype=np.float64), 1e-7, 1 - 1e-7)
    yf = np.asarray(y, dtype=np.float64)
    return float(-np.mean(yf * np.log(pf) + (1 - yf) * np.log(1 - pf)))


def _decide(
    scorers: dict[str, Scorer], va: SplitData, reg: Registry | None
) -> tuple[Decision, Decision, dict[str, Any]]:
    """ADR-0015 on validation only. Returns (champion decision, degraded decision, record)."""
    names = [n for n in (*POLICY.eligible, *POLICY.degraded_eligible) if n in scorers]
    for n in names:
        scorers[n].single_threaded()  # the serving configuration is what gets judged
    oof = {
        n: crossfit_calibrated(
            scorers[n].model.score(va.X), va.y_asof, va.ts_ms, scorers[n].calibrator.method
        )
        for n in names
    }
    serving = {n: serving_check(scorers[n], va.X) for n in names}
    incumbent: str | None = None
    cid = reg.champion() if reg is not None else None
    if (
        reg is not None
        and cid is not None
        and (reg.get(cid).card.get("feature_spec_version") == FEATURE_SPEC_VERSION)
    ):
        inc = reg.load(cid).single_threaded()
        oof["incumbent"] = crossfit_calibrated(
            inc.model.score(va.X), va.y_asof, va.ts_ms, inc.calibrator.method
        )
        incumbent = cid
    boot = paired_bootstrap(va.y_asof, oof, va.card)
    first = first_selection(boot, serving, POLICY.eligible)
    if incumbent is None or first.selected is None:
        decision = first
    else:
        log_loss = {n: _log_loss(va.y_asof, v) for n, v in oof.items()}
        decision = challenge(boot, first.selected, "incumbent", log_loss, serving[first.selected])
        decision.details["challenger_selection"] = first.to_dict()
        decision.details["incumbent_bundle"] = incumbent
        if decision.selected == "incumbent":
            decision.selected = None  # keep the registered champion
    degraded = first_selection(boot, serving, POLICY.degraded_eligible)
    record = {
        "policy_version": POLICY_VERSION,
        "validation_rows": va.n,
        "validation_positives_asof": int(va.y_asof.sum()),
        "champion": decision.to_dict(),
        "degraded": degraded.to_dict(),
    }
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


Factory = Callable[[], zoo.ScoreModel]


def _candidates(cfg: ExperimentConfig) -> dict[str, list[tuple[dict[str, Any], Factory]]]:
    s, j = cfg.seed, cfg.n_jobs
    hgb_grid: list[dict[str, Any]] = [
        {"learning_rate": 0.05, "max_iter": 400, "max_leaf_nodes": 31},
        {"learning_rate": 0.1, "max_iter": 200, "max_leaf_nodes": 31},
        {"learning_rate": 0.1, "max_iter": 300, "max_leaf_nodes": 63},
    ]
    return {
        "prior": [({}, zoo.PriorModel)],
        "amount_lr": [({}, zoo.amount_lr)],
        "rules": [({}, zoo.RulesModel)],
        "logreg": [({"alpha": a}, partial(zoo.logreg, a)) for a in (1.0, 10.0)],
        "random_forest": [({}, lambda: zoo.random_forest(s, j))],
        "isolation_forest": [({}, lambda: zoo.isolation_forest(s, j))],
        "hgb": [(g, partial(zoo.hgb, "hgb", seed=s, **g)) for g in hgb_grid],
    }


def _fit(model: zoo.ScoreModel, d: SplitData, y: NDArray[Any]) -> float:
    t0 = time.perf_counter()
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
        trials.append({"params": params, "valid_pr_auc": ap, "fit_seconds": round(fit_s, 2)})
        log.info("trial", family=family, params=params, valid_pr_auc=round(ap, 4))
        if best is None or ap > best[0]:
            sel = {"params": params, "fit_seconds": round(fit_s, 2), "valid_pr_auc": round(ap, 5)}
            best = (ap, model, sel)
    if best is None:  # pragma: no cover - every family has at least one option
        raise RuntimeError(f"no candidates for {family}")
    return best[1], {**best[2], "trials": trials}


def _calibrate(model: zoo.ScoreModel, va: SplitData) -> tuple[Scorer, dict[str, Any]]:
    sv = model.score(va.X)
    cal, cv = select_calibrator(sv, va.y_asof, va.ts_ms)
    pv = cal.predict(sv)
    thresholds = {f"{t:g}": threshold_for_fpr(va.y_asof, pv, t) for t in OPERATING_FPRS}
    info = {
        "method": cal.method,
        "crossfit_log_loss": {k: round(v, 6) for k, v in cv.items()},
        "valid": _calibration_brief(va.y_asof, pv),
    }
    return Scorer(model, cal, thresholds), info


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
    return {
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
        scorer, cal = _calibrate(model, va)
        sel = {"params": params, "fit_seconds": round(fit_s, 2), "valid_pr_auc": round(ap, 5)}
        out[name] = (scorer, sel, cal)
    return out


def run_experiment(
    features_dir: Path,
    report_dir: Path,
    registry_root: Path | None = None,
    cfg: ExperimentConfig | None = None,
) -> dict[str, Any]:
    cfg = cfg or ExperimentConfig()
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
        scorer, cal = _calibrate(model, splits["valid"])
        scorers[family] = scorer
        results[family] = {"selection": sel, "calibration": cal}

    best_hgb_params = results["hgb"]["selection"]["params"]
    for name, (scorer, sel, cal) in _tier_ablations(best_hgb_params, splits, cfg).items():
        scorers[name] = scorer
        results[name] = {"selection": sel, "calibration": cal}

    # ADR-0015: decide on validation and write the decision to disk before test is opened.
    reg = Registry(registry_root) if registry_root is not None else None
    decision, degraded, promotion = _decide(scorers, splits["valid"], reg)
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
        note=f"riskpulse train baselines ({len(scorers)} models)",
    )
    for name, scorer in scorers.items():
        results[name]["test"] = _evaluate(scorer, te, cfg)
        log.info(
            "evaluated", model=name,
            test_pr_auc=results[name]["test"]["ranking_eventual"]["pr_auc"]["value"],
        )  # fmt: skip
    champion = decision.selected  # None: the registered incumbent stays champion

    ablations: dict[str, Any] = {}
    if cfg.run_ablations:
        fam = "hgb"
        params = results[fam]["selection"]["params"]
        ablations["oracle_labels"] = _oracle_ablation(fam, candidates[fam], params, splits)
        ablations["naive_random_split"] = _naive_split_ablation(
            features_dir, candidates[fam], params, cfg
        )
        ablations["temporal_reference"] = {
            "model": fam,
            "ranking_eventual": {
                m: v["value"] for m, v in results[fam]["test"]["ranking_eventual"].items()
            },
        }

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
            card = {
                "model": model_name,
                "role": role,
                "feature_spec_version": FEATURE_SPEC_VERSION,
                "features": list(scorers[model_name].features),
                "dataset": fman["dataset"],
                "dataset_fingerprint": fman["dataset_fingerprint"],
                "split": asdict(cfg.split),
                "selection": results[model_name]["selection"],
                "calibration": results[model_name]["calibration"]["method"],
                "thresholds": scorers[model_name].thresholds,
                "promotion_policy": POLICY_VERSION,
                "decision": promotion[role],
                "test_metrics": results[model_name]["test"]["ranking_eventual"],
                "riskpulse_version": __version__,
                "sklearn_version": sklearn.__version__,
            }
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
