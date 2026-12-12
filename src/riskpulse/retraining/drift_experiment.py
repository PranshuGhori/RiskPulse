"""The controlled drift experiment (ADR-0027): one command, both arms, every strategy.

For each arm (control, drift) the simulator dataset and its reference backfill are built
if absent. Then, for each strategy, the retraining controller (ADR-0026) runs at the
bootstrap day and every weekly decision day, each strategy in its own registry:

1. ``step`` decides (triggers → train → policy v3 → shadow → conditional promotion);
2. a promotion is baked: the new and the previous champion replay the first rows served
   after the decision, through the paired canary, and a breach rolls the registry back;
3. the champion serving after the decision is evaluated on the week that follows, on
   eventual labels (operator view, available after the fact) and on ground truth
   (diagnostic, ADR-0025).

Training at a given (dataset, day) is deterministic and shared by every strategy that
needs it. Fault injection then force-promotes broken variants of the control arm's first
champion and bakes them against it. Results, a generated report and SVG charts go to
``out_dir``. Nothing here tunes anything: every parameter is fixed in ADR-0027.
"""

from __future__ import annotations

import json
import math
import platform
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from riskpulse import __version__
from riskpulse.features.backfill import backfill, load_features_manifest
from riskpulse.ml.data import load_split
from riskpulse.ml.decision import DECLINE, REVIEW
from riskpulse.ml.metrics import ranking_metrics
from riskpulse.ml.registry import Registry, Stage
from riskpulse.ml.scorer import Scorer
from riskpulse.observability.logging import get_logger
from riskpulse.retraining.canary import Verdict, paired_check
from riskpulse.retraining.controller import (
    NO_CUTOFF,
    STRATEGIES,
    ControllerConfig,
    TrainCache,
    step,
)
from riskpulse.retraining.faults import permuted, scaled_thresholds
from riskpulse.retraining.svg import line_chart
from riskpulse.simulator.config import SimulatorConfig
from riskpulse.simulator.sinks.parquet import generate_dataset

log = get_logger(__name__)


@dataclass(frozen=True)
class ExperimentPlan:
    """Fixed by ADR-0027 before any experiment data was generated."""

    arms: tuple[tuple[str, str], ...] = (
        ("control", "configs/simulator/exp6b-control.yaml"),
        ("drift", "configs/simulator/exp6b-drift.yaml"),
    )
    strategies: tuple[str, ...] = STRATEGIES
    bootstrap_day: int = 91
    decision_days: tuple[int, ...] = tuple(range(98, 155, 7))  # 98 ... 154
    week_starts: tuple[int, ...] = tuple(range(91, 155, 7))  # weeks 91-97 ... 154-160
    bake_days: int = 3  # rows replayed for a bake: the first 3 days after the decision
    benign: tuple[int, int] = (98, 112)
    harmful_from: int = 112
    novel_type: str = "mimicry"
    fault_arm: str = "control"
    fault_day: int = 105
    faults: tuple[tuple[str, float], ...] = (
        ("permuted", 0),
        ("thresholds", 0.25),
        ("thresholds", 0.5),
        ("thresholds", 0.8),
        ("thresholds", 1.25),
        ("thresholds", 2.0),
        ("thresholds", 4.0),
    )
    controller: ControllerConfig = field(default_factory=ControllerConfig)


# --------------------------------------------------------------------------- data
def ensure_dataset(config_path: Path, data_root: Path) -> Path:
    """Simulate and backfill an arm unless both already exist; returns the features dir."""
    cfg = SimulatorConfig.from_yaml(config_path)
    sim, feats = data_root / "sim" / cfg.name, data_root / "features" / cfg.name
    if not (sim / "manifest.json").exists():
        log.info("experiment_generating", arm=cfg.name)
        generate_dataset(cfg, sim)
    if not feats.exists():
        log.info("experiment_backfilling", arm=cfg.name)
        backfill(sim, feats)
    return feats


# --------------------------------------------------------------------------- evaluation
def _wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float] | None:
    if n == 0:
        return None
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (round(c - h, 4), round(c + h, 4))


def _rate(flags: np.ndarray[Any, Any], mask: np.ndarray[Any, Any]) -> dict[str, Any]:
    n, k = int(mask.sum()), int(flags[mask].sum())
    return {"n": n, "k": k, "rate": round(k / n, 6) if n else None, "ci95": _wilson(k, n)}


def evaluate_week(
    scorer: Scorer, features_dir: Path, start: int, novel_type: str
) -> dict[str, Any]:
    """The serving champion on days [start, start+7): eventual labels and ground truth."""
    d = load_split(features_dir, "week", (start, start + 7), NO_CUTOFF)  # every label
    p = scorer.predict_proba(d.X)
    codes = scorer.decide(p, d.X)
    review, decline = codes >= REVIEW, codes == DECLINE
    y, t = d.y_eventual == 1, d.y_true == 1
    novel = d.fraud_type == novel_type
    return {
        "days": [start, start + 7],
        "rows": d.n,
        "eventual": {
            "positives": int(y.sum()),
            "pr_auc": round(float(ranking_metrics(y.astype(np.int8), p)["pr_auc"]), 5)
            if y.any()
            else None,
            "review_recall": _rate(review, y),
            "decline_recall": _rate(decline, y),
            "review_fpr": _rate(review, ~y),
            "decline_fpr": _rate(decline, ~y),
        },
        "truth": {
            "positives": int(t.sum()),
            "review_recall": _rate(review, t),
            "review_fpr": _rate(review, ~t),
            "decline_fpr": _rate(decline, ~t),
        },
        "novel_type": {"name": novel_type, "review_recall": _rate(review, novel & t)},
    }


def _rows(features_dir: Path, start: int, days: int) -> np.ndarray[Any, Any]:
    X: np.ndarray[Any, Any] = load_split(features_dir, "bake", (start, start + days), NO_CUTOFF).X
    return X


def bake(
    reg: Registry, features_dir: Path, day: int, plan: ExperimentPlan
) -> dict[str, Any] | None:
    """Replay the rows after a promotion through the paired canary; roll back on breach."""
    b = reg.bake()
    if b is None or b.get("status") != "baking":
        return None
    new, old = reg.load(b["bundle_id"]), reg.load(b["against"])
    v = paired_check(new, old, _rows(features_dir, day, plan.bake_days), plan.controller.guardrails)
    out: dict[str, Any] = {"bundle": b["bundle_id"], "against": b["against"], **v.to_dict()}
    if v.status == "breach":
        out["restored"] = reg.rollback(
            reason=f"bake: {v.reason}", expected_champion=b["bundle_id"], check_expected=True
        )
    elif v.status == "passed":
        reg.close_bake(b["bundle_id"], evidence=v.to_dict())
    return out


# --------------------------------------------------------------------------- the run
def run_strategy(
    features_dir: Path,
    registry_root: Path,
    strategy: str,
    plan: ExperimentPlan,
    *,
    cache: TrainCache,
    evals: dict[tuple[str, int], dict[str, Any]],
) -> dict[str, Any]:
    reg = Registry(registry_root)
    decisions, weeks = [], []
    days = (plan.bootstrap_day, *plan.decision_days)
    for day in days:
        rec = step(features_dir, registry_root, day, strategy=strategy, cfg=plan.controller,
                   cache=cache)  # fmt: skip
        baked = bake(reg, features_dir, day, plan) if rec["outcome"] == "promoted" else None
        decisions.append(_brief(rec, baked))
        champion = reg.champion()
        if day in plan.week_starts and champion is not None:
            key = (champion, day)
            if key not in evals:
                evals[key] = evaluate_week(reg.load(champion), features_dir, day, plan.novel_type)
            weeks.append({"start": day, "champion": champion, **evals[key]})
    return {"decisions": decisions, "weeks": weeks}


def _brief(rec: dict[str, Any], baked: dict[str, Any] | None) -> dict[str, Any]:
    trig = rec.get("triggers", {})
    out: dict[str, Any] = {
        "day": rec["as_of_day"],
        "fired": rec["fired"],
        "attempted": rec["attempted"],
        "outcome": rec["outcome"],
        "champion_before": rec["champion_before"],
        "champion_after": rec.get("champion_after", rec["champion_before"]),
        "seconds": rec["seconds"],
        "triggers": {
            k: {kk: vv for kk, vv in v.items() if kk not in {"current", "reference"}}
            for k, v in trig.items()
        },
    }
    if "decision" in rec:
        ch = rec["decision"]["champion"]
        out["decision"] = {"selected": ch["selected"], "reason": ch["reason"], "kind": ch["kind"]}
    if "shadow" in rec:
        out["shadow"] = {k: rec["shadow"][k] for k in ("status", "rows", "ratios", "reason")}
    if baked is not None:
        out["bake"] = baked
        if "restored" in baked:
            out["champion_after"] = baked["restored"]
    return out


def inject_faults(
    features_dir: Path, base: Scorer, run_dir: Path, plan: ExperimentPlan
) -> list[dict[str, Any]]:
    """Force-promote each broken variant over ``base`` and bake it (ADR-0027 H6)."""
    X = _rows(features_dir, plan.fault_day, plan.bake_days)
    out = []
    for kind, arg in plan.faults:
        bad = permuted(base, seed=int(arg)) if kind == "permuted" else scaled_thresholds(base, arg)
        reg = Registry(run_dir / f"fault-{kind}-{arg:g}")
        good = reg.register(base, {"model": "base", "role": "champion"})
        reg.promote(good.bundle_id, Stage.CHAMPION, reason="fault injection: base")
        b = reg.register(bad, {"model": f"fault:{kind}:{arg:g}", "role": "champion"})
        reg.promote(b.bundle_id, Stage.CHAMPION, reason=f"fault injection: {kind} {arg:g}")
        v: Verdict = paired_check(bad, base, X, plan.controller.guardrails)
        rec: dict[str, Any] = {"fault": kind, "arg": arg, **v.to_dict()}
        if v.status == "breach":
            rec["restored"] = reg.rollback(
                reason=f"bake: {v.reason}", expected_champion=b.bundle_id, check_expected=True
            )
            rec["rolled_back_to_base"] = rec["restored"] == good.bundle_id
        out.append(rec)
        log.info("fault_injected", fault=kind, arg=arg, status=v.status, rows=v.rows)
    return out


def run(plan: ExperimentPlan, data_root: Path, run_dir: Path, out_dir: Path) -> dict[str, Any]:
    t0 = time.perf_counter()
    arms: dict[str, Any] = {}
    first: dict[str, str] = {}
    fault_base: Scorer | None = None
    for arm, cfg_path in plan.arms:
        feats = ensure_dataset(Path(cfg_path), data_root)
        fman = load_features_manifest(feats)
        cache: TrainCache = {}
        evals: dict[tuple[str, int], dict[str, Any]] = {}
        arms[arm] = {"features": str(feats), "dataset_fingerprint": fman["dataset_fingerprint"],
                     "strategies": {}}  # fmt: skip
        for s in plan.strategies:
            t = time.perf_counter()
            root = run_dir / arm / s / "registry"
            res = run_strategy(feats, root, s, plan, cache=cache, evals=evals)
            res["seconds"] = round(time.perf_counter() - t, 1)
            arms[arm]["strategies"][s] = res
            first[f"{arm}/{s}"] = res["decisions"][0]["champion_after"]
            if arm == plan.fault_arm and fault_base is None and first[f"{arm}/{s}"]:
                fault_base = Registry(root).load(first[f"{arm}/{s}"])
            log.info("strategy_done", arm=arm, strategy=s, seconds=res["seconds"])
    faults = (
        inject_faults(Path(arms[plan.fault_arm]["features"]), fault_base, run_dir / "faults", plan)
        if fault_base is not None
        else []
    )
    report = {
        "adr": "0027",
        "riskpulse_version": __version__,
        "plan": _plan_dict(plan),
        "bootstrap_champions": first,
        "bootstrap_identical": len(set(first.values())) == 1,
        "arms": arms,
        "faults": faults,
        "host": {"platform": platform.platform(), "machine": platform.machine()},
        "wall_seconds": round(time.perf_counter() - t0, 1),
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "results.json").write_text(json.dumps(report, indent=2, default=float) + "\n")
    write_charts(report, out_dir)
    (out_dir / "REPORT.md").write_text(render(report), "utf-8")
    return report


def _plan_dict(plan: ExperimentPlan) -> dict[str, Any]:
    d = asdict(plan)
    d["controller"] = plan.controller.to_dict()
    return d


# --------------------------------------------------------------------------- outputs
def _series(report: dict[str, Any], arm: str, path: tuple[str, ...]) -> dict[str, list[Any]]:
    out = {}
    for s, res in report["arms"][arm]["strategies"].items():
        pts = []
        for w in res["weeks"]:
            v: Any = w
            for k in path:
                v = v[k]
            pts.append((w["start"], v))
        out[s] = pts
    return out


def write_charts(report: dict[str, Any], out_dir: Path) -> None:
    plan = report["plan"]
    marks = [(plan["harmful_from"], "mimicry starts")]
    bands = [(plan["benign"][0], plan["benign"][1], "holiday")]
    rec, fpr, mim = (
        ("eventual", "review_recall", "rate"),
        ("eventual", "review_fpr", "rate"),
        ("novel_type", "review_recall", "rate"),
    )
    charts = {
        "drift-review-recall.svg": ("drift", rec, "Drift arm: review recall (eventual labels)"),
        "drift-mimicry-recall.svg": ("drift", mim, "Drift arm: recall on mimicry (ground truth)"),
        "drift-review-fpr.svg": ("drift", fpr, "Drift arm: review FPR (eventual; budget 1 %)"),
        "control-review-recall.svg": ("control", rec, "Control arm: review recall (eventual)"),
        "control-review-fpr.svg": ("control", fpr, "Control arm: review FPR (eventual)"),
    }
    for name, (arm, path, title) in charts.items():
        mk, bd = (marks, bands) if arm == "drift" else ([], [])
        series = _series(report, arm, path)
        ys = [y for pts in series.values() for _, y in pts if y is not None]
        lo, hi = (min(ys), max(ys)) if ys else (0.0, 1.0)
        pad = (hi - lo) * 0.15 or 0.05
        (out_dir / name).write_text(
            line_chart(
                series,
                title=title,
                xlabel="week starting day",
                ylabel=path[1].replace("_", " "),
                y_range=(max(0.0, lo - pad), hi + pad),
                markers=mk,
                bands=bd,
                y_format="{:.1%}" if "fpr" in path[1] else "{:.2f}",
            ),
            "utf-8",
        )


def _fmt(r: dict[str, Any] | None, pct: bool = False) -> str:
    if r is None or r.get("rate") is None:
        return "n/a"
    v = r["rate"]
    return f"{v:.2%}" if pct else f"{v:.3f}"


def render(report: dict[str, Any]) -> str:
    plan = report["plan"]
    lines = [
        "# Drift experiment: retraining controller and automatic rollback (ADR-0027)",
        "",
        "Generated by `riskpulse experiment drift`; do not edit by hand. Plan, hypotheses and "
        "every parameter were fixed in ADR-0027 before the data was generated.",
        "",
        f"* bootstrap day {plan['bootstrap_day']}, decision days {plan['decision_days']}, "
        f"policy `{plan['controller']['policy_version']}`, families "
        f"{plan['controller']['families']}",
        f"* bootstrap champion identical in every arm and strategy: "
        f"**{'yes' if report['bootstrap_identical'] else 'NO'}** "
        f"({sorted(set(report['bootstrap_champions'].values()))})",
        f"* wall time {report['wall_seconds']} s on {report['host']['platform']}",
        "",
        "Charts: [drift review recall](drift-review-recall.svg), "
        "[drift mimicry recall](drift-mimicry-recall.svg), "
        "[drift review FPR](drift-review-fpr.svg), "
        "[control review recall](control-review-recall.svg), "
        "[control review FPR](control-review-fpr.svg).",
    ]
    for arm, a in report["arms"].items():
        lines += ["", f"## Arm `{arm}`", "", "### Decisions", ""]
        lines += [
            "| strategy | day | fired | outcome | drift (sig. features; score PSI) "
            "| performance (recall ratio; FPR ratio) | shadow / bake | seconds |",
            "|---|---:|---|---|---|---|---|---:|",
        ]
        for s, res in a["strategies"].items():
            for d in res["decisions"]:
                tr = d["triggers"]
                dr = tr.get("drift", {})
                pf = tr.get("performance", {})
                drift_s = (
                    f"{len(dr.get('significant_features', []))}; {dr.get('score_psi')}"
                    + (" **fired**" if dr.get("fired") else "")
                    if dr.get("evaluable")
                    else "n/a"
                )
                perf_s = (
                    f"{pf.get('recall_ratio')}; {pf.get('fpr_ratio')}"
                    + (" **fired**" if pf.get("fired") else "")
                    if pf.get("evaluable")
                    else "n/a"
                )
                sb = []
                if "shadow" in d:
                    sb.append(f"shadow {d['shadow']['status']}")
                if "bake" in d:
                    sb.append(f"bake {d['bake']['status']} ({d['bake']['rows']} rows)")
                lines.append(
                    f"| {s} | {d['day']} | {', '.join(d['fired']) or '-'} | {d['outcome']} "
                    f"| {drift_s} | {perf_s} | {'; '.join(sb) or '-'} | {d['seconds']} |"
                )
        lines += [
            "",
            "### Weekly quality of the serving champion",
            "",
            "Eventual labels (the operator's view, after the fact); mimicry recall on ground "
            "truth. 95 % Wilson intervals in `results.json`.",
            "",
            "| strategy | week | champion | review recall | decline recall | review FPR "
            "| decline FPR | PR-AUC | mimicry recall (n) |",
            "|---|---:|---|---:|---:|---:|---:|---:|---|",
        ]
        for s, res in a["strategies"].items():
            for w in res["weeks"]:
                e = w["eventual"]
                nt = w["novel_type"]["review_recall"]
                lines.append(
                    f"| {s} | {w['start']} | {w['champion'][:8]} | {_fmt(e['review_recall'])} "
                    f"| {_fmt(e['decline_recall'])} | {_fmt(e['review_fpr'], True)} "
                    f"| {_fmt(e['decline_fpr'], True)} | {e['pr_auc']} "
                    f"| {_fmt(nt)} ({nt['n']}) |"
                )
    lines += [
        "",
        "## Fault injection (bake guard)",
        "",
        f"Broken variants of the control arm's first champion, force-promoted over it and "
        f"baked on days {plan['fault_day']}-{plan['fault_day'] + plan['bake_days'] - 1}.",
        "",
        "| fault | verdict | rows to verdict | review ratio | decline ratio | rolled back |",
        "|---|---|---:|---:|---:|:-:|",
    ]
    for f in report["faults"]:
        lines.append(
            f"| {f['fault']} {f['arg']:g} | {f['status']} | {f['rows']} "
            f"| {f['ratios'].get('review')} | {f['ratios'].get('decline')} "
            f"| {'yes' if f.get('rolled_back_to_base') else 'no'} |"
        )
    return "\n".join(lines) + "\n"
