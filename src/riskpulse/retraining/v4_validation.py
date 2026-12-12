"""Independent validation of policy v4 and guard v2 (ADR-0030): one command, fresh seed.

ADR-0027's design is run again on two arms never generated before. Each arm runs under
two configurations:
- **Candidate:** policy v4 for decisions, guard v2 for bakes.
- **Reference:** policy v3 with guard v1, the defaults.

ADR-0030's adoption criteria A1-A4 are computed from the run, with no free parameter, and
the decision rule is applied mechanically: adopt only if all four hold.

The ADR-0027 module is hash-locked, so it is reused, never edited: datasets, weekly
evaluation and the v1 bake come from ``drift_experiment``. What is new here:
- the guard-v2 bake;
- paired promotion outcomes (exact McNemar);
- the criteria themselves.
"""

from __future__ import annotations

import json
import math
import platform
import time
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np

from riskpulse import __version__
from riskpulse.features.backfill import load_features_manifest
from riskpulse.ml.data import load_split
from riskpulse.ml.decision import DECLINE, REVIEW
from riskpulse.ml.promotion import POLICIES, policy_version, record_evaluation
from riskpulse.ml.registry import Registry, Stage
from riskpulse.ml.scorer import Scorer
from riskpulse.observability.logging import get_logger
from riskpulse.retraining.anchored import AnchoredConfig, anchored_check, card_flag_rates
from riskpulse.retraining.canary import paired_check
from riskpulse.retraining.controller import NO_CUTOFF, TrainCache, step
from riskpulse.retraining.drift_experiment import (
    ExperimentPlan,
    _brief,
    _rows,
    ensure_dataset,
    evaluate_week,
)
from riskpulse.retraining.drift_experiment import bake as bake_v1
from riskpulse.retraining.faults import permuted, scaled_thresholds

log = get_logger(__name__)

ALPHA = 0.05  # every McNemar test (ADR-0030)
FPR_TOLERANCE = 1.25  # G7's tolerance, applied to realised FPR on operator labels


@dataclass(frozen=True)
class ValidationPlan:
    """Fixed by ADR-0030 before the arms existed."""

    base: ExperimentPlan = field(
        default_factory=lambda: ExperimentPlan(
            arms=(
                ("control", "configs/simulator/exp8-control.yaml"),
                ("drift", "configs/simulator/exp8-drift.yaml"),
            )
        )
    )
    # name -> (policy major, guard v2?)
    configs: tuple[tuple[str, int, bool], ...] = (("v4", 4, True), ("v3", 3, False))
    candidate: str = "v4"
    end_day: int = 161  # last day + 1 of every arm
    anchored: AnchoredConfig = field(default_factory=AnchoredConfig)
    a4_required: tuple[tuple[str, float], ...] = (
        ("permuted", 0),
        ("thresholds", 0.25),
        ("thresholds", 4.0),
    )

    def experiment(self, major: int) -> ExperimentPlan:
        return replace(self.base, controller=replace(self.base.controller, policy_major=major))


# --------------------------------------------------------------------------- bakes
def bake_v2(
    reg: Registry, features_dir: Path, day: int, plan: ExperimentPlan, acfg: AnchoredConfig
) -> dict[str, Any] | None:
    """The ADR-0027 bake under guard v2: each model anchored to its own card."""
    b = reg.bake()
    if b is None or b.get("status") != "baking":
        return None
    new, old = reg.load(b["bundle_id"]), reg.load(b["against"])
    a_new = card_flag_rates(reg.get(b["bundle_id"]).card)
    a_old = card_flag_rates(reg.get(b["against"]).card)
    X = _rows(features_dir, day, plan.bake_days)
    cfg = plan.controller.guardrails
    if a_new is None or a_old is None:  # never for controller bundles; stated if it happens
        v = paired_check(new, old, X, cfg)
        guard = "v1 (no flag rates on a card)"
    else:
        v = anchored_check(new, old, X, {"new": a_new, "ref": a_old}, cfg=cfg, acfg=acfg)
        guard = "v2"
    out: dict[str, Any] = {"bundle": b["bundle_id"], "against": b["against"], "guard": guard,
                           **v.to_dict()}  # fmt: skip
    if v.status == "breach":
        out["restored"] = reg.rollback(
            reason=f"bake: {v.reason}", expected_champion=b["bundle_id"], check_expected=True
        )
    elif v.status == "passed":
        reg.close_bake(b["bundle_id"], evidence=v.to_dict())
    return out


def run_strategy(
    features_dir: Path,
    registry_root: Path,
    strategy: str,
    plan: ExperimentPlan,
    *,
    guard_v2: AnchoredConfig | None,
    cache: TrainCache,
    evals: dict[tuple[str, int], dict[str, Any]],
) -> dict[str, Any]:
    """``drift_experiment.run_strategy`` with the bake chosen by configuration."""
    reg = Registry(registry_root)
    decisions, weeks, promotions = [], [], []
    for day in (plan.bootstrap_day, *plan.decision_days):
        rec = step(features_dir, registry_root, day, strategy=strategy, cfg=plan.controller,
                   cache=cache)  # fmt: skip
        baked = None
        if rec["outcome"] == "promoted":
            baked = (
                bake_v2(reg, features_dir, day, plan, guard_v2)
                if guard_v2 is not None
                else bake_v1(reg, features_dir, day, plan)
            )
            if rec["champion_before"] is not None:
                promotions.append({
                    "day": day, "promoted": rec["champion_after"],
                    "replaced": rec["champion_before"],
                    "bake": None if baked is None else {
                        k: baked.get(k) for k in ("status", "rows", "ratios", "reason", "guard")},
                    "rolled_back": baked is not None and "restored" in baked,
                })  # fmt: skip
        decisions.append(_brief(rec, baked))
        champion = reg.champion()
        if day in plan.week_starts and champion is not None:
            key = (champion, day)
            if key not in evals:
                evals[key] = evaluate_week(reg.load(champion), features_dir, day, plan.novel_type)
            weeks.append({"start": day, "champion": champion, **evals[key]})
    return {"decisions": decisions, "weeks": weeks, "promotions": promotions}


# --------------------------------------------------------------------------- paired tests
def mcnemar(only_a: int, only_b: int) -> float:
    """Exact two-sided McNemar p-value from the discordant counts."""
    n = only_a + only_b
    if n == 0:
        return 1.0
    k = min(only_a, only_b)
    tail = sum(math.comb(n, i) for i in range(k + 1))  # exact: Python integers
    return min(1.0, 2 * tail / (1 << n))


def _flags(codes: np.ndarray[Any, Any], level: str) -> np.ndarray[Any, Any]:
    out: np.ndarray[Any, Any] = codes == DECLINE if level == "decline" else codes >= REVIEW
    return out


def paired_outcome(
    new: Scorer, old: Scorer, features_dir: Path, *, start: int, end: int, novel_type: str
) -> dict[str, Any]:
    """``new`` against ``old`` on the same rows, days [start, end), eventual labels.

    Weekly chunks keep memory bounded; only counts are kept.
    """
    c = dict.fromkeys(("pos", "neg", "novel_pos"), 0)
    disc = {lv: {"only_old": 0, "only_new": 0} for lv in ("review", "decline", "novel_review")}
    fp = {m: {"review": 0, "decline": 0} for m in ("new", "old")}
    for s in range(start, end, 7):
        d = load_split(features_dir, "paired", (s, min(s + 7, end)), NO_CUTOFF)
        codes = {}
        for m, sc in (("new", new), ("old", old)):
            codes[m] = sc.decide(sc.predict_proba(d.X), d.X)
        y = d.y_eventual == 1
        nov = y & (d.fraud_type == novel_type)
        c["pos"] += int(y.sum())
        c["neg"] += int((~y).sum())
        c["novel_pos"] += int(nov.sum())
        for lv, mask, level in (("review", y, "review"), ("decline", y, "decline"),
                                ("novel_review", nov, "review")):  # fmt: skip
            a, b = _flags(codes["old"], level)[mask], _flags(codes["new"], level)[mask]
            disc[lv]["only_old"] += int((a & ~b).sum())
            disc[lv]["only_new"] += int((b & ~a).sum())
        for m in ("new", "old"):
            for level in ("review", "decline"):
                fp[m][level] += int(_flags(codes[m], level)[~y].sum())
    out: dict[str, Any] = {"days": [start, end], **c, "paired": {}}
    for lv, dd in disc.items():
        p = mcnemar(dd["only_old"], dd["only_new"])
        fewer, more = dd["only_new"] < dd["only_old"], dd["only_new"] > dd["only_old"]
        out["paired"][lv] = {**dd, "p": round(p, 6), "significantly_fewer": p < ALPHA and fewer,
                             "significantly_more": p < ALPHA and more}  # fmt: skip
    out["fpr"] = {m: {lv: round(v / c["neg"], 6) if c["neg"] else None for lv, v in fp[m].items()}
                  for m in fp}  # fmt: skip
    return out


def harmful(outcome: dict[str, Any], budgets: dict[str, float]) -> list[str]:
    """ADR-0030 A2 (1)-(3): the reasons a promotion counts as harmful, empty if none."""
    why = [
        f"{lv} catches significantly fewer positives"
        for lv in ("review", "decline")
        if outcome["paired"][lv]["significantly_fewer"]
    ]
    for lv, budget in budgets.items():
        fpr = outcome["fpr"]["new"][lv]
        if fpr is not None and fpr > FPR_TOLERANCE * budget:
            why.append(f"{lv} FPR {fpr:.6f} > {FPR_TOLERANCE} x {budget}")
    return why


# --------------------------------------------------------------------------- faults
def inject_faults(
    features_dir: Path, base_reg: Registry, base_id: str, run_dir: Path, plan: ValidationPlan
) -> list[dict[str, Any]]:
    """ADR-0027's faults on the candidate's control bootstrap champion, both guards."""
    exp = plan.base
    base = base_reg.load(base_id)
    rates = card_flag_rates(base_reg.get(base_id).card)
    if rates is None:
        raise ValueError("the base champion's card has no validation flag rates")
    X = _rows(features_dir, exp.fault_day, exp.bake_days)
    out = []
    for kind, arg in exp.faults:
        bad = permuted(base, seed=int(arg)) if kind == "permuted" else scaled_thresholds(base, arg)
        reg = Registry(run_dir / f"fault-{kind}-{arg:g}")
        good = reg.register(base, {"model": "base", "role": "champion"})
        reg.promote(good.bundle_id, Stage.CHAMPION, reason="fault injection: base")
        b = reg.register(bad, {"model": f"fault:{kind}:{arg:g}", "role": "champion"})
        reg.promote(b.bundle_id, Stage.CHAMPION, reason=f"fault injection: {kind} {arg:g}")
        v2 = anchored_check(bad, base, X, {"new": rates, "ref": rates},
                            cfg=exp.controller.guardrails, acfg=plan.anchored)  # fmt: skip
        v1 = paired_check(bad, base, X, exp.controller.guardrails)
        rec: dict[str, Any] = {"fault": kind, "arg": arg, "v2": v2.to_dict(), "v1": v1.to_dict()}
        if v2.status == "breach":
            restored = reg.rollback(reason=f"bake: {v2.reason}", expected_champion=b.bundle_id,
                                    check_expected=True)  # fmt: skip
            rec["rolled_back_to_base"] = restored == good.bundle_id
        out.append(rec)
        log.info("fault_injected", fault=kind, arg=arg, v2=v2.status, v1=v1.status)
    return out


# --------------------------------------------------------------------------- criteria
def criteria(report: dict[str, Any], plan: ValidationPlan) -> dict[str, Any]:
    cand = plan.candidate
    drift = report["arms"]["drift"][cand]
    static_boot = drift["strategies"]["static"]["decisions"][0]["champion_after"]
    last = plan.base.week_starts[-1]
    a1 = drift["a1"]
    a1["passed"] = bool(
        a1["serving"] is not None
        and a1["serving"] != static_boot
        and a1["outcome"]["paired"]["novel_review"]["significantly_more"]
    )
    a1["week"] = [last, last + 7]
    proms = [
        {"arm": arm, "strategy": s, **p}
        for arm in ("control", "drift")
        for s, res in report["arms"][arm][cand]["strategies"].items()
        for p in res["promotions"]
    ]
    a2_bad = [p for p in proms if not p["rolled_back"] and p["harmful"]]
    a3_bad = [p for p in proms if p["rolled_back"] and not p["harmful"]]
    faults = {(f["fault"], f["arg"]): f for f in report["faults"]}
    a4 = {
        f"{k}:{a:g}": bool(
            faults[(k, a)]["v2"]["status"] == "breach" and faults[(k, a)].get("rolled_back_to_base")
        )
        for k, a in plan.a4_required
    }
    out = {
        "A1_recovery": a1,
        "A2_no_harmful_promotion": {"promotions": len(proms), "harmful_kept": a2_bad,
                                    "passed": not a2_bad},
        "A3_no_false_rollback": {"rollbacks": sum(p["rolled_back"] for p in proms),
                                 "false": a3_bad, "passed": not a3_bad},
        "A4_under_flagging_caught": {"required": a4, "passed": all(a4.values())},
    }  # fmt: skip
    ok = all(v["passed"] for v in out.values())
    out["adopt"] = ok
    out["decision"] = (
        "adopt: POLICY = v4 and guard v2 by default (ADR-0030)"
        if ok
        else "keep v3 and guard v1 as defaults; v4 stays available, not default (ADR-0030)"
    )
    return out


# --------------------------------------------------------------------------- the run
def run(
    plan: ValidationPlan, data_root: Path, run_dir: Path, out_dir: Path, ledger: Path
) -> dict[str, Any]:
    t0 = time.perf_counter()
    report: dict[str, Any] = {
        "adr": "0030",
        "riskpulse_version": __version__,
        "policies": {n: policy_version(POLICIES[m]) for n, m, _ in plan.configs},
        "arms": {},
    }
    feats_of: dict[str, Path] = {}
    for arm, cfg_path in plan.base.arms:
        feats = ensure_dataset(Path(cfg_path), data_root)
        feats_of[arm] = feats
        fp = load_features_manifest(feats)["dataset_fingerprint"]
        # Burn the seed before any of its labels is read (ADR-0030).
        record_evaluation(
            ledger, dataset_fingerprint=fp,
            window=f"eval_days=[{plan.base.bootstrap_day}, {plan.end_day}]", bundles={},
            decision=None, policy=POLICIES[4],
            note=f"ADR-0030 independent validation of policy v4, {arm} arm (seed 20261214): "
                 "pre-registered; read by this run only; decides v4 adoption by A1-A4.",
        )  # fmt: skip
        report["arms"][arm] = {"features": str(feats), "dataset_fingerprint": fp}
        for name, major, v2 in plan.configs:
            exp = plan.experiment(major)
            cache: TrainCache = {}
            evals: dict[tuple[str, int], dict[str, Any]] = {}
            res: dict[str, Any] = {"strategies": {}}
            for s in exp.strategies:
                t = time.perf_counter()
                root = run_dir / arm / name / s / "registry"
                r = run_strategy(feats, root, s, exp, guard_v2=plan.anchored if v2 else None,
                                 cache=cache, evals=evals)  # fmt: skip
                r["seconds"] = round(time.perf_counter() - t, 1)
                res["strategies"][s] = r
                log.info("v4_validation_strategy", arm=arm, config=name, strategy=s,
                         seconds=r["seconds"])  # fmt: skip
            _outcomes(res, feats, run_dir / arm / name, exp, plan)
            res["bootstrap"] = {s: r["decisions"][0]["champion_after"]
                                for s, r in res["strategies"].items()}  # fmt: skip
            res["a1"] = _a1(res, feats, run_dir / arm / name, exp)
            report["arms"][arm][name] = res
    cand_boot = report["arms"]["control"][plan.candidate]["bootstrap"]["static"]
    report["faults"] = (
        inject_faults(
            feats_of["control"],
            Registry(run_dir / "control" / plan.candidate / "static" / "registry"),
            cand_boot, run_dir / "faults", plan,
        )
        if cand_boot
        else []
    )  # fmt: skip
    report["criteria"] = criteria(report, plan)
    report["host"] = {"platform": platform.platform(), "machine": platform.machine()}
    report["wall_seconds"] = round(time.perf_counter() - t0, 1)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "results.json").write_text(json.dumps(report, indent=2, default=float) + "\n")
    (out_dir / "REPORT.md").write_text(render(report), "utf-8")
    return report


def _budgets(exp: ExperimentPlan) -> dict[str, float]:
    p = POLICIES[exp.controller.policy_major]
    return {"review": p.review_fpr, "decline": p.primary_fpr}


def _outcomes(
    res: dict[str, Any], feats: Path, root: Path, exp: ExperimentPlan, plan: ValidationPlan
) -> None:
    """A2/A3: every non-bootstrap promotion against what it replaced, to the arm's end."""
    for s, r in res["strategies"].items():
        reg = Registry(root / s / "registry")
        for p in r["promotions"]:
            new, old = reg.load(p["promoted"]), reg.load(p["replaced"])
            o = paired_outcome(new, old, feats, start=p["day"], end=plan.end_day,
                               novel_type=exp.novel_type)  # fmt: skip
            p["outcome"] = o
            p["harmful_reasons"] = harmful(o, _budgets(exp))
            p["harmful"] = bool(p["harmful_reasons"])


def _a1(res: dict[str, Any], feats: Path, root: Path, exp: ExperimentPlan) -> dict[str, Any]:
    """A1: scheduled's serving champion in the last week against the bootstrap champion."""
    last = exp.week_starts[-1]
    sched = res["strategies"]["scheduled"]
    serving = next((w["champion"] for w in sched["weeks"] if w["start"] == last), None)
    boot = res["strategies"]["static"]["decisions"][0]["champion_after"]
    out: dict[str, Any] = {"serving": serving, "bootstrap": boot, "outcome": None}
    if serving and boot:
        new = Registry(root / "scheduled" / "registry").load(serving)
        old = Registry(root / "static" / "registry").load(boot)
        out["outcome"] = paired_outcome(new, old, feats, start=last, end=last + 7,
                                        novel_type=exp.novel_type)  # fmt: skip
    return out


# --------------------------------------------------------------------------- report
def _yn(b: bool) -> str:
    return "**holds**" if b else "**fails**"


def render(r: dict[str, Any]) -> str:
    c = r["criteria"]
    lines = [
        "# ADR-0030: independent validation of policy v4 and guard v2",
        "",
        f"Generated by `riskpulse experiment v4-validation` (riskpulse {r['riskpulse_version']}),"
        f" {r['wall_seconds']:.0f} s on `{r['host']['platform']}`. Policies: "
        + ", ".join(f"{k} `{v}`" for k, v in r["policies"].items())
        + ". Data: seed 20261214, never used before. Every comparison is on eventual labels.",
        "",
        f"## Decision: {c['decision']}",
        "",
        "| criterion | result |",
        "|---|---|",
    ]
    a1 = c["A1_recovery"]
    nov = a1["outcome"]["paired"]["novel_review"] if a1["outcome"] else None
    a1_txt = (
        f"serving `{a1['serving']}` vs bootstrap `{a1['bootstrap']}`: mimicry caught only by "
        f"serving {nov['only_new']}, only by bootstrap {nov['only_old']}, p = {nov['p']}"
        if nov
        else "no serving champion"
    )
    lines += [
        f"| A1 recovery (drift, scheduled, week {a1['week'][0]}-{a1['week'][1] - 1}) | "
        f"{_yn(a1['passed'])}: {a1_txt} |",
        f"| A2 no harmful promotion | {_yn(c['A2_no_harmful_promotion']['passed'])}: "
        f"{c['A2_no_harmful_promotion']['promotions']} promotions, "
        f"{len(c['A2_no_harmful_promotion']['harmful_kept'])} harmful and kept |",
        f"| A3 no false rollback | {_yn(c['A3_no_false_rollback']['passed'])}: "
        f"{c['A3_no_false_rollback']['rollbacks']} rollbacks, "
        f"{len(c['A3_no_false_rollback']['false'])} false |",
        f"| A4 faults caught by guard v2 | {_yn(c['A4_under_flagging_caught']['passed'])}: "
        + ", ".join(f"{k} {'caught' if v else 'missed'}"
                    for k, v in c["A4_under_flagging_caught"]["required"].items())
        + " |",
        "",
    ]  # fmt: skip
    for arm, a in r["arms"].items():
        lines += [f"## Arm `{arm}`", "", f"Dataset `{a['dataset_fingerprint'][:16]}`.", ""]
        for name in r["policies"]:
            res = a[name]
            lines += [f"### {name}", "", "| strategy | decisions → outcome | promotions "
                      "(day: bake, harmful?) |", "|---|---|---|"]  # fmt: skip
            for s, sr in res["strategies"].items():
                outs = ", ".join(f"{d['day']}:{d['outcome']}" for d in sr["decisions"])
                pr = (
                    "; ".join(
                        f"{p['day']}: {p['bake']['status'] if p['bake'] else 'no bake'}"
                        f"{' (rolled back)' if p['rolled_back'] else ''}, "
                        f"{'harmful: ' + ', '.join(p['harmful_reasons']) if p['harmful'] else 'not harmful'}"  # noqa: E501
                        for p in sr["promotions"]
                    )
                    or "none"
                )
                lines.append(f"| {s} | {outs} | {pr} |")
            lines += ["", "| week | " + " | ".join(res["strategies"]) + " |",
                      "|---|" + "---|" * len(res["strategies"])]  # fmt: skip
            weeks = sorted({w["start"] for sr in res["strategies"].values() for w in sr["weeks"]})
            for wk in weeks:
                cells = []
                for sr in res["strategies"].values():
                    w = next((x for x in sr["weeks"] if x["start"] == wk), None)
                    if w is None:
                        cells.append("-")
                        continue
                    rr = w["eventual"]["review_recall"]["rate"]
                    nv = w["novel_type"]["review_recall"]["rate"]
                    extra = f", mimicry {nv:.3f}" if nv is not None else ""
                    cells.append(f"review recall {rr:.3f}{extra}")
                lines.append(f"| {wk} | " + " | ".join(cells) + " |")
            lines.append("")
    lines += ["## Fault injection (control arm, candidate bootstrap champion)", "",
              "| fault | guard v2 | guard v1 |", "|---|---|---|"]  # fmt: skip
    for f in r["faults"]:
        lines.append(
            f"| {f['fault']} {f['arg']:g} | {f['v2']['status']} at {f['v2']['rows']} rows | "
            f"{f['v1']['status']} at {f['v1']['rows']} rows |"
        )
    return "\n".join(lines) + "\n"
