"""ADR-0028 counterfactual replay: what policy v4 and guard v2 would have done on ADR-0027.

EXPLORATORY, on burned data (both arms are recorded as opened in the evaluation ledger).
It cannot confirm v4; it shows what v4 would have done, and whether that did harm, on the
data that motivated it. The proposal was hashed before this script existed
(``reports/policy-v4/proposal-0028.sha256``). Nothing here changes a registry or a record.

For each arm and each scheduled decision day 98-154:

1. **v3, reproduced.** Candidates retrained with the controller's configuration, the
   decision recomputed and checked against the recorded gate values in the experiment's
   ``controller.jsonl``. Any difference aborts the run (provenance, as ADR-0025).
2. **v4, sequential.** Candidates retrained under v4 (tie-robust thresholds), judged against
   the v4 world's incumbent, which changes when v4 promotes. The v4 world starts from the
   day-91 bootstrap retrained under v4.
3. **Thresholds.** For each candidate: distinct validation calibrated values, G8 shares
   under both placements, attained validation FPR against budget, and the FPR one
   attainable step down.
4. **G7 uncertainty.** A 90 % card-cluster bootstrap interval of each candidate's decline
   and review ratios on the stability window (diagnostic only).
5. **Outcomes.** For each v4 promotion, the promoted model against the one it replaced,
   until the next decision and until day 161, on eventual labels and ground truth.
6. **Guard v2.** Every v3 HGB challenger baked against the bootstrap champion on the 3 days
   after its decision (as ``exp6b_posthoc_canary.py``), and the ADR-0027 faults, under both
   guard v1 and guard v2.

    uv run --extra ml python scripts/policy_v4_replay.py MODELS_RUN_DIR OUT_DIR
"""

from __future__ import annotations

import json
import sys
import time
import warnings
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

from riskpulse.features.backfill import load_features_manifest
from riskpulse.features.spec import FEATURE_SPEC_VERSION
from riskpulse.ml.data import load_split
from riskpulse.ml.decision import DECLINE, REVIEW
from riskpulse.ml.experiment import decide_promotion
from riskpulse.ml.promotion import POLICY_V3, POLICY_V4, robustness_check
from riskpulse.ml.registry import Registry
from riskpulse.ml.scorer import Scorer
from riskpulse.retraining.anchored import AnchoredConfig, anchored_check, card_flag_rates
from riskpulse.retraining.canary import paired_check
from riskpulse.retraining.controller import NO_CUTOFF, ControllerConfig, train_at
from riskpulse.retraining.drift_experiment import ExperimentPlan, _rows, evaluate_week
from riskpulse.retraining.faults import permuted, scaled_thresholds

warnings.filterwarnings("ignore", category=UserWarning)

DAYS = tuple(range(98, 155, 7))
END_DAY = 161
FAMILIES = ("logreg", "hgb")


class _Incumbent:
    """The three registry calls ``decide_promotion`` makes, over an in-memory incumbent."""

    class _Entry:
        def __init__(self) -> None:
            self.card = {"feature_spec_version": FEATURE_SPEC_VERSION}

    def __init__(self, scorer: Scorer) -> None:
        self.scorer = scorer

    def champion(self) -> str:
        return "incumbent"

    def get(self, _bid: str) -> _Entry:
        return self._Entry()

    def load(self, _bid: str) -> Scorer:
        return self.scorer


def _validation_rates(scorer: Scorer, va: Any) -> dict[str, float]:
    """A card's ``reference_profile.flag_rates``, as ``bundle_card`` computes them."""
    codes = scorer.decide(scorer.predict_proba(va.X), va.X)
    return {"review": float((codes >= REVIEW).mean()), "decline": float((codes == DECLINE).mean())}


def thresholds_report(scorer: Scorer, va: Any) -> dict[str, Any]:
    p = np.asarray(scorer.predict_proba(va.X), dtype=np.float64)
    legit = np.asarray(va.y_asof) == 0
    codes = scorer.decide(p, va.X)
    out: dict[str, Any] = {
        "calibration": scorer.calibrator.method,
        "distinct_values": len(np.unique(p)),
        "G8_under_v4_rule": robustness_check(scorer, va, POLICY_V4),
    }
    for level, t, flagged, budget in (
        ("review", scorer.policy.review_threshold, codes >= REVIEW, 0.01),
        ("decline", scorer.policy.decline_threshold, codes == DECLINE, 0.001),
    ):
        below = p[p <= t]
        step = float(below.max()) if len(below) else t  # the value the threshold sits on
        out[level] = {
            "threshold": t,
            "attained_fpr": round(float(flagged[legit].mean()), 6),
            "utilisation": round(float(flagged[legit].mean()) / budget, 4),
            "fpr_one_step_down": round(float((p[legit] >= step).mean()), 6),
            "share_of_rows_at_step": round(float((p == step).mean()), 6),
        }
    return out


def g7_interval(scorer: Scorer, stab: Any, n_boot: int = 200, seed: int = 0) -> dict[str, Any]:
    """90 % card-cluster bootstrap interval of the G7 ratios (diagnostic, not a gate)."""
    legit = np.asarray(stab.y_asof) == 0
    codes = scorer.decide(scorer.predict_proba(stab.X), stab.X)
    cards = np.unique(np.asarray(stab.card)[legit], return_inverse=True)[1]
    rv = (codes[legit] >= REVIEW).astype(np.float64)
    dv = (codes[legit] == DECLINE).astype(np.float64)
    n_c = int(cards.max()) + 1
    rng = np.random.default_rng(seed)
    reps = []
    for _ in range(n_boot):
        w = rng.poisson(1.0, n_c)[cards]
        tot = w.sum()
        reps.append(((rv * w).sum() / tot / 0.01, (dv * w).sum() / tot / 0.001))
    r = np.asarray(reps)
    return {
        "review_ratio": round(float(rv.mean() / 0.01), 4),
        "review_ratio_90": [round(float(x), 4) for x in np.quantile(r[:, 0], [0.05, 0.95])],
        "decline_ratio": round(float(dv.mean() / 0.001), 4),
        "decline_ratio_90": [round(float(x), 4) for x in np.quantile(r[:, 1], [0.05, 0.95])],
        "share_of_reps_decline_over_1_25": round(float((r[:, 1] > 1.25).mean()), 3),
    }


def _gate_values(decision: dict[str, Any]) -> dict[str, Any]:
    """The numbers the controller recorded, for the provenance comparison."""
    det = decision["champion"]["details"]
    sel = det.get("challenger_selection", {}).get("details", det)
    cands = {
        n: {
            "primary": c["primary"],
            "G7": {
                k: c["serving"].get("G7_threshold_stability", {}).get(k)
                for k in ("review_fpr", "decline_fpr")
            },
        }
        for n, c in sel.get("candidates", {}).items()
    }
    gates = {
        g: {k: v.get(k) for k in ("delta", "p05", "p95", "log_loss_ratio", "passed")}
        for g, v in det.items()
        if g.startswith(("G1", "G2", "G3", "G4"))
    }
    return {"reason": decision["champion"]["reason"], "candidates": cands, "gates": gates}


def _compare(
    scorer: Scorer, other: Scorer, feats: Path, *, start: int, end: int, novel: str
) -> list[dict[str, Any]]:
    weeks = []
    for s in range(start, end, 7):
        a = evaluate_week(scorer, feats, s, novel)
        b = evaluate_week(other, feats, s, novel)
        weeks.append({"start": s, "promoted": a, "replaced": b})
    return weeks


def replay_arm(arm: str, feats: Path, run_dir: Path, plan: ExperimentPlan) -> dict[str, Any]:
    cfg3 = ControllerConfig()
    cfg4 = replace(cfg3, policy_major=4)
    rec_path = run_dir / arm / "scheduled" / "registry" / "controller.jsonl"
    recorded = {
        r["as_of_day"]: r
        for r in (json.loads(x) for x in rec_path.read_text().splitlines())
        if r.get("decision")
    }
    reg3 = Registry(run_dir / arm / "scheduled" / "registry")
    boot3 = reg3.load(recorded[91]["champion_after"]).single_threaded()
    boot3_rates = card_flag_rates(reg3.get(recorded[91]["champion_after"]).card)
    t0 = time.perf_counter()
    s4, _, sp4, _ = train_at(feats, 91, cfg4)
    d4, _, rec4 = decide_promotion(s4, sp4, None, POLICY_V4)
    inc4 = s4[d4.selected].single_threaded() if d4.selected else None
    inc4_rates = _validation_rates(inc4, sp4["valid"]) if inc4 is not None else None
    inc4_day = 91
    out: dict[str, Any] = {
        "bootstrap_v4": {"selected": d4.selected, "reason": d4.reason,
                         "seconds": round(time.perf_counter() - t0, 1),
                         "thresholds": {n: thresholds_report(s4[n], sp4["valid"])
                                        for n in FAMILIES}},
        "decisions": [],
    }  # fmt: skip
    print(json.dumps({"arm": arm, "bootstrap_v4": d4.selected, "reason": d4.reason}), flush=True)
    for day in DAYS:
        t0 = time.perf_counter()
        s3, _, sp3, _ = train_at(feats, day, cfg3)
        _, _, rec3 = decide_promotion(s3, sp3, _Incumbent(boot3), POLICY_V3)
        mine, theirs = _gate_values(rec3), _gate_values(recorded[day]["decision"])
        if mine != theirs:
            raise RuntimeError(f"{arm} day {day}: v3 does not reproduce the record\n"
                               f"{json.dumps(mine)}\n{json.dumps(theirs)}")  # fmt: skip
        row: dict[str, Any] = {"day": day, "v3": {"reason": theirs["reason"],
                                                  "reproduced": True}}  # fmt: skip
        s4, _, sp4, _ = train_at(feats, day, cfg4)
        if inc4 is None:
            d4, _, rec4 = decide_promotion(s4, sp4, None, POLICY_V4)
        else:
            d4, _, rec4 = decide_promotion(s4, sp4, _Incumbent(inc4), POLICY_V4)
        det = rec4["champion"]["details"]
        row["v4"] = {"selected": d4.selected, "reason": d4.reason,
                     "incumbent_from_day": inc4_day,
                     "gates": {g: v for g, v in det.items() if g.startswith("G")},
                     "selection": det.get("challenger_selection", {}).get("reason")}  # fmt: skip
        row["thresholds"] = {
            "v3": {n: thresholds_report(s3[n], sp3["valid"]) for n in FAMILIES},
            "v4": {n: thresholds_report(s4[n], sp4["valid"]) for n in FAMILIES},
        }
        row["g7_interval_v3"] = {n: g7_interval(s3[n], sp3["stability"]) for n in FAMILIES}
        # Guard: the v3 HGB challenger against the bootstrap champion (ADR-0027 posthoc rows).
        rows_x = load_split(feats, "bake", (day, day + 3), NO_CUTOFF).X
        ch = s3["hgb"].single_threaded()
        anchors = {"new": _validation_rates(ch, sp3["valid"]), "ref": boot3_rates}
        row["guard"] = {
            "v1": paired_check(ch, boot3, rows_x, cfg3.guardrails).to_dict(),
            "v2": anchored_check(ch, boot3, rows_x, anchors, cfg=cfg3.guardrails,
                                 acfg=AnchoredConfig()).to_dict(),
            "anchors": anchors,
        }  # fmt: skip
        if d4.selected is not None:
            new = s4[d4.selected].single_threaded()
            row["v4"]["outcome"] = _compare(
                new,
                inc4 if inc4 is not None else boot3,
                feats,
                start=day,
                end=END_DAY,
                novel=plan.novel_type,
            )
            new_rates = _validation_rates(new, sp4["valid"])
            if inc4 is not None and inc4_rates is not None:
                a4 = {"new": new_rates, "ref": inc4_rates}  # each from its own validation
                row["v4"]["guard_on_promotion"] = {
                    "v1": paired_check(new, inc4, rows_x, cfg3.guardrails).to_dict(),
                    "v2": anchored_check(new, inc4, rows_x, a4, cfg=cfg3.guardrails,
                                         acfg=AnchoredConfig()).to_dict(),
                }  # fmt: skip
            inc4, inc4_rates, inc4_day = new, new_rates, day
        row["seconds"] = round(time.perf_counter() - t0, 1)
        out["decisions"].append(row)
        print(json.dumps({"arm": arm, "day": day, "v3": theirs["reason"][:60],
                          "v4": d4.selected, "v4_reason": d4.reason[:90],
                          "guard_v1": row["guard"]["v1"]["status"],
                          "guard_v2": row["guard"]["v2"]["status"],
                          "anchored": {k: v for k, v in row["guard"]["v2"]["ratios"].items()
                                       if k.endswith("anchored")},
                          "s": row["seconds"]}), flush=True)  # fmt: skip
    return out


def faults(feats: Path, run_dir: Path, plan: ExperimentPlan) -> list[dict[str, Any]]:
    """ADR-0027's faults, baked under guard v1 and v2. The fault is a post-judgement change,
    so the anchor of the faulty bundle is the base bundle's card (what was judged)."""
    reg = Registry(run_dir / "control" / "static" / "registry")
    cid = reg.champion()
    assert cid is not None  # noqa: S101
    base = reg.load(cid).single_threaded()
    rates = card_flag_rates(reg.get(cid).card)
    assert rates is not None  # noqa: S101
    rows_x = _rows(feats, plan.fault_day, plan.bake_days)
    cfg = plan.controller.guardrails
    out = []
    for kind, arg in plan.faults:
        bad = permuted(base, seed=int(arg)) if kind == "permuted" else scaled_thresholds(base, arg)
        v1 = paired_check(bad, base, rows_x, cfg).to_dict()
        v2 = anchored_check(bad, base, rows_x, {"new": rates, "ref": rates}, cfg=cfg).to_dict()
        out.append({"fault": kind, "arg": arg, "v1": v1, "v2": v2})
        print(json.dumps({"fault": kind, "arg": arg, "v1": v1["status"], "v1_rows": v1["rows"],
                          "v2": v2["status"], "v2_rows": v2["rows"], "reason": v2["reason"]}),
              flush=True)  # fmt: skip
    return out


def main(run_dir: Path, out_dir: Path) -> None:
    plan = ExperimentPlan()
    t0 = time.perf_counter()
    result: dict[str, Any] = {
        "kind": "exploratory counterfactual on burned data (ADR-0028); decides nothing",
        "policy_v3": POLICY_V3.__class__.__name__,
        "run_dir": str(run_dir),
        "faults": faults(Path("data/features/exp6b-control"), run_dir, plan),
        "arms": {},
    }
    for arm in ("control", "drift"):
        feats = Path(f"data/features/exp6b-{arm}")
        result["arms"][arm] = {
            "dataset_fingerprint": load_features_manifest(feats)["dataset_fingerprint"],
            **replay_arm(arm, feats, run_dir, plan),
        }
    result["wall_seconds"] = round(time.perf_counter() - t0, 1)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "replay.json").write_text(json.dumps(result, indent=1, default=str) + "\n")
    print(json.dumps({"done": str(out_dir / "replay.json"), "s": result["wall_seconds"]}))


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
