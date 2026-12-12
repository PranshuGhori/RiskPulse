"""Pre-registered model promotion policy (ADR-0015).

The policy is data: :data:`POLICY` holds every constant, and :data:`POLICY_VERSION` is its
content hash. Every decision record carries that version, so a report can be checked against
the policy it claims to follow.

Selection uses validation data only. Test data never enters this module.
"""

from __future__ import annotations

import hashlib
import json
import platform
import time
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray
from threadpoolctl import threadpool_limits

from riskpulse.features.spec import FEATURE_SPEC_VERSION
from riskpulse.ml.calibration import Calibrator
from riskpulse.ml.decision import DECLINE as DECLINE_CODE
from riskpulse.ml.decision import REVIEW as REVIEW_CODE
from riskpulse.ml.metrics import SortedScores, _from_curves
from riskpulse.observability.logging import get_logger

log = get_logger(__name__)


@dataclass(frozen=True, slots=True)
class PromotionPolicy:
    primary_fpr: float = 0.001  # decline operating point
    review_fpr: float = 0.01
    n_boot: int = 500
    seed: int = 20261211
    one_sided_alpha: float = 0.05
    min_improvement: float = 0.01  # G1, absolute recall
    review_noninferiority: float = -0.02  # G2
    pr_auc_noninferiority: float = -0.02  # G3
    log_loss_ratio_max: float = 1.05  # G4
    # Fixed cost order (fastest batch inference first, Phase 2 benchmark); ties go to the
    # earliest. Phase 4 models are appended at the end, as ADR-0015 fixed (ADR-0018 §4).
    eligible: tuple[str, ...] = ("logreg", "hgb", "random_forest", "mlp", "ensemble")
    degraded_eligible: tuple[str, ...] = ("hgb_t0",)
    serving_batch_rows: int = 256
    serving_p95_ms: float = 20.0
    serving_reps: int = 100
    # Major version: 1 = ADR-0015; 2 = ADR-0018 (Phase 4 families appended; gates unchanged);
    # 3 = ADR-0020 (G6 single-transaction latency, G7 threshold stability). Not hashed.
    major: int = 2
    # ADR-0020. None means the gate is absent (v2); None fields are not hashed, so v2 keeps
    # the version string its records carry.
    single_row_warmup: int | None = None
    single_row_calls: int | None = None
    single_row_p50_ms: float | None = None  # G6
    single_row_p99_ms: float | None = None  # G6
    stability_gap_days: int | None = None  # G7: S starts this long after validation ends
    stability_days: int | None = None  # G7: length of S
    stability_maturity_days: int | None = None  # G7: S ends at least this long before cutoff
    stability_fpr_ratio_max: float | None = None  # G7: realised FPR / budget
    stability_min_legit_rows: int | None = None  # G7: fewer rows = not evaluable = fail
    # ADR-0028 (v4, proposed). None = absent, not hashed, so v2/v3 keep their versions.
    improvement_levels: tuple[str, ...] | None = None  # G1 passes at any of these levels
    improvement_alpha: float | None = None  # per level, one-sided (Bonferroni split)
    decline_noninferiority: float | None = None  # G2b
    threshold_placement: str | None = None  # "max_margin" (V4-3); None = the v1-v3 rule
    robustness_rel_tol: float | None = None  # G8: |p/t - 1| <= tol counts as "at" t
    robustness_max_share: float | None = None  # G8: share of validation rows allowed at t

    @property
    def has_v3_gates(self) -> bool:
        return self.single_row_p99_ms is not None and self.stability_fpr_ratio_max is not None

    @property
    def has_v4_gates(self) -> bool:
        return self.improvement_levels is not None and self.robustness_rel_tol is not None


def _policy_hash(p: PromotionPolicy) -> str:
    fields = {k: v for k, v in asdict(p).items() if k != "major" and v is not None}
    payload = json.dumps(fields, sort_keys=True, default=str)
    return hashlib.sha256(payload.encode()).hexdigest()[:10]


def policy_version(p: PromotionPolicy) -> str:
    return f"{p.major}-{_policy_hash(p)}"


POLICY_V2 = PromotionPolicy()
POLICY_V3 = PromotionPolicy(
    major=3,
    single_row_warmup=200,
    single_row_calls=3000,
    single_row_p50_ms=0.5,
    single_row_p99_ms=2.0,
    stability_gap_days=7,
    stability_days=7,
    stability_maturity_days=7,
    stability_fpr_ratio_max=1.25,
    stability_min_legit_rows=100_000,
)
# ADR-0028: PROPOSED, not the default. v3 plus review-level improvement (Bonferroni),
# decline non-inferiority, tie-robust thresholds and G8. Accepting it is the owner's call.
POLICY_V4 = replace(
    POLICY_V3,
    major=4,
    improvement_levels=("decline", "review"),
    improvement_alpha=0.025,
    decline_noninferiority=-0.02,
    threshold_placement="max_margin",
    robustness_rel_tol=1e-6,
    robustness_max_share=1e-4,
)
POLICIES: dict[int, PromotionPolicy] = {2: POLICY_V2, 3: POLICY_V3, 4: POLICY_V4}
POLICY = POLICY_V3  # new runs; v2 reproduces the Phase 4 records (`--policy 2`)
POLICY_MAJOR = POLICY.major
POLICY_VERSION = policy_version(POLICY)

PRIMARY = "recall_at_fpr_0.001"
REVIEW = "recall_at_fpr_0.01"
METRICS = (PRIMARY, REVIEW, "pr_auc")


# ---------------------------------------------------------------------------- statistics
def temporal_halves(time_key: NDArray[Any]) -> tuple[NDArray[np.intp], NDArray[np.intp]]:
    """Row indices of the earlier and the later half of a window, by event time."""
    order = np.argsort(np.asarray(time_key), kind="mergesort")
    half = len(order) // 2
    return order[:half], order[half:]


def crossfit_calibrated(
    scores: NDArray[Any], y: NDArray[Any], time_key: NDArray[Any], method: str
) -> NDArray[np.float64]:
    """Out-of-fold calibrated scores: 2 temporal folds, each predicted by the other's fit.

    These are the deployed function's scores, out of sample for the calibrator (ADR-0012).
    """
    s = np.asarray(scores, dtype=np.float64)
    yv = np.asarray(y).astype(np.int8)
    a, b = temporal_halves(time_key)
    order = np.r_[a, b]
    out = np.empty_like(s)
    for fold, pred_idx in ((a, b), (b, a)):
        fit_idx = fold
        if yv[fold].min(initial=1) == yv[fold].max(initial=0):
            # Tiny windows only: no out-of-fold fit is possible, so fall back to in-sample
            # and say so. With real validation windows this never triggers.
            log.warning("crossfit_fold_single_class", fallback="in-sample calibrator")
            fit_idx = order
        cal = Calibrator(method).fit(s[fit_idx], yv[fit_idx])  # type: ignore[arg-type]
        out[pred_idx] = cal.predict(s[pred_idx])
    return out


@dataclass
class PairedBootstrap:
    """Point estimates and replicate values of each metric, for each candidate."""

    point: dict[str, dict[str, float]]
    reps: dict[str, dict[str, NDArray[np.float64]]]

    def delta(
        self, a: str, b: str, metric: str, alpha: float | None = None
    ) -> tuple[float, float, float]:
        """(point Δ, alpha quantile, 1-alpha quantile) of metric(a) - metric(b).

        ``alpha`` defaults to the policies' one-sided 0.05 (5th and 95th percentiles).
        """
        q = POLICY.one_sided_alpha if alpha is None else alpha
        d = self.reps[a][metric] - self.reps[b][metric]
        d = d[~np.isnan(d)]
        lo, hi = np.quantile(d, [q, 1 - q])
        return self.point[a][metric] - self.point[b][metric], float(lo), float(hi)


def paired_bootstrap(
    y: NDArray[Any],
    scores: Mapping[str, NDArray[Any]],
    clusters: NDArray[Any],
    *,
    n_boot: int = POLICY.n_boot,
    seed: int = POLICY.seed,
) -> PairedBootstrap:
    """Card-cluster Poisson bootstrap with the *same* weights for every candidate."""
    codes = np.unique(np.asarray(clusters), return_inverse=True)[1]
    n_clusters = int(codes.max()) + 1 if len(codes) else 0
    yf = np.asarray(y, dtype=np.float64)
    prepared = {}
    point: dict[str, dict[str, float]] = {}
    for name, s in scores.items():
        ss = SortedScores.build(np.asarray(s, dtype=np.float64))
        ys = yf[ss.order]
        tp = np.cumsum(ys)[ss.thresholds_idx]
        fp = np.cumsum(1.0 - ys)[ss.thresholds_idx]
        point[name] = {m: _from_curves(tp, fp)[m] for m in METRICS}
        prepared[name] = (ys, codes[ss.order], ss.thresholds_idx)
    reps: dict[str, dict[str, list[float]]] = {n: {m: [] for m in METRICS} for n in scores}
    rng = np.random.default_rng(seed)
    for _ in range(n_boot):
        w_cluster = rng.poisson(1.0, n_clusters).astype(np.float64)
        for name, (ys, codes_sorted, idx) in prepared.items():
            ws = w_cluster[codes_sorted]
            vals = _from_curves(np.cumsum(ys * ws)[idx], np.cumsum((1.0 - ys) * ws)[idx])
            for m in METRICS:
                reps[name][m].append(vals[m])
    return PairedBootstrap(
        point, {n: {m: np.asarray(v) for m, v in d.items()} for n, d in reps.items()}
    )


# ---------------------------------------------------------------------------- serving gate
def serving_check(scorer: Any, X: NDArray[Any], policy: PromotionPolicy = POLICY) -> dict[str, Any]:
    """p95 latency of one ``serving_batch_rows`` batch with a single inference thread.

    p95 rather than p99: with 100 repetitions, p99 is the second-worst call, which on a
    shared development host measures page faults rather than the model.
    """
    rows = np.ascontiguousarray(X[: policy.serving_batch_rows])
    times = []
    with threadpool_limits(1):
        for _ in range(5):
            scorer.predict_proba(rows)
        for _ in range(policy.serving_reps):
            t0 = time.perf_counter_ns()
            scorer.predict_proba(rows)
            times.append((time.perf_counter_ns() - t0) / 1e6)
    p95 = float(np.percentile(times, 95))
    spec = getattr(scorer, "feature_spec_version", FEATURE_SPEC_VERSION)
    return {
        "batch_rows": len(rows),
        "p50_ms": round(float(np.percentile(times, 50)), 3),
        "p95_ms": round(p95, 3),
        "max_ms": round(float(np.max(times)), 3),
        "spec_ok": spec == FEATURE_SPEC_VERSION,
        "passed": p95 <= policy.serving_p95_ms and spec == FEATURE_SPEC_VERSION,
    }


def single_row_check(
    scorer: Any, X: NDArray[Any], policy: PromotionPolicy = POLICY
) -> dict[str, Any]:
    """G6 (ADR-0020 §1): one-transaction ``decide(predict_proba(x), x)`` on the serving engine."""
    from riskpulse.ml.native import select_engine  # noqa: PLC0415 -- avoids an import cycle

    if policy.single_row_calls is None or policy.single_row_warmup is None:
        raise ValueError("policy has no single-row gate")
    served, engine = select_engine(scorer, "auto")
    rows = np.ascontiguousarray(X[: min(len(X), 4096)])
    n = len(rows)
    times = np.empty(policy.single_row_calls)
    with threadpool_limits(1):
        for i in range(policy.single_row_warmup):
            x = rows[i % n : i % n + 1]
            served.decide(served.predict_proba(x), x)
        for i in range(policy.single_row_calls):
            x = rows[i % n : i % n + 1]
            t0 = time.perf_counter_ns()
            served.decide(served.predict_proba(x), x)
            times[i] = (time.perf_counter_ns() - t0) / 1e6
    p50, p99 = float(np.percentile(times, 50)), float(np.percentile(times, 99))
    return {
        "engine": engine["engine"],
        "engine_reason": engine.get("reason"),
        "calls": int(policy.single_row_calls),
        "p50_ms": round(p50, 4),
        "p99_ms": round(p99, 4),
        "max_ms": round(float(times.max()), 4),
        "host": platform.platform(),
        "passed": p50 <= float(policy.single_row_p50_ms or 0.0)
        and p99 <= float(policy.single_row_p99_ms or 0.0),
    }


def stability_check(scorer: Any, S: Any, policy: PromotionPolicy = POLICY) -> dict[str, Any]:
    """G7 (ADR-0020 §2): the bundle's decision policy on the stability window ``S``.

    Realised FPR on as-of legitimate rows at the review (decision >= REVIEW) and decline
    (decision == DECLINE) operating points, against ``ratio_max`` times each budget.
    """
    if policy.stability_fpr_ratio_max is None or policy.stability_min_legit_rows is None:
        raise ValueError("policy has no stability gate")
    if S is None:
        return {"evaluable": False, "reason": "no stability window", "passed": False}
    legit = np.asarray(S.y_asof) == 0
    n_legit = int(legit.sum())
    if n_legit < policy.stability_min_legit_rows:
        return {
            "evaluable": False,
            "reason": f"{n_legit} legitimate rows < {policy.stability_min_legit_rows}",
            "passed": False,
        }
    codes = scorer.decide(scorer.predict_proba(S.X), S.X)
    review_fpr = float((codes[legit] >= REVIEW_CODE).mean())
    decline_fpr = float((codes[legit] == DECLINE_CODE).mean())
    ratio = policy.stability_fpr_ratio_max
    review_ratio = review_fpr / policy.review_fpr
    decline_ratio = decline_fpr / policy.primary_fpr
    truth_legit = np.asarray(S.y_true) == 0
    return {
        "evaluable": True,
        "rows": len(codes),
        "legit_rows_asof": n_legit,
        "review_fpr": round(review_fpr, 6),
        "review_ratio": round(review_ratio, 4),
        "decline_fpr": round(decline_fpr, 6),
        "decline_ratio": round(decline_ratio, 4),
        "ratio_max": ratio,
        "review_fpr_ground_truth": round(float((codes[truth_legit] >= REVIEW_CODE).mean()), 6),
        "passed": review_ratio <= ratio and decline_ratio <= ratio,
    }


def robustness_check(scorer: Any, va: Any, policy: PromotionPolicy) -> dict[str, Any]:
    """G8 (ADR-0028 V4-4): no threshold may sit on calibrated values that carry mass.

    For each threshold of the shipped decision policy, the share of validation rows whose
    calibrated probability is within a relative ``robustness_rel_tol`` of it. Such rows'
    decisions depend on numerics, not on risk (ADR-0019's contract lets engines differ there).
    """
    if policy.robustness_rel_tol is None or policy.robustness_max_share is None:
        raise ValueError("policy has no robustness gate")
    p = np.asarray(scorer.predict_proba(va.X), dtype=np.float64)
    out: dict[str, Any] = {"rel_tol": policy.robustness_rel_tol}
    worst = 0.0
    for level, t in (
        ("review", scorer.policy.review_threshold),
        ("decline", scorer.policy.decline_threshold),
    ):
        near = np.abs(p / t - 1.0) <= policy.robustness_rel_tol if t > 0 else p == t
        share = float(near.mean()) if len(p) else 0.0
        worst = max(worst, share)
        out[level] = {"threshold": t, "rows_at_threshold": int(near.sum()), "share": share}
    out["max_share"] = policy.robustness_max_share
    out["passed"] = worst <= policy.robustness_max_share
    return out


# ---------------------------------------------------------------------------- decisions
@dataclass
class Decision:
    kind: str  # "first_selection" | "challenge"
    selected: str | None
    reason: str
    details: dict[str, Any] = field(default_factory=dict)
    policy_version: str = POLICY_VERSION
    feature_spec_version: str = FEATURE_SPEC_VERSION
    decided_at: str = field(default_factory=lambda: datetime.now(UTC).isoformat())

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _rounded(t: tuple[float, float, float]) -> dict[str, float]:
    return {"delta": round(t[0], 5), "p05": round(t[1], 5), "p95": round(t[2], 5)}


def first_selection(
    boot: PairedBootstrap,
    serving: Mapping[str, Mapping[str, Any]],
    order: tuple[str, ...],
    *,
    policy: PromotionPolicy = POLICY,
) -> Decision:
    """ADR-0015 §4: cheapest candidate not significantly worse than the leader.

    ``serving[n]["passed"]`` is the feasibility condition: G5, and under v3 G6 and G7 too.
    """
    version = policy_version(policy)
    cands = [n for n in order if n in boot.point]
    if not cands:
        return Decision("first_selection", None, "no eligible candidates", policy_version=version)
    leader = max(cands, key=lambda n: boot.point[n][PRIMARY])
    rows = {}
    tied = []
    for n in cands:
        d = boot.delta(n, leader, PRIMARY)
        ok = d[2] >= 0.0 or n == leader
        rows[n] = {
            "primary": round(boot.point[n][PRIMARY], 5),
            "vs_leader": _rounded(d),
            "not_significantly_worse": ok,
            "serving": dict(serving.get(n, {})),
        }
        if ok and serving.get(n, {}).get("passed", False):
            tied.append(n)
    if not tied:
        # Same shape as a selection, so reports show every candidate's gates in the case
        # that needs them most: nothing was promotable.
        return Decision(
            "first_selection", None, "no candidate passed the serving gates",
            {"leader": leader, "candidates": rows}, policy_version=version,
        )  # fmt: skip
    pick = tied[0]  # ``cands`` follows the cost order
    reason = (
        f"leader by {PRIMARY} is {leader}; {len(tied)} candidate(s) not significantly worse; "
        f"cheapest in the fixed cost order is {pick}"
    )
    return Decision(
        "first_selection", pick, reason, {"leader": leader, "candidates": rows},
        policy_version=version,
    )  # fmt: skip


_LEVEL_METRIC = {"decline": PRIMARY, "review": REVIEW}


def _improvement(
    boot: PairedBootstrap,
    challenger: str,
    incumbent: str,
    g1: tuple[float, float, float],
    policy: PromotionPolicy,
) -> dict[str, Any]:
    """G1. v1-v3: decline level only, at the 5th percentile. v4 (ADR-0028 V4-1): any level in
    ``improvement_levels``, each at the Bonferroni-split ``improvement_alpha`` quantile."""
    if policy.improvement_levels is None:
        return {**_rounded(g1), "passed": g1[0] >= policy.min_improvement and g1[1] > 0.0}
    alpha = policy.improvement_alpha
    levels: dict[str, Any] = {}
    for lv in policy.improvement_levels:
        d = boot.delta(challenger, incumbent, _LEVEL_METRIC[lv], alpha)
        levels[lv] = {
            "delta": round(d[0], 5), "lower": round(d[1], 5), "upper": round(d[2], 5),
            "passed": d[0] >= policy.min_improvement and d[1] > 0.0,
        }  # fmt: skip
    routes = [lv for lv, v in levels.items() if v["passed"]]
    return {**_rounded(g1), "alpha_per_level": alpha, "levels": levels, "routes": routes,
            "passed": bool(routes)}  # fmt: skip


def challenge(
    boot: PairedBootstrap,
    challenger: str,
    incumbent: str,
    log_loss: Mapping[str, float],
    serving: Mapping[str, Any],
    *,
    policy: PromotionPolicy = POLICY,
    extra_gates: Mapping[str, Mapping[str, Any]] | None = None,
) -> Decision:
    """ADR-0015 §5: every gate must pass for the challenger to replace the incumbent.

    ``extra_gates`` carries G6 and G7 under policy v3 (ADR-0020), each with ``passed``.
    """
    g1 = boot.delta(challenger, incumbent, PRIMARY)
    g2 = boot.delta(challenger, incumbent, REVIEW)
    g3 = boot.delta(challenger, incumbent, "pr_auc")
    ratio = log_loss[challenger] / log_loss[incumbent]
    gates = {
        "G1_improvement": _improvement(boot, challenger, incumbent, g1, policy),
        "G2_review_noninferiority": {
            **_rounded(g2), "passed": g2[1] >= policy.review_noninferiority,
        },
        **(
            {"G2b_decline_noninferiority": {
                **_rounded(g1), "passed": g1[1] >= policy.decline_noninferiority,
            }}
            if policy.decline_noninferiority is not None
            else {}
        ),
        "G3_pr_auc_noninferiority": {
            **_rounded(g3), "passed": g3[1] >= policy.pr_auc_noninferiority,
        },
        "G4_calibration": {
            "log_loss_ratio": round(ratio, 4), "passed": ratio <= policy.log_loss_ratio_max,
        },
        "G5_serving": {**serving, "passed": bool(serving.get("passed", False))},
    }  # fmt: skip
    for name, gate in (extra_gates or {}).items():
        gates[name] = {**gate, "passed": bool(gate.get("passed", False))}
    version = policy_version(policy)
    failed = [g for g, v in gates.items() if not v["passed"]]
    if failed:
        return Decision(
            "challenge", incumbent, f"incumbent kept; failed {', '.join(failed)}", gates,
            policy_version=version,
        )  # fmt: skip
    return Decision("challenge", challenger, "all gates passed", gates, policy_version=version)


# ---------------------------------------------------------------------------- ledger
def record_evaluation(
    ledger: Path,
    *,
    dataset_fingerprint: str,
    window: str,
    bundles: Mapping[str, str],
    decision: Decision | None,
    note: str = "",
    policy: PromotionPolicy = POLICY,
) -> dict[str, Any]:
    """Append one test-set opening to the ledger and say whether the set was already burned."""
    key = f"{dataset_fingerprint}:{window}"
    burned_before = False
    if ledger.exists():
        for line in ledger.read_text().splitlines():
            if line.strip() and json.loads(line).get("set") == key:
                burned_before = True
                break
    entry = {
        "at": datetime.now(UTC).isoformat(),
        "set": key,
        "already_burned": burned_before,
        "bundles": dict(bundles),
        "policy_version": decision.policy_version if decision else policy_version(policy),
        "feature_spec_version": FEATURE_SPEC_VERSION,
        "decision": decision.selected if decision else None,
        "decided_at": decision.decided_at if decision else None,
        "note": note,
    }
    ledger.parent.mkdir(parents=True, exist_ok=True)
    with ledger.open("a") as fh:
        fh.write(json.dumps(entry, sort_keys=True) + "\n")
    return entry
