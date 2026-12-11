"""Pre-registered model promotion policy (ADR-0015).

The policy is data: :data:`POLICY` holds every constant, and :data:`POLICY_VERSION` is its
content hash. Every decision record carries that version, so a report can be checked against
the policy it claims to follow.

Selection uses validation data only. Test data never enters this module.
"""

from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray
from threadpoolctl import threadpool_limits

from riskpulse.features.spec import FEATURE_SPEC_VERSION
from riskpulse.ml.calibration import Calibrator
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


POLICY = PromotionPolicy()


def _policy_hash(p: PromotionPolicy) -> str:
    payload = json.dumps(asdict(p), sort_keys=True, default=str)
    return hashlib.sha256(payload.encode()).hexdigest()[:10]


# Major version: 1 = ADR-0015; 2 = ADR-0018 (Phase 4 families appended; gates unchanged).
POLICY_MAJOR = 2
POLICY_VERSION = f"{POLICY_MAJOR}-{_policy_hash(POLICY)}"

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

    def delta(self, a: str, b: str, metric: str) -> tuple[float, float, float]:
        """(point Δ, 5th percentile, 95th percentile) of metric(a) - metric(b)."""
        d = self.reps[a][metric] - self.reps[b][metric]
        d = d[~np.isnan(d)]
        lo, hi = np.quantile(d, [POLICY.one_sided_alpha, 1 - POLICY.one_sided_alpha])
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
) -> Decision:
    """ADR-0015 §4: cheapest candidate not significantly worse than the leader."""
    cands = [n for n in order if n in boot.point]
    if not cands:
        return Decision("first_selection", None, "no eligible candidates")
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
        return Decision("first_selection", None, "no candidate passed the serving gate", rows)
    pick = tied[0]  # ``cands`` follows the cost order
    reason = (
        f"leader by {PRIMARY} is {leader}; {len(tied)} candidate(s) not significantly worse; "
        f"cheapest in the fixed cost order is {pick}"
    )
    return Decision("first_selection", pick, reason, {"leader": leader, "candidates": rows})


def challenge(
    boot: PairedBootstrap,
    challenger: str,
    incumbent: str,
    log_loss: Mapping[str, float],
    serving: Mapping[str, Any],
    *,
    policy: PromotionPolicy = POLICY,
) -> Decision:
    """ADR-0015 §5: every gate must pass for the challenger to replace the incumbent."""
    g1 = boot.delta(challenger, incumbent, PRIMARY)
    g2 = boot.delta(challenger, incumbent, REVIEW)
    g3 = boot.delta(challenger, incumbent, "pr_auc")
    ratio = log_loss[challenger] / log_loss[incumbent]
    gates = {
        "G1_improvement": {
            **_rounded(g1),
            "passed": g1[0] >= policy.min_improvement and g1[1] > 0.0,
        },
        "G2_review_noninferiority": {
            **_rounded(g2), "passed": g2[1] >= policy.review_noninferiority,
        },
        "G3_pr_auc_noninferiority": {
            **_rounded(g3), "passed": g3[1] >= policy.pr_auc_noninferiority,
        },
        "G4_calibration": {
            "log_loss_ratio": round(ratio, 4), "passed": ratio <= policy.log_loss_ratio_max,
        },
        "G5_serving": {**serving, "passed": bool(serving.get("passed", False))},
    }  # fmt: skip
    failed = [g for g, v in gates.items() if not v["passed"]]
    if failed:
        return Decision(
            "challenge", incumbent, f"incumbent kept; failed {', '.join(failed)}", gates
        )
    return Decision("challenge", challenger, "all gates passed", gates)


# ---------------------------------------------------------------------------- ledger
def record_evaluation(
    ledger: Path,
    *,
    dataset_fingerprint: str,
    window: str,
    bundles: Mapping[str, str],
    decision: Decision | None,
    note: str = "",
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
        "policy_version": POLICY_VERSION,
        "feature_spec_version": FEATURE_SPEC_VERSION,
        "decision": decision.selected if decision else None,
        "decided_at": decision.decided_at if decision else None,
        "note": note,
    }
    ledger.parent.mkdir(parents=True, exist_ok=True)
    with ledger.open("a") as fh:
        fh.write(json.dumps(entry, sort_keys=True) + "\n")
    return entry
