"""Decision policy: two thresholds plus escalation-only rules (ADR-0018 §5).

* DECLINE when the calibrated score exceeds the decline threshold (FPR budget 0.1 %).
* REVIEW when the score exceeds the review threshold **or** an escalation rule fires.
* APPROVE otherwise.

Rules never decline and never lower a model decision. They spend part of the review budget
instead of adding to it: the review threshold is chosen jointly, so that on validation the
FPR of (score > threshold or a rule fires) stays within budget. A rule ships only if it does
not reduce validation recall at that budget (the criterion fixed in ADR-0018).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from riskpulse.features.spec import FEATURE_INDEX
from riskpulse.ml.metrics import max_margin_threshold, threshold_for_fpr

Array = NDArray[Any]

APPROVE, REVIEW, DECLINE = 0, 1, 2
DECLINE_FPR = 0.001
REVIEW_FPR = 0.01


@dataclass(frozen=True)
class EscalationRule:
    """Fires when ``feature > threshold`` (in the feature's own units)."""

    name: str
    feature: str
    threshold: float

    def hits(self, X: Array) -> NDArray[np.bool_]:
        col = np.asarray(X[:, FEATURE_INDEX[self.feature]], dtype=np.float64)
        out: NDArray[np.bool_] = col > self.threshold
        return out


# ARCHITECTURE §5: implied travel speed above 1,000 km/h (features store log1p(km/h)).
IMPOSSIBLE_TRAVEL = EscalationRule("impossible_travel", "log_speed_kmh", float(np.log1p(1000.0)))
ESCALATION_RULES: tuple[EscalationRule, ...] = (IMPOSSIBLE_TRAVEL,)


@dataclass(frozen=True)
class DecisionPolicy:
    decline_threshold: float
    review_threshold: float
    rules: tuple[EscalationRule, ...] = ()

    def rule_hits(self, X: Array) -> NDArray[np.bool_]:
        hit = np.zeros(len(X), dtype=bool)
        for r in self.rules:
            hit |= r.hits(X)
        return hit

    def decide(self, p: Array, X: Array | None = None) -> NDArray[np.int8]:
        """Decision codes for calibrated scores ``p``; ``X`` (full spec rows) enables rules."""
        pv = np.asarray(p, dtype=np.float64)
        review = pv > self.review_threshold
        if self.rules and X is not None:
            review |= self.rule_hits(X)
        out = np.where(pv > self.decline_threshold, DECLINE, np.where(review, REVIEW, APPROVE))
        return out.astype(np.int8)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _recall(y: Array, flagged: Array) -> float:
    pos = np.asarray(y) == 1
    return float(np.asarray(flagged)[pos].mean()) if pos.any() else float("nan")


def fit_policy(
    y: Array,
    p: Array,
    X: Array,
    rules: tuple[EscalationRule, ...] = ESCALATION_RULES,
    *,
    decline_fpr: float = DECLINE_FPR,
    review_fpr: float = REVIEW_FPR,
    placement: str | None = None,
) -> tuple[DecisionPolicy, dict[str, Any]]:
    """Fix thresholds (and decide whether rules ship) on validation data.

    ``placement="max_margin"`` (policy v4, ADR-0028 V4-3) moves each chosen threshold off
    the validation value it was picked from; validation decisions are unchanged (asserted).
    """
    chosen, report = _fit_policy(y, p, X, rules, decline_fpr=decline_fpr, review_fpr=review_fpr)
    if placement is None:
        return chosen, report
    if placement != "max_margin":
        raise ValueError(f"unknown threshold placement {placement!r}")
    pv = np.asarray(p, dtype=np.float64)
    placed = DecisionPolicy(
        max_margin_threshold(chosen.decline_threshold, pv),
        max_margin_threshold(chosen.review_threshold, pv),
        chosen.rules,
    )
    if not np.array_equal(placed.decide(pv, X), chosen.decide(pv, X)):
        raise AssertionError("max-margin placement changed a validation decision")
    report["placement"] = {
        "method": placement,
        "decline": [chosen.decline_threshold, placed.decline_threshold],
        "review": [chosen.review_threshold, placed.review_threshold],
    }
    return placed, report


def _fit_policy(
    y: Array,
    p: Array,
    X: Array,
    rules: tuple[EscalationRule, ...],
    *,
    decline_fpr: float,
    review_fpr: float,
) -> tuple[DecisionPolicy, dict[str, Any]]:
    """The v1-v3 threshold rule: thresholds are validation scores (ADR-0018 §5)."""
    yv = np.asarray(y)
    pv = np.asarray(p, dtype=np.float64)
    neg = yv == 0
    decline = threshold_for_fpr(yv, pv, decline_fpr)
    review_model = threshold_for_fpr(yv, pv, review_fpr)
    model_only = DecisionPolicy(decline, review_model)
    report: dict[str, Any] = {
        "model_only": {
            "review_threshold": review_model,
            "review_recall": round(_recall(yv, pv > review_model), 5),
        },
        "rules": {},
    }
    if not rules:
        report["enabled"] = False
        report["reason"] = "no rules configured"
        return model_only, report
    hits = DecisionPolicy(decline, review_model, rules).rule_hits(X)
    for r in rules:
        h = r.hits(X)
        report["rules"][r.name] = {
            "fires_on_negatives": round(float(h[neg].mean()), 6) if neg.any() else None,
            "fires_on_positives": round(_recall(yv, h), 5),
            "positives_missed_by_model_caught": int((h & ~(pv > review_model) & (yv == 1)).sum()),
        }
    rule_fpr = float(hits[neg].mean()) if neg.any() else 0.0
    if rule_fpr > review_fpr:
        report["enabled"] = False
        report["reason"] = f"rules alone exceed the review FPR budget ({rule_fpr:.4%})"
        return model_only, report
    review_joint = threshold_for_fpr(yv, np.where(hits, np.inf, pv), review_fpr)
    joint_recall = _recall(yv, (pv > review_joint) | hits)
    model_recall = _recall(yv, pv > review_model)
    enabled = joint_recall >= model_recall
    report["joint"] = {
        "review_threshold": review_joint,
        "review_recall": round(joint_recall, 5),
        "review_fpr": round(float(((pv > review_joint) | hits)[neg].mean()), 6),
    }
    report["enabled"] = bool(enabled)
    report["reason"] = (
        "joint recall at the review budget >= model-only recall"
        if enabled
        else "rules would lower recall at the review budget; shipped without rules"
    )
    if not enabled:
        return model_only, report
    return DecisionPolicy(decline, review_joint, rules), report
