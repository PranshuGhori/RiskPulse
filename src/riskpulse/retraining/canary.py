"""Paired canary: a model's decisions against a reference model's on the same rows (ADR-0026).

The guardrail behind automatic rollback, the controller's pre-promotion shadow check and
the drift experiment's fault injection. It needs no labels: both models score the same
transactions, and the check is that their review and decline flag rates agree within a
wide band.

The band is for gross faults (a wrong bundle, permuted features, broken thresholds or
engine), not for small quality differences. Those are G1-G7's job, before promotion. A
reference rather than a fixed profile is used because both models see the same traffic:
benign drift that moves one moves the other, so it does not look like a fault.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
from numpy.typing import NDArray

from riskpulse.ml.decision import DECLINE, REVIEW

LEVELS = ("review", "decline")


@dataclass(frozen=True, slots=True)
class GuardrailConfig:
    """Fixed by ADR-0026 before the drift experiment; not tuned on its results."""

    min_rows: int = 50_000  # no verdict on fewer paired rows
    check_every: int = 10_000  # rows between evaluations once min_rows is reached
    bake_rows: int = 200_000  # a bake passes after this many rows without a breach
    ratio_low: float = 0.5
    ratio_high: float = 2.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class Verdict:
    status: str  # insufficient | ok | breach | passed
    rows: int
    ratios: dict[str, float] = field(default_factory=dict)
    flags: dict[str, dict[str, int]] = field(default_factory=dict)
    reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def flags_of(codes: NDArray[Any]) -> dict[str, NDArray[np.bool_]]:
    return {"review": np.asarray(codes >= REVIEW), "decline": np.asarray(codes == DECLINE)}


class PairedCanary:
    """Running flag counts of a serving model (``new``) and a reference (``ref``)."""

    def __init__(self, cfg: GuardrailConfig | None = None) -> None:
        self.cfg = cfg or GuardrailConfig()
        self.rows = 0
        self.nonfinite = 0
        self.flags = {lv: {"new": 0, "ref": 0} for lv in LEVELS}
        self._next_check = self.cfg.min_rows
        self.verdict = Verdict("insufficient", 0)

    def ratio(self, level: str) -> float:
        f = self.flags[level]
        return (f["new"] + 0.5) / (f["ref"] + 0.5)  # continuity: defined when ref has none

    def add(
        self, new_codes: NDArray[Any], ref_codes: NDArray[Any], new_scores: NDArray[Any]
    ) -> Verdict:
        """Add paired rows; returns the verdict, which only changes at check points."""
        if self.verdict.status in ("breach", "passed"):
            return self.verdict
        n = len(new_codes)
        if len(ref_codes) != n or len(new_scores) != n:
            raise ValueError("paired arrays differ in length")
        self.rows += n
        self.nonfinite += int((~np.isfinite(new_scores)).sum())
        fn, fr = flags_of(new_codes), flags_of(ref_codes)
        for lv in LEVELS:
            self.flags[lv]["new"] += int(fn[lv].sum())
            self.flags[lv]["ref"] += int(fr[lv].sum())
        if self.nonfinite:
            self.verdict = self._v("breach", f"{self.nonfinite} non-finite scores")
        elif self.rows >= self._next_check:
            self._next_check = self.rows + self.cfg.check_every
            self.verdict = self._evaluate()
        return self.verdict

    def finish(self) -> Verdict:
        """The verdict on everything added so far (an end-of-replay check point)."""
        if self.verdict.status not in ("breach", "passed") and self.rows >= self.cfg.min_rows:
            self.verdict = self._evaluate()
        return self.verdict

    def _evaluate(self) -> Verdict:
        c = self.cfg
        out = [
            f"{lv} flag-rate ratio {self.ratio(lv):.3f} outside [{c.ratio_low}, {c.ratio_high}]"
            for lv in LEVELS
            if not c.ratio_low <= self.ratio(lv) <= c.ratio_high
        ]
        if out:
            return self._v("breach", "; ".join(out))
        if self.rows >= c.bake_rows:
            return self._v("passed", f"{self.rows} rows within the band")
        return self._v("ok")

    def _v(self, status: str, reason: str = "") -> Verdict:
        return Verdict(
            status,
            self.rows,
            {lv: round(self.ratio(lv), 4) for lv in LEVELS},
            {lv: dict(v) for lv, v in self.flags.items()},
            reason,
        )


def paired_check(
    new: Any,
    ref: Any,
    X: NDArray[np.float32],
    cfg: GuardrailConfig | None = None,
    chunk: int = 10_000,
) -> Verdict:
    """Replay ``X`` (in stream order) through both models; the first breach ends it."""
    canary = PairedCanary(cfg)
    for i in range(0, len(X), chunk):
        x = X[i : i + chunk]
        p_new = new.predict_proba(x)
        v = canary.add(new.decide(p_new, x), ref.decide(ref.predict_proba(x), x), p_new)
        if v.status in ("breach", "passed"):
            return v
    return canary.finish()
