"""Guard v2: the card-anchored ratio, alongside the paired band (ADR-0028 V4-5, proposed).

The paired canary (ADR-0026) compares the new champion's flag rate with the previous
champion's on the same rows. Legitimate retrains move that ratio by x0.72 to x1.30, mostly
because each model's thresholds were fitted to its own validation window and land on a
different attainable FPR. A x4 threshold fault moved it by x0.70, inside that spread.

Anchoring divides out what was fixed at validation. For each level,

    A = (n_new / n_old) * (f_old / f_new)

where ``n`` are live flag counts on the same rows and ``f`` each bundle's validation flag
rate from its own card (``reference_profile.flag_rates``). A breach needs the 99 % interval of
A to lie entirely outside [0.8, 1.25] (1.25 is G7's tolerance). The interval treats the two
paired counts as independent, which overstates its width: conservative against false
rollbacks. The paired band still applies, and either breach rolls back.

This module subclasses :class:`~riskpulse.retraining.canary.PairedCanary` rather than
editing it: ``canary.py`` is hashed by ADR-0027's pre-registration.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from riskpulse.retraining.canary import LEVELS, GuardrailConfig, PairedCanary, Verdict


@dataclass(frozen=True, slots=True)
class AnchoredConfig:
    """Fixed by ADR-0028 before its replay; not tuned on it."""

    low: float = 0.8
    high: float = 1.25
    z: float = 2.5758  # two-sided 99 %

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def card_flag_rates(card: Mapping[str, Any]) -> dict[str, float] | None:
    """A bundle card's validation flag rates, or None when it has none (older cards)."""
    rates = (card.get("reference_profile") or {}).get("flag_rates") or {}
    if not all(lv in rates and float(rates[lv]) > 0 for lv in LEVELS):
        return None
    return {lv: float(rates[lv]) for lv in LEVELS}


def anchored_interval(
    n_new: int, n_old: int, f_new: float, f_old: float, z: float
) -> tuple[float, float, float]:
    """(A, lower, upper): the anchored ratio and its normal-approximation interval on log A."""
    a, b = n_new + 0.5, n_old + 0.5
    log_a = math.log(a / b) + math.log(f_old / f_new)
    half = z * math.sqrt(1.0 / a + 1.0 / b)
    return math.exp(log_a), math.exp(log_a - half), math.exp(log_a + half)


class AnchoredCanary(PairedCanary):
    """A :class:`PairedCanary` that also breaches on the card-anchored ratio."""

    def __init__(
        self,
        anchors: Mapping[str, Mapping[str, float]],
        cfg: GuardrailConfig | None = None,
        acfg: AnchoredConfig | None = None,
    ) -> None:
        super().__init__(cfg)
        self.anchors = {k: dict(v) for k, v in anchors.items()}  # {"new": rates, "ref": rates}
        self.acfg = acfg or AnchoredConfig()

    def anchored(self, level: str) -> tuple[float, float, float]:
        f = self.flags[level]
        return anchored_interval(
            f["new"], f["ref"], self.anchors["new"][level], self.anchors["ref"][level],
            self.acfg.z,
        )  # fmt: skip

    def _evaluate(self) -> Verdict:
        v = super()._evaluate()
        if v.status == "breach":
            return self._annotate(v)
        out = []
        for lv in LEVELS:
            a, lo, hi = self.anchored(lv)
            if hi < self.acfg.low or lo > self.acfg.high:
                out.append(
                    f"{lv} anchored ratio {a:.3f} [{lo:.3f}, {hi:.3f}] outside "
                    f"[{self.acfg.low}, {self.acfg.high}]"
                )
        if out:
            return self._annotate(self._v("breach", "; ".join(out)))
        return self._annotate(v)

    def _annotate(self, v: Verdict) -> Verdict:
        for lv in LEVELS:
            a, lo, hi = self.anchored(lv)
            v.ratios[f"{lv}_anchored"] = round(a, 4)
            v.ratios[f"{lv}_anchored_lo"] = round(lo, 4)
            v.ratios[f"{lv}_anchored_hi"] = round(hi, 4)
        return v


def anchored_check(
    new: Any,
    ref: Any,
    X: NDArray[np.float32],
    anchors: Mapping[str, Mapping[str, float]],
    *,
    cfg: GuardrailConfig | None = None,
    acfg: AnchoredConfig | None = None,
    chunk: int = 10_000,
) -> Verdict:
    """:func:`~riskpulse.retraining.canary.paired_check` under guard v2."""
    canary = AnchoredCanary(anchors, cfg, acfg)
    for i in range(0, len(X), chunk):
        x = X[i : i + chunk]
        p_new = new.predict_proba(x)
        v = canary.add(new.decide(p_new, x), ref.decide(ref.predict_proba(x), x), p_new)
        if v.status in ("breach", "passed"):
            return v
    return canary.finish()
