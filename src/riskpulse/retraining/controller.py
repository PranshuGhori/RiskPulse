"""Retraining controller (ADR-0026): trigger → train → policy v3 → shadow → promote.

One call to :func:`step` is one decision at day ``D`` of a feature backfill (the Spark or
reference extract, ADR-0023). Everything it reads is observable at ``D``: features of days
before ``D`` and labels that arrived before ``D``. Nothing after ``D`` is opened, so a
decision can be replayed exactly, and the drift experiment (ADR-0027) does so.

1. **Triggers**, against the serving champion, each recorded with its evidence:
   * ``schedule``: at least ``schedule_days`` since the last retraining attempt;
   * ``drift``: in the last 7 days, at least ``psi_features_min`` features with PSI above
     ``psi_significant`` against the champion's reference profile, or score PSI above it
     (calendar features excluded; ADR-0021);
   * ``performance``: on the cohort of days [D-14, D-7), with labels that arrived within
     7 days of the transaction (the same label age as the champion's stored reference,
     ADR-0025), review recall down more than ``recall_drop_rel`` relative, or review FPR
     above ``fpr_ratio_max`` times the reference.
   A ``cooldown_days`` period after an attempt suppresses every trigger.
2. **Strategy** decides which triggers act: ``static`` (none), ``scheduled`` (schedule),
   ``triggered`` (drift or performance). With no champion, any strategy bootstraps.
3. **Train** the configured families on the rolling policy-v3 layout ending at ``D``
   (:class:`RollingLayout`), with as-of labels at ``D``.
4. **Decide** with policy v3 unchanged (ADR-0025 decision 3): first selection, then the
   challenge against the incumbent with G1-G7.
5. **Shadow**: the selected challenger and the champion score the rows of day ``D-1``,
   and the paired canary must not breach (ADR-0026 §4), or there is no promotion.
6. **Promote** conditionally on the champion still being the one judged against, which
   opens a bake for the guard. Every step goes to ``<registry>/controller.jsonl``.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from riskpulse.features.backfill import DAY_MS, load_features_manifest
from riskpulse.features.spec import FEATURE_NAMES, FEATURE_SPEC_VERSION
from riskpulse.ml.data import SplitData, TemporalSplit, load_split, start_ms_of
from riskpulse.ml.label_audit import flagged, labelled_within
from riskpulse.ml.promotion import POLICIES, PromotionPolicy, policy_version
from riskpulse.ml.registry import Registry, Stage
from riskpulse.ml.scorer import Scorer
from riskpulse.monitoring.drift import CALENDAR_FEATURES, ReferenceProfile, feature_psi
from riskpulse.observability.logging import get_logger
from riskpulse.retraining.canary import GuardrailConfig, paired_check

log = get_logger(__name__)

STRATEGIES = ("static", "scheduled", "triggered")
LOG_FILE = "controller.jsonl"
NO_CUTOFF = 2**62  # feature-only reads: labels are not used


@dataclass(frozen=True, slots=True)
class RollingLayout:
    """Policy v3's layout (ADR-0020 §3) anchored at the decision day, with a burn-in.

    ``burn_in_days`` (OI-10): no training row before it. Fixed by ADR-0026 from the
    fresh-v3 drift report (every feature's PSI under 0.03 from day 28) plus a week.
    """

    train_days: int = 28
    valid_days: int = 7
    burn_in_days: int = 35

    def split(self, as_of_day: int, policy: PromotionPolicy) -> TemporalSplit:
        gap = policy.stability_gap_days or 0
        length = policy.stability_days or 0
        maturity = policy.stability_maturity_days or 0
        stab = (as_of_day - maturity - length, as_of_day - maturity)
        valid = (stab[0] - gap - self.valid_days, stab[0] - gap)
        train = (valid[0] - self.train_days, valid[0])
        if train[0] < self.burn_in_days:
            raise ValueError(
                f"day {as_of_day}: training would start at day {train[0]}, inside the "
                f"{self.burn_in_days}-day burn-in (OI-10); first decision day is "
                f"{self.first_day(policy)}"
            )
        return TemporalSplit(
            train_days=train,
            valid_days=valid,
            test_days=(as_of_day, as_of_day + 7),  # the serving week; never loaded here
            label_cutoff_day=as_of_day,
            stability_days=stab,
        )

    def first_day(self, policy: PromotionPolicy) -> int:
        lead = (
            (policy.stability_maturity_days or 0)
            + (policy.stability_days or 0)
            + (policy.stability_gap_days or 0)
        )
        return self.burn_in_days + self.train_days + self.valid_days + lead


@dataclass(frozen=True, slots=True)
class TriggerConfig:
    """Fixed by ADR-0026 before the drift experiment; not tuned on its results."""

    schedule_days: int = 7
    cooldown_days: int = 3
    drift_window_days: int = 7
    psi_significant: float = 0.25
    psi_features_min: int = 2
    label_horizon_days: int = 7
    recall_drop_rel: float = 0.10
    fpr_ratio_max: float = 1.25
    min_positives: int = 100


@dataclass(frozen=True, slots=True)
class ControllerConfig:
    families: tuple[str, ...] = ("logreg", "hgb")
    policy_major: int = 3
    neg_sample_rate: float = 0.2
    seed: int = 0
    n_jobs: int = 4
    n_boot: int = 200
    layout: RollingLayout = field(default_factory=RollingLayout)
    triggers: TriggerConfig = field(default_factory=TriggerConfig)
    guardrails: GuardrailConfig = field(default_factory=GuardrailConfig)
    # Tests only: policy v3's gates with windows short enough for a 10-day fixture.
    policy_override: PromotionPolicy | None = None

    @property
    def policy(self) -> PromotionPolicy:
        return self.policy_override or POLICIES[self.policy_major]

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["policy_version"] = policy_version(self.policy)
        return d


# --------------------------------------------------------------------------- monitoring
def monitoring_reference(scorer: Scorer, va: SplitData, horizon_days: int) -> dict[str, Any]:
    """What the performance trigger compares against, frozen into the card at training.

    Review recall and FPR on the validation window with labels that arrived within
    ``horizon_days`` of the transaction: the label age the trigger can observe (ADR-0025).
    """
    return _label_metrics(scorer, va, horizon_days) | {"window": list(map(int, va.day[[0, -1]]))}


def _label_metrics(scorer: Scorer, d: SplitData, horizon_days: int) -> dict[str, Any]:
    y = labelled_within(d, horizon_days * DAY_MS)
    codes = scorer.decide(scorer.predict_proba(d.X), d.X)
    review = flagged(codes, "review")
    pos, neg = int(y.sum()), int((~y).sum())
    return {
        "label_horizon_days": horizon_days,
        "positives": pos,
        "review_recall": float(review[y].mean()) if pos else None,
        "review_fpr": float(review[~y].mean()) if neg else None,
    }


def evaluate_triggers(
    features_dir: Path,
    as_of_day: int,
    champion: Scorer,
    card: dict[str, Any],
    cfg: TriggerConfig,
    *,
    last_attempt_day: int | None,
) -> dict[str, Any]:
    """Every trigger's state and evidence at ``as_of_day`` (reads only earlier days)."""
    out: dict[str, Any] = {
        "schedule": {
            "fired": last_attempt_day is None or as_of_day - last_attempt_day >= cfg.schedule_days,
            "last_attempt_day": last_attempt_day,
        },
        "cooldown": {
            "active": last_attempt_day is not None
            and as_of_day - last_attempt_day < cfg.cooldown_days,
        },
    }
    # Drift: last drift_window_days of features against the champion's reference profile.
    win = (as_of_day - cfg.drift_window_days, as_of_day)
    X = load_split(features_dir, "drift", win, NO_CUTOFF).X
    raw = card.get("reference_profile")
    if raw is None:
        out["drift"] = {"fired": False, "evaluable": False, "reason": "champion has no profile"}
    else:
        profile = ReferenceProfile.from_dict(raw)
        psi = {k: v for k, v in feature_psi(profile, X).items() if k not in CALENDAR_FEATURES}
        sig = sorted(k for k, v in psi.items() if v > cfg.psi_significant)
        score_psi = None
        if profile.score is not None:
            score_psi = profile.score.psi(profile.score.shares(champion.predict_proba(X)))
        out["drift"] = {
            "fired": len(sig) >= cfg.psi_features_min
            or (score_psi is not None and score_psi > cfg.psi_significant),
            "evaluable": True,
            "window_days": list(win),
            "significant_features": sig,
            "score_psi": None if score_psi is None else round(score_psi, 5),
            "max_feature_psi": round(max(psi.values()), 5) if psi else None,
        }
    # Performance: matured cohort [D-14, D-7) at a fixed label age, against the reference.
    ref = card.get("monitoring_reference")
    h = cfg.label_horizon_days
    cohort = (as_of_day - 2 * h, as_of_day - h)
    if ref is None or ref.get("label_horizon_days") != h:
        out["performance"] = {"fired": False, "evaluable": False, "reason": "no reference"}
    else:
        d = load_split(features_dir, "cohort", cohort, NO_CUTOFF)
        cur = _label_metrics(champion, d, h)
        if cur["positives"] < cfg.min_positives:
            out["performance"] = {
                "fired": False, "evaluable": False, "cohort_days": list(cohort),
                "reason": f"{cur['positives']} positives < {cfg.min_positives}",
            }  # fmt: skip
        else:
            recall_ratio = cur["review_recall"] / ref["review_recall"]
            fpr_ratio = cur["review_fpr"] / ref["review_fpr"]
            out["performance"] = {
                "fired": recall_ratio < 1 - cfg.recall_drop_rel or fpr_ratio > cfg.fpr_ratio_max,
                "evaluable": True,
                "cohort_days": list(cohort),
                "current": cur,
                "reference": ref,
                "recall_ratio": round(recall_ratio, 4),
                "fpr_ratio": round(fpr_ratio, 4),
            }
    return out


def wants_retrain(strategy: str, triggers: dict[str, Any]) -> tuple[bool, list[str]]:
    if strategy not in STRATEGIES:
        raise ValueError(f"unknown strategy {strategy!r}")
    if triggers["cooldown"]["active"] or strategy == "static":
        return False, []
    names = ["schedule"] if strategy == "scheduled" else ["drift", "performance"]
    fired = [n for n in names if triggers[n]["fired"]]
    return bool(fired), fired


# --------------------------------------------------------------------------- the step
def _log_path(registry: Path) -> Path:
    return registry / LOG_FILE


def read_log(registry: Path) -> list[dict[str, Any]]:
    p = _log_path(registry)
    if not p.exists():
        return []
    return [json.loads(line) for line in p.read_text("utf-8").splitlines() if line.strip()]


def _append(registry: Path, record: dict[str, Any]) -> None:
    with _log_path(registry).open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, sort_keys=True, default=float) + "\n")


def last_attempt_day(registry: Path, dataset_fingerprint: str) -> int | None:
    days = [
        r["as_of_day"]
        for r in read_log(registry)
        if r.get("attempted") and r.get("dataset_fingerprint") == dataset_fingerprint
    ]
    return max(days) if days else None


def load_selection_splits(
    features_dir: Path, split: TemporalSplit, cfg: ControllerConfig
) -> dict[str, SplitData]:
    """Train, validation and stability windows with as-of labels at the cutoff (no test)."""
    if split.stability_days is None:
        raise ValueError("policy v3 needs a stability window")
    cutoff = start_ms_of(features_dir) + split.label_cutoff_day * DAY_MS
    return {
        "train": load_split(
            features_dir,
            "train",
            split.train_days,
            cutoff,
            neg_sample_rate=cfg.neg_sample_rate,
            seed=cfg.seed,
        ),
        "valid": load_split(features_dir, "valid", split.valid_days, cutoff),
        "stability": load_split(features_dir, "stability", split.stability_days, cutoff),
    }


TrainCache = dict[tuple[str, int], tuple[dict[str, Scorer], dict[str, Any], dict[str, SplitData]]]


def train_at(
    features_dir: Path, as_of_day: int, cfg: ControllerConfig, cache: TrainCache | None = None
) -> tuple[dict[str, Scorer], dict[str, Any], dict[str, SplitData], TemporalSplit]:
    """Train every family at ``as_of_day``. Deterministic, so it may be cached per day."""
    from riskpulse.ml.experiment import ExperimentConfig, train_candidates  # noqa: PLC0415

    split = cfg.layout.split(as_of_day, cfg.policy)
    fp = load_features_manifest(features_dir)["dataset_fingerprint"]
    key = (fp, as_of_day)
    if cache is not None and key in cache:
        scorers, results, splits = cache[key]
        return scorers, results, splits, split
    splits = load_selection_splits(features_dir, split, cfg)
    exp_cfg = ExperimentConfig(
        split=split, neg_sample_rate=cfg.neg_sample_rate, seed=cfg.seed, n_boot=cfg.n_boot,
        n_jobs=cfg.n_jobs, deep=any(f in cfg.families for f in ("mlp", "ensemble")),
        policy_major=cfg.policy_major, policy_override=cfg.policy_override,
    )  # fmt: skip
    scorers, results = train_candidates(splits, exp_cfg, cfg.families)
    if cache is not None:
        cache[key] = (scorers, results, splits)
    return scorers, results, splits, split


def step(
    features_dir: Path,
    registry_root: Path,
    as_of_day: int,
    *,
    strategy: str,
    cfg: ControllerConfig | None = None,
    cache: TrainCache | None = None,
    force: bool = False,
) -> dict[str, Any]:
    """One controller decision at ``as_of_day``. Returns (and logs) its record."""
    from riskpulse.ml.experiment import decide_promotion  # noqa: PLC0415

    cfg = cfg or ControllerConfig()
    t0 = time.perf_counter()
    fman = load_features_manifest(features_dir)
    if fman["feature_spec_version"] != FEATURE_SPEC_VERSION:
        raise RuntimeError(
            f"{features_dir} has feature spec {fman['feature_spec_version']}, code is "
            f"{FEATURE_SPEC_VERSION}: re-run the backfill"
        )
    reg = Registry(registry_root)
    record: dict[str, Any] = {
        "at": datetime.now(UTC).isoformat(timespec="seconds"),
        "as_of_day": as_of_day,
        "strategy": strategy,
        "dataset": fman["dataset"],
        "dataset_fingerprint": fman["dataset_fingerprint"],
        "policy_version": policy_version(cfg.policy),
        "config": cfg.to_dict(),
    }
    cid = reg.champion()
    champion: Scorer | None = None
    if cid is not None and reg.get(cid).card.get("feature_spec_version") == FEATURE_SPEC_VERSION:
        champion = reg.load(cid).single_threaded()
    record["champion_before"] = cid
    last = last_attempt_day(registry_root, fman["dataset_fingerprint"])
    if champion is None:
        record["triggers"] = {"bootstrap": {"fired": True, "registry_champion": cid}}
        go, fired = True, ["bootstrap"]
    else:
        assert cid is not None  # noqa: S101 - champion implies cid
        record["triggers"] = evaluate_triggers(
            features_dir, as_of_day, champion, reg.get(cid).card, cfg.triggers,
            last_attempt_day=last,
        )  # fmt: skip
        go, fired = wants_retrain(strategy, record["triggers"])
        if force and not go:
            go, fired = True, ["forced"]
    record["fired"] = fired
    record["attempted"] = go
    if not go:
        record["outcome"] = "no_retrain"
        record["seconds"] = round(time.perf_counter() - t0, 1)
        _append(registry_root, record)
        return record

    scorers, results, splits, split = train_at(features_dir, as_of_day, cfg, cache)
    record["split"] = asdict(split)
    decision, degraded, promotion = decide_promotion(scorers, splits, reg, cfg.policy)
    record["decision"] = promotion
    selected = decision.selected
    record["outcome"] = "kept_incumbent" if cid else "no_champion"
    if selected is not None:
        record.update(
            _shadow_and_promote(
                features_dir, reg, as_of_day, selected, champion=champion, cid=cid,
                scorers=scorers, results=results, splits=splits, split=split, fman=fman,
                cfg=cfg, strategy=strategy, fired=fired, promotion=promotion,
                reason=decision.reason,
            )
        )  # fmt: skip
    _maybe_degraded(
        reg, degraded.selected, scorers=scorers, results=results, fman=fman, split=split,
        cfg=cfg, promotion=promotion, splits=splits,
    )  # fmt: skip
    record["degraded_after"] = reg.degraded()
    record["champion_after"] = reg.champion()
    record["seconds"] = round(time.perf_counter() - t0, 1)
    log.info(
        "controller_step", day=as_of_day, strategy=strategy, fired=fired,
        outcome=record["outcome"], champion=record["champion_after"],
    )  # fmt: skip
    _append(registry_root, record)
    return record


def _shadow_and_promote(
    features_dir: Path,
    reg: Registry,
    as_of_day: int,
    selected: str,
    *,
    champion: Scorer | None,
    cid: str | None,
    scorers: dict[str, Scorer],
    results: dict[str, Any],
    splits: dict[str, SplitData],
    split: TemporalSplit,
    fman: dict[str, Any],
    cfg: ControllerConfig,
    strategy: str,
    fired: list[str],
    promotion: dict[str, Any],
    reason: str,
) -> dict[str, Any]:
    """Shadow the selected challenger on day ``D-1``, then promote it conditionally."""
    from riskpulse.ml.experiment import bundle_card  # noqa: PLC0415

    out: dict[str, Any] = {}
    if champion is not None:
        day = load_split(features_dir, "shadow", (as_of_day - 1, as_of_day), NO_CUTOFF)
        shadow = paired_check(scorers[selected], champion, day.X, _shadow_cfg(cfg, day.n))
        out["shadow"] = {"day": as_of_day - 1, **shadow.to_dict()}
        if shadow.status == "breach":
            out["outcome"] = "shadow_breach"
            return out
    card = bundle_card(
        name=selected, role="champion", scorer=scorers[selected], result=results[selected],
        fman=fman, split=split, policy=cfg.policy, decision=promotion["champion"],
        valid=splits["valid"], deep=False,
    )  # fmt: skip
    card["monitoring_reference"] = monitoring_reference(
        scorers[selected], splits["valid"], cfg.triggers.label_horizon_days
    )
    card["controller"] = {"as_of_day": as_of_day, "strategy": strategy, "fired": fired}
    bundle = reg.register(scorers[selected], card)
    reg.promote(
        bundle.bundle_id, Stage.CHAMPION,
        reason=f"controller day {as_of_day} ({', '.join(fired)}): {reason}",
        expected_champion=cid, check_expected=True,
    )  # fmt: skip
    out.update(outcome="promoted", promoted=bundle.bundle_id)
    return out


def _shadow_cfg(cfg: ControllerConfig, rows: int) -> GuardrailConfig:
    """The guardrail band over one day of rows: one verdict at the end of the day."""
    g = cfg.guardrails
    return GuardrailConfig(
        min_rows=min(g.min_rows, rows), check_every=g.check_every, bake_rows=rows + 1,
        ratio_low=g.ratio_low, ratio_high=g.ratio_high,
    )  # fmt: skip


def _maybe_degraded(
    reg: Registry,
    selected: str | None,
    *,
    scorers: dict[str, Scorer],
    results: dict[str, Any],
    fman: dict[str, Any],
    split: TemporalSplit,
    cfg: ControllerConfig,
    promotion: dict[str, Any],
    splits: dict[str, SplitData],
) -> None:
    """Install a degraded-mode model only when none compatible is registered."""
    from riskpulse.ml.experiment import bundle_card  # noqa: PLC0415

    did = reg.degraded()
    if selected is None or (
        did is not None and reg.get(did).card.get("feature_spec_version") == FEATURE_SPEC_VERSION
    ):
        return
    card = bundle_card(
        name=selected, role="degraded", scorer=scorers[selected], result=results[selected],
        fman=fman, split=split, policy=cfg.policy, decision=promotion["degraded"],
        valid=splits["valid"], deep=False,
    )  # fmt: skip
    bundle = reg.register(scorers[selected], card)
    reg.promote(bundle.bundle_id, Stage.DEGRADED, reason="controller: no compatible degraded")


def features_of_day(features_dir: Path, day: int) -> np.ndarray[Any, Any]:
    """The feature matrix of one day in stream order (for replays)."""
    X: np.ndarray[Any, Any] = load_split(features_dir, "day", (day, day + 1), NO_CUTOFF).X
    if X.shape[1] != len(FEATURE_NAMES):  # pragma: no cover - load_split guarantees it
        raise RuntimeError("feature width")
    return X
