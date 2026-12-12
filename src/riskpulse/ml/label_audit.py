"""Label maturity and incomplete-label bias in operator-observable FPR (ADR-0025, OI-13).

An operator measures a threshold's false-positive rate on rows *labelled legitimate so far*.
Three different things land in that denominator and, above a threshold, in the numerator:

* rows that are legitimate (what the FPR budget is meant to count);
* fraud whose chargeback has not arrived yet (**immature**: it will be labelled later);
* fraud that is never reported (**unreported**: the operator never learns about it).

Friendly fraud goes the other way: legitimate rows labelled as fraud.

This module measures each share. It decides nothing: ADR-0025 keeps operator-observable
labels as the promotion criteria, and ground truth (simulator-only) as a diagnostic.

Label views of one window, all on the same rows:

``asof(t)``      labels that arrived before time ``t`` (what an operator sees at ``t``);
``horizon(h)``   labels that arrived within ``h`` of their transaction: the same label age
                 for every row, observable at ``t`` for every row older than ``h``;
``eventual``     every label that ever arrives (observable only after the fact);
``truth``        simulator ground truth (never observable in production).
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

from riskpulse.features.backfill import DAY_MS
from riskpulse.ml.data import NEVER_LABELLED, SplitData
from riskpulse.ml.decision import DECLINE as DECLINE_CODE
from riskpulse.ml.decision import REVIEW as REVIEW_CODE

LEVELS = ("review", "decline")


def flagged(codes: NDArray[Any], level: str) -> NDArray[np.bool_]:
    """Rows the decision policy flags at ``level`` (review means review or decline)."""
    if level == "review":
        return np.asarray(codes >= REVIEW_CODE)
    if level == "decline":
        return np.asarray(codes == DECLINE_CODE)
    raise ValueError(f"unknown level {level!r}")


def labelled_by(d: SplitData, t_ms: int) -> NDArray[np.bool_]:
    """Labels an operator holds at ``t_ms`` (``label_ts < t``, as in :func:`load_split`)."""
    return np.asarray(d.label_ts_ms < t_ms)


def labelled_within(d: SplitData, horizon_ms: int) -> NDArray[np.bool_]:
    """Labels that arrived within ``horizon_ms`` of the transaction (fixed label age)."""
    reported = d.label_ts_ms != NEVER_LABELLED
    return np.asarray(reported & (d.label_ts_ms - d.ts_ms <= horizon_ms))


def maturity_curve(d: SplitData, ages_days: tuple[float, ...]) -> dict[str, Any]:
    """Share of eventually reported labels already known ``a`` days after the transaction.

    Computed over the true-fraud and the friendly-fraud labels separately, because they
    are generated differently (fraud labels follow the incident's *last* transaction).
    """
    reported = d.label_ts_ms != NEVER_LABELLED
    age = (d.label_ts_ms - d.ts_ms).astype(np.float64) / DAY_MS
    out: dict[str, Any] = {}
    for kind, mask in (
        ("true_fraud", reported & (d.y_true == 1)),
        ("friendly_fraud", reported & (d.y_true == 0)),
    ):
        a = age[mask]
        out[kind] = {
            "labels": int(mask.sum()),
            "median_days": round(float(np.median(a)), 3) if a.size else None,
            "share_known_by_day": {
                f"{x:g}": round(float((a <= x).mean()), 5) if a.size else None for x in ages_days
            },
        }
    true_fraud = d.y_true == 1
    out["true_fraud_reported_share"] = (
        round(float(reported[true_fraud].mean()), 5) if true_fraud.any() else None
    )
    return out


def _fpr(flags: NDArray[np.bool_], legit: NDArray[np.bool_]) -> float:
    n = int(legit.sum())
    return float(flags[legit].sum() / n) if n else float("nan")


def fpr_views(
    d: SplitData,
    codes: NDArray[Any],
    *,
    asof_ms: int | None,
    horizons_days: tuple[float, ...],
) -> dict[str, dict[str, float]]:
    """Realised FPR at each level under every label view of the window ``d``."""
    views: dict[str, NDArray[np.bool_]] = {}
    if asof_ms is not None:
        views["asof"] = ~labelled_by(d, asof_ms)
    for h in horizons_days:
        views[f"horizon_{h:g}d"] = ~labelled_within(d, int(h * DAY_MS))
    views["eventual"] = d.label_ts_ms == NEVER_LABELLED
    views["truth"] = d.y_true == 0
    return {
        level: {k: round(_fpr(flagged(codes, level), legit), 7) for k, legit in views.items()}
        for level in LEVELS
    }


def decompose(d: SplitData, codes: NDArray[Any], *, asof_ms: int | None) -> dict[str, Any]:
    """Who the flagged "legitimate" rows really are, at each level.

    With ``asof_ms`` the operator's view is "no label before ``asof_ms``"; without it, the
    eventual view. Shares are of the flagged rows the operator counts as false positives.
    """
    reported = d.label_ts_ms != NEVER_LABELLED
    seen = labelled_by(d, asof_ms) if asof_ms is not None else reported
    truth = d.y_true == 1
    out: dict[str, Any] = {"view": "asof" if asof_ms is not None else "eventual"}
    for level in LEVELS:
        f = flagged(codes, level)
        fp = f & ~seen  # what the operator counts as false positives
        parts = {
            "legitimate": int((fp & ~truth).sum()),
            "fraud_labelled_later": int((fp & truth & reported).sum()),
            "fraud_never_reported": int((fp & truth & ~reported).sum()),
        }
        n_fp = int(fp.sum())
        legit_view = int((~seen).sum())
        out[level] = {
            "flagged": int(f.sum()),
            "operator_false_positives": n_fp,
            **parts,
            "shares": {k: round(v / n_fp, 4) if n_fp else None for k, v in parts.items()},
            "operator_fpr": round(n_fp / legit_view, 7) if legit_view else None,
            # Removing each unlabelled-fraud component from numerator and denominator:
            "fpr_without_immature": _fpr_drop(fp, ~seen, truth & reported & ~seen),
            "fpr_without_any_fraud": _fpr_drop(fp, ~seen, truth & ~seen),
            "friendly_labelled_flagged": int((f & seen & ~truth).sum()),
        }
    return out


def _fpr_drop(
    fp: NDArray[np.bool_], legit_view: NDArray[np.bool_], drop: NDArray[np.bool_]
) -> float | None:
    keep = legit_view & ~drop
    n = int(keep.sum())
    return round(float((fp & keep).sum() / n), 7) if n else None


def window_audit(
    d: SplitData,
    codes: NDArray[Any],
    *,
    asof_ms: int | None,
    horizons_days: tuple[float, ...],
    ages_days: tuple[float, ...],
) -> dict[str, Any]:
    """Every measurement of one window for one model's decisions."""
    label_age_at_asof = (
        {
            "min_days": round(float((asof_ms - d.ts_ms.max()) / DAY_MS), 3),
            "max_days": round(float((asof_ms - d.ts_ms.min()) / DAY_MS), 3),
        }
        if asof_ms is not None and d.n
        else None
    )
    return {
        "rows": d.n,
        "label_age_at_asof": label_age_at_asof,
        "maturity_asof": (
            round(
                float(
                    labelled_by(d, asof_ms).sum() / max(1, (d.label_ts_ms != NEVER_LABELLED).sum())
                ),
                5,
            )
            if asof_ms is not None
            else 1.0
        ),
        "maturity_curve": maturity_curve(d, ages_days),
        "fpr": fpr_views(d, codes, asof_ms=asof_ms, horizons_days=horizons_days),
        "decomposition": decompose(d, codes, asof_ms=asof_ms),
    }


# --------------------------------------------------------------------------- the OI-13 audit
HORIZONS_DAYS = (7.0, 14.0, 30.0)
AGES_DAYS = (1.0, 3.0, 5.0, 7.0, 14.0, 21.0, 30.0, 60.0)


def run_label_audit(
    features_dir: Any, report_dir: Any, out_dir: Any, *, ledger: Any, names: tuple[str, ...]
) -> dict[str, Any]:
    """Rebuild a run's candidates exactly and audit their labels on every window (ADR-0025).

    The test window is opened (it must already be burned) and recorded in the ledger as a
    diagnostic that decides nothing.
    """
    import json  # noqa: PLC0415
    from pathlib import Path  # noqa: PLC0415

    from riskpulse.features.backfill import load_features_manifest  # noqa: PLC0415
    from riskpulse.ml.data import load_splits, start_ms_of  # noqa: PLC0415
    from riskpulse.ml.experiment import rebuild_scorers, split_of  # noqa: PLC0415
    from riskpulse.ml.promotion import POLICIES, record_evaluation  # noqa: PLC0415

    features_dir, report_dir, out_dir = Path(features_dir), Path(report_dir), Path(out_dir)
    r: dict[str, Any] = json.loads((report_dir / "metrics.json").read_text("utf-8"))
    if not r["ledger"]["at"]:
        raise RuntimeError("the report's test window was never opened")
    split = split_of(r)
    c = r["config"]
    splits = load_splits(
        features_dir, split, neg_sample_rate=c["neg_sample_rate"], seed=int(c["seed"])
    )
    scorers = rebuild_scorers(features_dir, report_dir, names, splits)
    fman = load_features_manifest(features_dir)
    entry = record_evaluation(
        Path(ledger),
        dataset_fingerprint=fman["dataset_fingerprint"],
        window=f"test_days={list(split.test_days)}",
        bundles={},
        decision=None,
        note="OI-13 label-completeness audit (ADR-0025); decides nothing",
    )
    cutoff_ms = start_ms_of(features_dir) + split.label_cutoff_day * DAY_MS
    policy = POLICIES[int(c["policy_major"])]
    budgets = {"review": policy.review_fpr, "decline": policy.primary_fpr}
    windows = {"valid": cutoff_ms, "stability": cutoff_ms, "test": None}
    models: dict[str, Any] = {}
    for n, scorer in scorers.items():
        per: dict[str, Any] = {}
        for w, asof in windows.items():
            d = splits[w]
            codes = scorer.decide(scorer.predict_proba(d.X), d.X)
            per[w] = window_audit(
                d, codes, asof_ms=asof, horizons_days=HORIZONS_DAYS, ages_days=AGES_DAYS
            )
        models[n] = {"windows": per, "g7_views": _g7_views(per, budgets)}
        log_line = {k: v["ratio_to_budget"] for k, v in models[n]["g7_views"]["decline"].items()}
        print(json.dumps({"model": n, "decline": log_line}), flush=True)  # noqa: T201
    report = {
        "adr": "0025",
        "source_report": str(report_dir),
        "dataset_fingerprint": fman["dataset_fingerprint"],
        "split": r["split"],
        "label_cutoff_ms": cutoff_ms,
        "budgets": budgets,
        "ratio_max": policy.stability_fpr_ratio_max,
        "horizons_days": list(HORIZONS_DAYS),
        "rebuilt_and_verified": list(names),
        "ledger": entry,
        "models": models,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "audit.json").write_text(json.dumps(report, indent=2) + "\n", "utf-8")
    (out_dir / "REPORT.md").write_text(render_audit(report), "utf-8")
    return report


def _g7_views(per: dict[str, Any], budgets: dict[str, float]) -> dict[str, Any]:
    """The stability window's FPR under each label view, against the budget and against the
    validation window's FPR under the *same* view (label maturity held equal)."""
    out: dict[str, Any] = {}
    for level in LEVELS:
        st, va = per["stability"]["fpr"][level], per["valid"]["fpr"][level]
        out[level] = {
            view: {
                "stability_fpr": st[view],
                "valid_fpr": va[view],
                "ratio_to_budget": round(st[view] / budgets[level], 4),
                "ratio_to_valid": round(st[view] / va[view], 4) if va[view] else None,
            }
            for view in st
        }
    return out


def render_audit(r: dict[str, Any]) -> str:
    """The audit as Markdown (generated; do not edit by hand)."""
    lines = [
        "# Label maturity and incomplete-label bias (ADR-0025, OI-13)",
        "",
        "Generated by `riskpulse train label-audit`; do not edit by hand. Models are the "
        f"{', '.join(r['rebuilt_and_verified'])} of `{r['source_report']}`, retrained from "
        "their recorded configurations and verified against the recorded G7 FPRs. The test "
        "window was already burned; this audit is a ledger-recorded diagnostic.",
        "",
        "## Stability window (G7) under each label view, decline level",
        "",
        "`asof` is what G7 used. `horizon_7d` is every label that arrived within 7 days of "
        "its transaction, the longest horizon observable at the cutoff for every stability "
        "row. `ratio to valid` compares the stability window with the validation window "
        "under the same view.",
        "",
        "| model | view | stability FPR | valid FPR | ratio to budget | ratio to valid |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for level in LEVELS:
        if level == "review":
            continue
        for n, m in r["models"].items():
            for view, v in m["g7_views"][level].items():
                rv = "n/a" if v["ratio_to_valid"] is None else f"{v['ratio_to_valid']:.2f}"
                lines.append(
                    f"| {n} | {view} | {v['stability_fpr']:.4%} | {v['valid_fpr']:.4%} "
                    f"| {v['ratio_to_budget']:.2f} | {rv} |"
                )
    lines += [
        "",
        "## Review level",
        "",
        "| model | view | stability FPR | valid FPR | ratio to budget | ratio to valid |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for n, m in r["models"].items():
        for view, v in m["g7_views"]["review"].items():
            rv = "n/a" if v["ratio_to_valid"] is None else f"{v['ratio_to_valid']:.2f}"
            lines.append(
                f"| {n} | {view} | {v['stability_fpr']:.4%} | {v['valid_fpr']:.4%} "
                f"| {v['ratio_to_budget']:.2f} | {rv} |"
            )
    lines += [
        "",
        "## Who the operator's false positives are",
        "",
        "Flagged rows with no label in the operator's view, split by what they really are. "
        "Valid and stability: as of the cutoff. Test: eventual labels.",
        "",
        "| model | window | level | operator FPs | legitimate | fraud labelled later "
        "| fraud never reported | FPR as seen | FPR without immature | FPR without any fraud |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for n, m in r["models"].items():
        for w, a in m["windows"].items():
            dec = a["decomposition"]
            for level in LEVELS:
                x = dec[level]
                lines.append(
                    f"| {n} | {w} | {level} | {x['operator_false_positives']} "
                    f"| {x['legitimate']} | {x['fraud_labelled_later']} "
                    f"| {x['fraud_never_reported']} | {x['operator_fpr']:.4%} "
                    f"| {x['fpr_without_immature']:.4%} | {x['fpr_without_any_fraud']:.4%} |"
                )
    first = next(iter(r["models"].values()))["windows"]
    lines += [
        "",
        "## Label maturity",
        "",
        "Share of eventually reported labels known *a* days after the transaction "
        "(model-independent).",
        "",
        "| window | label kind | labels | median days | "
        + " | ".join(
            f"≤ {a}" for a in first["valid"]["maturity_curve"]["true_fraud"]["share_known_by_day"]
        )
        + " | maturity at cutoff | true fraud ever reported |",
        "|---|---|---:|---:|" + "---:|" * (len(AGES_DAYS) + 2),
    ]
    for w, a in first.items():
        mc = a["maturity_curve"]
        for kind in ("true_fraud", "friendly_fraud"):
            k = mc[kind]
            shares = " | ".join(
                "n/a" if v is None else f"{v:.1%}" for v in k["share_known_by_day"].values()
            )
            lines.append(
                f"| {w} | {kind} | {k['labels']} | {k['median_days']} | {shares} "
                f"| {a['maturity_asof']:.1%} | {mc['true_fraud_reported_share']:.1%} |"
            )
    return "\n".join(lines) + "\n"
