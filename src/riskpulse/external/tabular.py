"""Model-zoo benchmark for datasets that arrive as a feature matrix (e.g. ULB).

The protocol matches the simulator experiment. Rows are split by time into
train / valid / test. Hyperparameters and calibrators are chosen on validation,
thresholds are fixed on validation, and test is scored once. The models are the same
families, here over the dataset's own columns, because these datasets have no entity
ids for the feature engine to aggregate over.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from typing import Any

import numpy as np
from numpy.typing import NDArray
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    IsolationForest,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from riskpulse.ml.calibration import select_calibrator
from riskpulse.ml.metrics import (
    calibration,
    cluster_bootstrap,
    operating_point,
    ranking_metrics,
    threshold_for_fpr,
)

OPERATING_FPRS = (0.001, 0.01)


@dataclass
class TabularModel:
    name: str
    estimator: Any
    cols: list[int] | None  # None = all columns
    proba: bool = True

    def _x(self, X: NDArray[Any]) -> NDArray[Any]:
        return X if self.cols is None else X[:, self.cols]

    def fit(self, X: NDArray[Any], y: NDArray[Any]) -> TabularModel:
        if self.estimator is None:
            self.rate = float(np.mean(y))
        else:
            self.estimator.fit(self._x(X), y)
        return self

    def score(self, X: NDArray[Any]) -> NDArray[np.float64]:
        if self.estimator is None:
            return np.full(len(X), self.rate)
        if self.proba:
            p: NDArray[np.float64] = self.estimator.predict_proba(self._x(X))[:, 1]
            return p
        return -np.asarray(self.estimator.score_samples(self._x(X)), dtype=np.float64)


def zoo(
    amount_col: int, seed: int = 0, n_jobs: int = 4
) -> dict[str, list[Callable[[], TabularModel]]]:
    def lr(alpha: float) -> TabularModel:
        est = Pipeline(
            [("s", StandardScaler()), ("lr", LogisticRegression(alpha=alpha, max_iter=3000))]
        )
        return TabularModel("logreg", est, None)

    def hgb(lr_: float, it: int, leaves: int) -> TabularModel:
        est = HistGradientBoostingClassifier(
            learning_rate=lr_, max_iter=it, max_leaf_nodes=leaves, l2_regularization=1.0,
            early_stopping=False, random_state=seed,
        )  # fmt: skip
        return TabularModel("hgb", est, None)

    return {
        "prior": [lambda: TabularModel("prior", None, None)],
        "amount_lr": [
            lambda: TabularModel(
                "amount_lr",
                Pipeline([("s", StandardScaler()), ("lr", LogisticRegression(max_iter=1000))]),
                [amount_col],
            )
        ],
        "logreg": [partial(lr, a) for a in (0.1, 1.0, 10.0)],
        "random_forest": [
            lambda: TabularModel(
                "random_forest",
                RandomForestClassifier(
                    n_estimators=300, min_samples_leaf=5, n_jobs=n_jobs, random_state=seed
                ),
                None,
            )
        ],
        "hgb": [
            lambda: hgb(0.05, 400, 31),
            lambda: hgb(0.1, 200, 31),
            lambda: hgb(0.1, 300, 15),
        ],
        "isolation_forest": [
            lambda: TabularModel(
                "isolation_forest",
                IsolationForest(n_estimators=200, random_state=seed, n_jobs=n_jobs),
                None,
                proba=False,
            )
        ],
    }


def time_split(
    t: NDArray[Any], fractions: tuple[float, float] = (0.6, 0.8)
) -> tuple[NDArray[np.intp], NDArray[np.intp], NDArray[np.intp]]:
    order = np.argsort(t, kind="mergesort")
    a, b = (int(f * len(t)) for f in fractions)
    return order[:a], order[a:b], order[b:]


def run_tabular(
    X: NDArray[Any], y: NDArray[Any], t: NDArray[Any], amount: NDArray[Any],
    amount_col: int, *, seed: int = 0, n_boot: int = 200,
) -> dict[str, Any]:  # fmt: skip
    tr, va, te = time_split(t)
    yi = y.astype(np.int8)
    splits = {
        k: {"rows": len(ix), "positives": int(yi[ix].sum()),
            "time_range": [float(t[ix].min()), float(t[ix].max())]}
        for k, ix in (("train", tr), ("valid", va), ("test", te))
    }  # fmt: skip
    results: dict[str, Any] = {}
    for family, options in zoo(amount_col, seed).items():
        best: tuple[float, TabularModel, float] | None = None
        trials = []
        for factory in options:
            m = factory()
            t0 = time.perf_counter()
            m.fit(X[tr], yi[tr])
            fit_s = time.perf_counter() - t0
            ap = ranking_metrics(yi[va], m.score(X[va]))["pr_auc"]
            trials.append({"valid_pr_auc": round(ap, 5), "fit_seconds": round(fit_s, 2)})
            if best is None or ap > best[0]:
                best = (ap, m, fit_s)
        if best is None:  # pragma: no cover - every family has at least one option
            raise RuntimeError(f"no candidates for {family}")
        _, model, fit_s = best
        sv = model.score(X[va])
        cal, cv = select_calibrator(sv, yi[va], t[va])
        pv = cal.predict(sv)
        thresholds = {f"{f:g}": threshold_for_fpr(yi[va], pv, f) for f in OPERATING_FPRS}
        t0 = time.perf_counter()
        raw = model.score(X[te])
        score_s = time.perf_counter() - t0
        p = cal.predict(raw)
        # No entity ids in this dataset: the bootstrap resamples rows (clusters of one).
        boot = cluster_bootstrap(yi[te], p, np.arange(len(te)), n_boot=n_boot, seed=seed)
        c = calibration(yi[te], p)
        c.pop("reliability")
        results[family] = {
            "valid_pr_auc": round(best[0], 5),
            "trials": trials,
            "fit_seconds": round(fit_s, 2),
            "calibration_method": cal.method,
            "calibration_crossfit": {k: round(v, 6) for k, v in cv.items()},
            "test_ranking": {k: {m_: round(v, 5) for m_, v in d.items()} for k, d in boot.items()},
            "test_pr_auc_raw_score": round(ranking_metrics(yi[te], raw)["pr_auc"], 5),
            "test_operating_points": {
                k: operating_point(yi[te], p, thr, float(k), amount[te]).as_dict()
                for k, thr in thresholds.items()
            },
            "test_calibration": {k: round(v, 6) for k, v in c.items()},
            "batch_score_us_per_row": round(1e6 * score_s / len(te), 3),
        }
    # Ablation: random (stratification-free) split with the best family's first config,
    # to show how much a time-blind split changes the headline number.
    rng = np.random.default_rng(seed + 1)
    perm = rng.permutation(len(y))
    rtr, rte = perm[: int(0.8 * len(y))], perm[int(0.8 * len(y)) :]
    best_family = max(
        (f for f in results if f != "prior"), key=lambda f: results[f]["valid_pr_auc"]
    )
    m = zoo(amount_col, seed)[best_family][0]().fit(X[rtr], yi[rtr])
    random_split = ranking_metrics(yi[rte], m.score(X[rte]))
    return {
        "splits": splits,
        "models": results,
        "champion": best_family,
        "ablation_random_split": {
            "model": best_family,
            "pr_auc": round(random_split["pr_auc"], 5),
            "recall_at_fpr_0.01": round(random_split["recall_at_fpr_0.01"], 5),
        },
    }
