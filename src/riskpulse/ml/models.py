"""Baseline model zoo. Every model maps the spec's feature matrix to a raw score.

The zoo is ordered from trivially simple to strong, so each step's gain is attributable:

=================  =====================================================================
``prior``          constant prevalence. Its PR-AUC equals prevalence: the floor.
``amount_lr``      logistic regression on amount alone. Is "big = bad" enough?
``rules``          hand-written expert rules (the incumbent most fraud teams start from).
``logreg``         linear model on all features: scaled numerics, one-hot MCC.
``random_forest``  bagged trees. A strong non-linear baseline.
``hgb_t0``         gradient boosting, request features only (tier ablation).
``hgb_t0_t1``      plus synchronous card features.
``hgb``            plus lagged cross-entity features: the full spec.
``isolation_forest`` unsupervised anomaly score. Needs no labels; shows what labels buy.
=================  =====================================================================

The models share one contract (``fit(X, y, w)``, ``score(X)``), and the full feature
matrix is always passed in. Each model selects its own columns by *name*, so a
re-ordered spec cannot silently feed a model the wrong inputs.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol

import numpy as np
from numpy.typing import NDArray
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    IsolationForest,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

from riskpulse.features.spec import FEATURE_INDEX, FEATURE_NAMES, Tier, names_for

Array = NDArray[Any]


class ScoreModel(Protocol):
    name: str
    features: tuple[str, ...]
    produces_probability: bool

    def fit(self, X: Array, y: Array, w: Array | None = None) -> ScoreModel: ...
    def score(self, X: Array) -> NDArray[np.float64]: ...


def _cols(names: tuple[str, ...]) -> list[int]:
    return [FEATURE_INDEX[n] for n in names]


@dataclass
class PriorModel:
    name: str = "prior"
    features: tuple[str, ...] = ()
    produces_probability: bool = True
    rate: float = 0.0

    def fit(self, X: Array, y: Array, w: Array | None = None) -> PriorModel:  # noqa: ARG002 -- interface
        self.rate = float(np.average(y, weights=w))
        return self

    def score(self, X: Array) -> NDArray[np.float64]:
        return np.full(len(X), self.rate)


# Thresholds are in the units of the features (counts, log1p of km/dollars). They encode
# common analyst heuristics, not anything tuned on this data.
RULES: tuple[tuple[str, str, float, float], ...] = (
    # (feature, op, threshold, weight)
    ("card_small_count_10m", ">=", 2, 3.0),  # repeated probe charges
    ("card_count_10m", ">=", 4, 2.0),  # burst velocity
    ("device_cards_24h", ">=", 2, 2.0),  # device shared across cards
    ("ip_cards_24h", ">=", 3, 1.0),
    ("log_speed_kmh", ">", float(np.log1p(900.0)), 2.0),  # impossible travel
    ("log_km_from_centroid", ">", float(np.log1p(1000.0)), 1.0),
    ("amount_zscore", ">", 3.0, 1.0),
    ("is_new_device", ">", 0.5, 1.0),
    ("is_new_country", ">", 0.5, 0.5),
)


@dataclass
class RulesModel:
    """Weighted rule hits. The score is ordinal; the calibrator maps it to a probability."""

    name: str = "rules"
    features: tuple[str, ...] = tuple(dict.fromkeys(r[0] for r in RULES))
    produces_probability: bool = False

    def fit(self, X: Array, y: Array, w: Array | None = None) -> RulesModel:  # noqa: ARG002 -- rules are fixed, not learned
        return self

    def score(self, X: Array) -> NDArray[np.float64]:
        s = np.zeros(len(X))
        for feat, op, thr, weight in RULES:
            col = X[:, FEATURE_INDEX[feat]]
            hit = col >= thr if op == ">=" else col > thr
            s += weight * hit
        return s


@dataclass
class SklearnModel:
    name: str
    features: tuple[str, ...]
    estimator: Any
    produces_probability: bool = True
    fit_params: dict[str, Any] = field(default_factory=dict)

    def fit(self, X: Array, y: Array, w: Array | None = None) -> SklearnModel:
        Xs = X[:, _cols(self.features)]
        params = dict(self.fit_params)
        if w is not None:
            params[self._weight_param()] = w
        self.estimator.fit(Xs, y, **params)
        return self

    def _weight_param(self) -> str:
        if isinstance(self.estimator, Pipeline):
            return f"{self.estimator.steps[-1][0]}__sample_weight"
        return "sample_weight"

    def score(self, X: Array) -> NDArray[np.float64]:
        Xs = X[:, _cols(self.features)]
        if self.produces_probability:
            p: NDArray[np.float64] = self.estimator.predict_proba(Xs)[:, 1]
            return p
        # anomaly score: higher = more anomalous
        return -np.asarray(self.estimator.score_samples(Xs), dtype=np.float64)


def _without_mcc(names: tuple[str, ...]) -> tuple[str, ...]:
    return tuple(n for n in names if n != "mcc")


def amount_lr() -> SklearnModel:
    return SklearnModel(
        "amount_lr",
        ("log_amount",),
        Pipeline([("scale", StandardScaler()), ("lr", LogisticRegression(max_iter=1000))]),
    )


def logreg(alpha: float = 1.0) -> SklearnModel:
    feats = FEATURE_NAMES
    numeric = [i for i, n in enumerate(feats) if n != "mcc"]
    pre = ColumnTransformer(
        [
            ("mcc", OneHotEncoder(handle_unknown="ignore", min_frequency=50), [feats.index("mcc")]),
            ("num", StandardScaler(), numeric),
        ]
    )
    return SklearnModel(
        "logreg",
        feats,
        Pipeline([("pre", pre), ("lr", LogisticRegression(alpha=alpha, max_iter=3000))]),
    )


def random_forest(seed: int = 0, n_jobs: int = 4) -> SklearnModel:
    return SklearnModel(
        "random_forest",
        FEATURE_NAMES,
        RandomForestClassifier(
            n_estimators=200,
            min_samples_leaf=10,
            max_features="sqrt",
            n_jobs=n_jobs,
            random_state=seed,
        ),
    )


def hgb(
    name: str = "hgb",
    tiers: tuple[Tier, ...] = (Tier.T0, Tier.T1, Tier.T2),
    *,
    learning_rate: float = 0.1,
    max_iter: int = 300,
    max_leaf_nodes: int = 31,
    l2: float = 1.0,
    seed: int = 0,
) -> SklearnModel:
    feats = names_for(*tiers)
    mcc_pos = feats.index("mcc")
    others = [i for i in range(len(feats)) if i != mcc_pos]
    # MCC is categorical. Encode to dense codes (unknown -> NaN = missing) and put it first.
    pre = ColumnTransformer(
        [
            (
                "mcc",
                OrdinalEncoder(
                    handle_unknown="use_encoded_value",
                    unknown_value=np.nan,
                    encoded_missing_value=np.nan,
                ),
                [mcc_pos],
            ),
            ("num", "passthrough", others),
        ]
    )
    clf = HistGradientBoostingClassifier(
        learning_rate=learning_rate,
        max_iter=max_iter,
        max_leaf_nodes=max_leaf_nodes,
        l2_regularization=l2,
        categorical_features=[0],
        early_stopping=False,
        random_state=seed,
    )
    return SklearnModel(name, feats, Pipeline([("pre", pre), ("hgb", clf)]))


def isolation_forest(seed: int = 0, n_jobs: int = 4) -> SklearnModel:
    return SklearnModel(
        "isolation_forest",
        _without_mcc(FEATURE_NAMES),
        IsolationForest(n_estimators=200, max_samples=1024, random_state=seed, n_jobs=n_jobs),
        produces_probability=False,
    )
