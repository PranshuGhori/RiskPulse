"""rp_native (ADR-0019): parity with the Python reference, validation, engine selection.

Every supported family is built here without TensorFlow (the networks get random weights),
so the tests need only scikit-learn and the native extra.
"""

from __future__ import annotations

import itertools
import os
import subprocess
import sys
import zlib
from pathlib import Path

import numpy as np
import pytest

from riskpulse.features.spec import FEATURE_INDEX, FEATURE_NAMES, N_FEATURES
from riskpulse.ml import models as zoo
from riskpulse.ml import native
from riskpulse.ml.calibration import Calibrator
from riskpulse.ml.decision import ESCALATION_RULES, DecisionPolicy, fit_policy
from riskpulse.ml.deep import (
    NUMERIC,
    AutoencoderModel,
    Dense,
    MccVocabulary,
    MLPModel,
    Standardizer,
)
from riskpulse.ml.ensemble import StackedEnsemble
from riskpulse.ml.scorer import Scorer

pytestmark = pytest.mark.skipif(not native.available(), reason="riskpulse-native not built")

MCC = FEATURE_INDEX["mcc"]
CODES = [5411.0, 5812.0, 7995.0, 4829.0, 1234.0]


def _data(n: int = 6000, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, N_FEATURES)).astype(np.float32)
    X[:, MCC] = rng.choice(CODES, n, p=[0.4, 0.3, 0.2, 0.09, 0.01])
    risky = (X[:, 0] + X[:, 3] > 1.5) | ((X[:, MCC] == 7995) & (rng.random(n) < 0.3))
    return X, risky.astype(np.int8)


def _dense(rng: np.random.Generator, sizes: list[int], last: str) -> list[Dense]:
    out = []
    for i, (a, b) in enumerate(itertools.pairwise(sizes)):
        act = last if i == len(sizes) - 2 else "relu"
        W = (rng.normal(size=(a, b)) / np.sqrt(a)).astype(np.float32)
        out.append(Dense(W, (rng.normal(size=b) * 0.1).astype(np.float32), act))  # type: ignore[arg-type]
    return out


def _mlp(X: np.ndarray, seed: int = 1) -> MLPModel:
    rng = np.random.default_rng(seed)
    m = MLPModel()
    m.standardizer = Standardizer.fit(X, NUMERIC)
    m.vocabulary = MccVocabulary.fit(X[:, MCC], min_count=100)  # 1234 stays unseen
    m.embedding = rng.normal(size=(m.vocabulary.size, 8)).astype(np.float32)
    m.layers = _dense(rng, [len(NUMERIC) + 8, 128, 64, 1], "linear")
    return m


def _autoencoder(X: np.ndarray, seed: int = 2) -> AutoencoderModel:
    rng = np.random.default_rng(seed)
    a = AutoencoderModel()
    a.standardizer = Standardizer.fit(X, NUMERIC)
    a.layers = _dense(rng, [len(NUMERIC), 32, 8, 32, len(NUMERIC)], "linear")
    return a


def _scorer(model: object, X: np.ndarray, y: np.ndarray, method: str) -> Scorer:
    cal = Calibrator(method).fit(model.score(X), y)  # type: ignore[attr-defined, arg-type]
    p = cal.predict(model.score(X))  # type: ignore[attr-defined]
    rules = ESCALATION_RULES if "log_speed_kmh" in model.features else ()  # type: ignore[attr-defined]
    policy, _ = fit_policy(y, p, X, rules)
    return Scorer(model, cal, {"0.001": policy.decline_threshold, "0.01": policy.review_threshold},
                  policy)  # fmt: skip


@pytest.fixture(scope="module")
def data() -> tuple[np.ndarray, np.ndarray]:
    return _data()


@pytest.fixture(scope="module")
def fitted(data: tuple[np.ndarray, np.ndarray]) -> dict[str, object]:
    X, y = data
    hgb = zoo.hgb("hgb", max_iter=60, max_leaf_nodes=15).fit(X, y)
    hgb_t0 = zoo.hgb("hgb_t0", max_iter=40).fit(X, y)  # names_for(T0..T2) by default
    lr = zoo.logreg().fit(X, y)
    mlp, ae = _mlp(X), _autoencoder(X)
    ens = StackedEnsemble({"hgb": hgb, "mlp": mlp, "autoencoder": ae}).fit(X, y)
    return {"hgb": hgb, "hgb_t0": hgb_t0, "logreg": lr, "mlp": mlp, "ensemble": ens}


@pytest.mark.parametrize(
    ("name", "method"),
    [
        ("hgb", "platt"),
        ("hgb", "isotonic"),
        ("hgb", "none"),
        ("hgb_t0", "platt"),
        ("logreg", "isotonic"),
        ("logreg", "platt"),
        ("mlp", "platt"),
        ("ensemble", "isotonic"),
        ("ensemble", "platt"),
    ],
)
def test_native_matches_the_reference(
    fitted: dict[str, object], data: tuple[np.ndarray, np.ndarray], name: str, method: str
) -> None:
    X, y = data
    scorer = _scorer(fitted[name], X, y, method)
    blob, codes = native.export(scorer)
    engine = native.build_engine(blob)
    assert engine.n_features == N_FEATURES
    assert engine.calibration == method
    Xe, _ = _data(4000, seed=9)  # unseen rows
    report = native.parity(scorer, engine, Xe)
    assert report["passed"], report
    report = native.parity(scorer, engine, native.probe_rows(mcc_codes=codes))
    assert report["passed"], report


def test_tree_scores_are_bit_exact(fitted: dict[str, object]) -> None:
    X, _ = _data(3000, seed=4)
    X[::7, MCC] = 9999.0  # unknown category: routed as missing
    for name in ("hgb", "hgb_t0"):
        model = fitted[name]
        scorer = Scorer(model, Calibrator("none"))  # type: ignore[arg-type]
        engine = native.build_engine(native.export(scorer)[0])
        np.testing.assert_array_equal(engine.score(X), model.score(X))  # type: ignore[attr-defined]


def test_ensemble_bases_are_reported_per_component(
    fitted: dict[str, object], data: tuple[np.ndarray, np.ndarray]
) -> None:
    X, y = data
    scorer = _scorer(fitted["ensemble"], X, y, "isotonic")
    engine = native.build_engine(native.export(scorer)[0])
    assert engine.base_names == ["hgb", "mlp", "autoencoder"]
    report = native.parity(scorer, engine, X[:2000])
    assert report["base_max_abs_diff"]["hgb"] == 0.0
    assert report["base_max_abs_diff"]["mlp"] <= native.SCORE_ABS_TOL
    assert report["base_max_rel_diff"]["autoencoder"] <= native.AE_REL_TOL


def test_engine_validates_inputs_and_blobs(
    fitted: dict[str, object], data: tuple[np.ndarray, np.ndarray]
) -> None:
    X, y = data
    blob, _ = native.export(_scorer(fitted["logreg"], X, y, "platt"))
    engine = native.build_engine(blob)
    with pytest.raises(TypeError, match="float32"):
        engine.predict(X.astype(np.float64))  # never narrowed silently
    with pytest.raises(ValueError, match="shape"):
        engine.predict(X[:, :10].copy())
    with pytest.raises(ValueError, match="C-contiguous"):
        engine.predict(np.asfortranarray(X[:5]))
    assert engine.predict(X[:0]).shape == (0,)
    with pytest.raises(ValueError, match="checksum"):
        native.build_engine(blob[:-10] + bytes(10))
    body = bytearray(blob[:-4])
    body[4] = 99  # format version
    with pytest.raises(ValueError, match="format version"):
        native.build_engine(bytes(body) + zlib.crc32(body).to_bytes(4, "little"))
    rng = np.random.default_rng(0)
    for _ in range(300):  # mutated bodies with a valid checksum: reject or score, never crash
        b = bytearray(blob[:-4])
        for i in rng.integers(0, len(b), size=3):
            b[i] = int(rng.integers(0, 256))
        try:
            e = native.build_engine(bytes(b) + zlib.crc32(b).to_bytes(4, "little"))
        except ValueError:
            continue
        if e.n_features == N_FEATURES:
            e.predict(X[:3])


def test_select_engine_falls_back_or_fails_as_configured(
    fitted: dict[str, object], data: tuple[np.ndarray, np.ndarray]
) -> None:
    X, y = data
    rf = zoo.random_forest(n_jobs=1).fit(X[:2000], y[:2000])
    rf_scorer = _scorer(rf, X[:2000], y[:2000], "platt")
    served, report = native.select_engine(rf_scorer, "auto")
    assert served is rf_scorer
    assert report["engine"] == "python"
    assert "no native implementation" in report["reason"]
    with pytest.raises(native.UnsupportedModelError):
        native.select_engine(rf_scorer, "native")
    assert native.select_engine(rf_scorer, "python")[1]["reason"] == "configured"

    scorer = _scorer(fitted["ensemble"], X, y, "isotonic")
    served, report = native.select_engine(scorer, "auto")
    assert isinstance(served, native.NativeScorer)
    assert report["engine"] == "native"
    assert report["self_check"]["passed"]
    assert report["self_check"]["rows"] == native.PROBE_ROWS
    # the decision logic is the bundle's own: same policy object, same codes
    assert served.policy is scorer.policy
    p = served.predict_proba(X[:500])
    np.testing.assert_array_equal(served.decide(p, X[:500]), scorer.decide(p, X[:500]))
    with pytest.raises(TypeError, match="float32"):
        served.predict_proba(X[:5].astype(np.float64))


def test_a_disagreeing_engine_is_not_served(
    fitted: dict[str, object], data: tuple[np.ndarray, np.ndarray], monkeypatch: pytest.MonkeyPatch
) -> None:
    X, y = data
    scorer = _scorer(fitted["hgb"], X, y, "platt")
    real = native.export

    def skewed(s: Scorer) -> tuple[bytes, set[float]]:  # a stale exporter: wrong baseline
        s2 = Scorer(fitted["logreg"], s.calibrator, s.thresholds, s.policy)
        return real(s2)

    monkeypatch.setattr(native, "export", skewed)
    served, report = native.select_engine(scorer, "auto")
    assert served is scorer
    assert "self-check failed" in report["reason"]
    with pytest.raises(native.ParityError):
        native.select_engine(scorer, "native")


def test_probe_rows_do_not_depend_on_the_hash_seed() -> None:
    code = (
        "import hashlib, sys; sys.path.insert(0, 'src');"
        "from riskpulse.ml.native import probe_rows;"
        "print(hashlib.sha256(probe_rows(mcc_codes={1.0, 2.0}).tobytes()).hexdigest())"
    )
    digests = set()
    for seed in ("1", "2", "3"):
        env = {**os.environ, "PYTHONHASHSEED": seed}
        out = subprocess.run(  # noqa: S603 -- fixed interpreter, fixed code
            [sys.executable, "-c", code], capture_output=True, text=True, check=True, env=env
        )
        digests.add(out.stdout.strip())
    assert len(digests) == 1
    X = native.probe_rows(mcc_codes=set(CODES))
    assert X.dtype == np.float32
    assert X.shape == (native.PROBE_ROWS, N_FEATURES)
    assert not np.isnan(X).any()
    assert set(np.unique(X[:, MCC])) - set(CODES)  # unknown codes included
    for n in FEATURE_NAMES:
        if n.startswith("is_"):
            assert set(np.unique(X[:, FEATURE_INDEX[n]])) <= {0.0, 1.0}


def test_policy_without_rules_and_thresholds_only_scorers(
    fitted: dict[str, object], data: tuple[np.ndarray, np.ndarray]
) -> None:
    X, y = data
    s = _scorer(fitted["logreg"], X, y, "platt")
    legacy = Scorer(s.model, s.calibrator, s.thresholds)  # pre-Phase-4 bundle: no policy
    engine = native.build_engine(native.export(legacy)[0])
    assert native.parity(legacy, engine, X[:1000])["passed"]
    assert isinstance(s.policy, DecisionPolicy)


def test_scoring_worker_models_load_on_the_selected_engine(
    fitted: dict[str, object], data: tuple[np.ndarray, np.ndarray], tmp_path: Path
) -> None:
    from prometheus_client import REGISTRY

    from riskpulse.features.spec import FEATURE_SPEC_VERSION
    from riskpulse.ml.registry import Registry, Stage
    from riskpulse.online.scoring import Models

    X, y = data
    reg = Registry(tmp_path)
    card = {"model": "x", "feature_spec_version": FEATURE_SPEC_VERSION}
    champ = reg.register(_scorer(fitted["ensemble"], X, y, "isotonic"), card).bundle_id
    rf = zoo.random_forest(n_jobs=1).fit(X[:1000], y[:1000])
    degr = reg.register(_scorer(rf, X[:1000], y[:1000], "platt"), card).bundle_id
    reg.promote(champ, Stage.CHAMPION)
    reg.promote(degr, Stage.DEGRADED)

    models = Models.from_registry(tmp_path, "auto")
    assert isinstance(models.champion, native.NativeScorer)
    assert models.engines["champion"]["engine"] == "native"
    assert models.engines["degraded"]["engine"] == "python"  # unsupported: falls back
    labels = {"role": "champion", "engine": "native", "model_id": champ}
    assert REGISTRY.get_sample_value("riskpulse_scorer_engine_info", labels) == 1.0
    assert (
        REGISTRY.get_sample_value(
            "riskpulse_scorer_native_parity_max_abs_diff", {"role": "champion"}
        )
        == models.engines["champion"]["self_check"]["prob_max_abs_diff"]
    )
    assert Models.from_registry(tmp_path, "python").engines["champion"]["engine"] == "python"
    with pytest.raises(native.UnsupportedModelError):
        Models.from_registry(tmp_path, "native")  # the degraded model cannot be native
