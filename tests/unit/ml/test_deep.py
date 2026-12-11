"""Phase 4 networks: NumPy preprocessing and forward pass, Keras parity, TF-free serving."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import joblib
import numpy as np
import pytest

from riskpulse.features.spec import FEATURE_INDEX, FEATURE_NAMES
from riskpulse.ml.deep import (
    NUMERIC,
    AutoencoderConfig,
    AutoencoderModel,
    Dense,
    MccVocabulary,
    MLPConfig,
    MLPModel,
    Standardizer,
    forward,
)
from riskpulse.ml.metrics import ranking_metrics

MCC = FEATURE_INDEX["mcc"]


def _data(n: int = 4000, seed: int = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, len(FEATURE_NAMES))).astype(np.float32)
    X[:, MCC] = rng.choice([5411, 5812, 7995, 4829, 1234], n, p=[0.4, 0.3, 0.2, 0.09, 0.01])
    risky = (X[:, 0] + X[:, 3] > 2.0) | ((X[:, MCC] == 7995) & (rng.random(n) < 0.2))
    return X, risky.astype(np.int8), np.arange(n, dtype=np.int64)


# --------------------------------------------------------------------------- NumPy only
def test_standardizer_is_weighted_clipped_and_handles_constant_columns() -> None:
    X = np.zeros((4, len(FEATURE_NAMES)), np.float32)
    X[:, FEATURE_INDEX["log_amount"]] = [0.0, 0.0, 0.0, 4.0]
    X[:, FEATURE_INDEX["amount_zscore"]] = [0.0, 0.0, 0.0, 1e6]
    w = np.array([1.0, 1.0, 1.0, 3.0])
    st = Standardizer.fit(X, NUMERIC, w)
    i = NUMERIC.index("log_amount")
    assert st.mean[i] == pytest.approx(2.0)  # weighted: (0*3 + 4*3) / 6
    assert st.scale[NUMERIC.index("is_ecom")] == 1.0  # constant column: centred only
    z = st.transform(X)
    assert z.dtype == np.float32
    assert np.abs(z).max() <= st.clip


def test_mcc_vocabulary_maps_rare_and_unseen_codes_to_row_zero() -> None:
    codes = np.array([5411] * 60 + [5812] * 50 + [7995] * 3)
    v = MccVocabulary.fit(codes)
    assert v.size == 3
    assert v.index(np.array([5411, 5812, 7995, 9999, 0])).tolist() == [1, 2, 0, 0, 0]
    assert MccVocabulary.fit(np.array([1, 2])).index(np.array([1])).tolist() == [0]


def test_forward_pass_matches_hand_computation() -> None:
    layers = [
        Dense(np.array([[1.0, -1.0]], np.float32), np.array([0.0, 0.5], np.float32), "relu"),
        Dense(np.array([[2.0], [3.0]], np.float32), np.array([-1.0], np.float32), "linear"),
    ]
    h = forward(layers, np.array([[2.0], [-1.0]], np.float32))
    # x=2: relu([2, -1.5]) = [2, 0] -> 4 - 1 = 3 ; x=-1: relu([-1, 1.5]) = [0, 1.5] -> 4.5 - 1
    assert h[:, 0].tolist() == pytest.approx([3.0, 3.5])


def test_unfitted_models_refuse_to_score() -> None:
    X, _, _ = _data(10)
    with pytest.raises(RuntimeError, match="not fitted"):
        MLPModel().score(X)
    with pytest.raises(RuntimeError, match="not fitted"):
        AutoencoderModel().score(X)


# --------------------------------------------------------------------------- TensorFlow
tf_mark = pytest.mark.filterwarnings("ignore::DeprecationWarning", "ignore::FutureWarning")


@pytest.fixture(scope="module")
def keras_mod() -> object:
    pytest.importorskip("tensorflow")
    from riskpulse.ml import tf_train

    _, keras = tf_train._keras(seed=0, threads=2)
    return keras


@pytest.fixture(scope="module")
def fitted() -> tuple[MLPModel, AutoencoderModel]:
    pytest.importorskip("tensorflow")
    X, y, ts = _data()
    cfg = MLPConfig(max_epochs=6, batch_size=256, threads=2)
    mlp = MLPModel(cfg).fit(X, y, None, ts=ts)
    ae = AutoencoderModel(AutoencoderConfig(max_epochs=6, batch_size=256, threads=2))
    return mlp, ae.fit(X, y, None, ts=ts)


@tf_mark
def test_numpy_forward_matches_keras_for_the_exported_weights(keras_mod: object) -> None:
    from riskpulse.ml import tf_train

    keras = keras_mod
    X, _, _ = _data(500)
    cfg = MLPConfig(hidden=(16, 8))
    m = MLPModel(cfg)
    m.standardizer = Standardizer.fit(X)
    m.vocabulary = MccVocabulary.fit(X[:, MCC], min_count=1)
    net = tf_train.build_mlp(keras, cfg, len(NUMERIC), m.vocabulary.size)  # random init
    m.embedding, m.layers = tf_train.export_mlp(net, cfg)
    num, idx = m.inputs(X)
    ref = np.asarray(net([num, idx.reshape(-1, 1).astype(np.int32)], training=False))[:, 0]
    np.testing.assert_allclose(m.logit(X), ref, rtol=1e-5, atol=1e-5)
    p_ref = 1.0 / (1.0 + np.exp(-ref.astype(np.float64)))
    np.testing.assert_allclose(m.score(X), p_ref, atol=1e-5)

    acfg = AutoencoderConfig(hidden=(8, 4, 8))
    a = AutoencoderModel(acfg)
    a.standardizer = Standardizer.fit(X)
    anet = tf_train.build_autoencoder(keras, acfg, len(NUMERIC))
    a.layers = tf_train.export_autoencoder(anet, acfg)
    z = a.standardizer.transform(X)
    r_ref = np.asarray(anet(z, training=False), dtype=np.float64)
    np.testing.assert_allclose(a.score(X), np.mean((r_ref - z) ** 2, axis=1), rtol=1e-4)


@tf_mark
def test_training_is_deterministic_and_learns(fitted: tuple[MLPModel, AutoencoderModel]) -> None:
    mlp, ae = fitted
    X, y, ts = _data()
    again = MLPModel(mlp.config).fit(X, y, None, ts=ts)
    assert all(np.array_equal(a.W, b.W) for a, b in zip(mlp.layers, again.layers, strict=True))
    assert ranking_metrics(y, mlp.score(X))["pr_auc"] > 3 * y.mean()
    t = mlp.training
    assert t["fit_rows"] + t["early_stop_rows"] == len(y)
    assert 1 <= t["best_epoch"] <= t["epochs_run"] <= mlp.config.max_epochs
    # the autoencoder only ever sees as-of legitimate rows
    assert ae.training["rows"] == int((y == 0).sum())


@tf_mark
def test_early_stopping_rows_are_the_latest(keras_mod: object) -> None:
    from riskpulse.ml.tf_train import time_tail_split

    ts = np.array([5, 1, 4, 2, 3, 0, 9, 8, 7, 6])
    fit, es = time_tail_split(len(ts), ts, 0.3)
    assert sorted(ts[es].tolist()) == [7, 8, 9]
    assert ts[fit].max() < ts[es].min()


@tf_mark
def test_bundles_score_without_tensorflow(
    fitted: tuple[MLPModel, AutoencoderModel], tmp_path: Path
) -> None:
    mlp, ae = fitted
    X, _, _ = _data(50)
    path = tmp_path / "models.joblib"
    joblib.dump({"mlp": mlp, "ae": ae, "X": X}, path)
    code = (
        "import sys, joblib, numpy as np\n"
        f"d = joblib.load({str(path)!r})\n"
        "p = d['mlp'].score(d['X']); e = d['ae'].score(d['X'])\n"
        "assert np.all((p >= 0) & (p <= 1)) and np.all(e >= 0)\n"
        "print('tensorflow' in sys.modules, 'keras' in sys.modules)\n"
    )
    out = subprocess.run(  # noqa: S603 -- fixed interpreter, fixed code
        [sys.executable, "-c", code], capture_output=True, text=True, check=True, timeout=120
    )
    assert out.stdout.split() == ["False", "False"]
    np.testing.assert_allclose(joblib.load(path)["mlp"].score(X), mlp.score(X))
