"""TensorFlow training for the Phase 4 networks (ADR-0018).

This is the only module that imports TensorFlow, and only :mod:`riskpulse.ml.deep` imports
it, lazily, when a network is fitted. Training returns plain NumPy weights; the Keras model
is discarded.

Early stopping uses the last ``early_stop_fraction`` of the training rows by event time,
never the validation window, which stays reserved for model selection.
"""

from __future__ import annotations

import os
import time
from typing import Any

import numpy as np
from numpy.typing import NDArray

from riskpulse.ml.deep import AutoencoderConfig, Dense, MLPConfig

Array = NDArray[Any]


def _keras(seed: int, threads: int) -> tuple[Any, Any]:
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    os.environ.setdefault("KERAS_BACKEND", "tensorflow")
    import keras  # noqa: PLC0415 -- optional heavy dependency
    import tensorflow as tf  # noqa: PLC0415

    try:  # thread pools can only be sized before TF's runtime starts in this process
        tf.config.threading.set_intra_op_parallelism_threads(threads)
        tf.config.threading.set_inter_op_parallelism_threads(1)
    except RuntimeError:
        pass
    tf.config.experimental.enable_op_determinism()
    keras.utils.set_random_seed(seed)
    return tf, keras


def time_tail_split(n: int, ts: Array | None, fraction: float) -> tuple[Array, Array]:
    """(fit rows, early-stopping rows): the early-stopping rows are the latest ``fraction``."""
    order = np.argsort(np.asarray(ts), kind="mergesort") if ts is not None else np.arange(n)
    cut = n - max(1, round(n * fraction))
    return order[:cut], order[cut:]


def _early_stopping(keras: Any, patience: int) -> Any:
    # Restores the best epoch's weights at the end of training, stopped early or not.
    return keras.callbacks.EarlyStopping(
        monitor="val_loss", patience=patience, restore_best_weights=True
    )


def _dense_layers(model: Any, names: list[str], activations: list[str]) -> list[Dense]:
    out = []
    for name, act in zip(names, activations, strict=True):
        W, b = model.get_layer(name).get_weights()
        out.append(Dense(W.astype(np.float32), b.astype(np.float32), act))  # type: ignore[arg-type]
    return out


def _history(h: Any, es: Any, seconds: float, n_fit: int, n_es: int) -> dict[str, Any]:
    val = [float(v) for v in h.history.get("val_loss", [])]
    return {
        "epochs_run": len(val),
        "best_epoch": int(np.argmin(val)) + 1 if val else 0,
        "best_early_stop_loss": round(min(val), 6) if val else None,
        "stopped_early": bool(es.stopped_epoch > 0),
        "fit_rows": n_fit,
        "early_stop_rows": n_es,
        "seconds": round(seconds, 2),
    }


# --------------------------------------------------------------------------- architectures
def _hidden_names(cfg: MLPConfig | AutoencoderConfig) -> list[str]:
    return [f"dense_{i}" for i in range(len(cfg.hidden))]


def build_mlp(keras: Any, cfg: MLPConfig, n_numeric: int, vocab_size: int) -> Any:
    num_in = keras.Input((n_numeric,), name="numeric")
    mcc_in = keras.Input((1,), dtype="int32", name="mcc")
    emb = keras.layers.Embedding(vocab_size, cfg.embedding_dim, name="mcc_embedding")(mcc_in)
    # Order matters: NumPy serving concatenates [numeric, embedding] the same way.
    h = keras.layers.Concatenate()([num_in, keras.layers.Flatten()(emb)])
    for i, (name, units) in enumerate(zip(_hidden_names(cfg), cfg.hidden, strict=True)):
        h = keras.layers.Dense(units, activation="relu", name=name)(h)
        if cfg.dropout > 0:
            h = keras.layers.Dropout(cfg.dropout, seed=cfg.seed + i)(h)
    out = keras.layers.Dense(1, name="logit")(h)
    return keras.Model([num_in, mcc_in], out)


def export_mlp(model: Any, cfg: MLPConfig) -> tuple[NDArray[np.float32], list[Dense]]:
    names = _hidden_names(cfg)
    embedding = model.get_layer("mcc_embedding").get_weights()[0].astype(np.float32)
    return embedding, _dense_layers(model, [*names, "logit"], ["relu"] * len(names) + ["linear"])


def build_autoencoder(keras: Any, cfg: AutoencoderConfig, n_numeric: int) -> Any:
    inp = keras.Input((n_numeric,), name="numeric")
    h = inp
    for name, units in zip(_hidden_names(cfg), cfg.hidden, strict=True):
        h = keras.layers.Dense(units, activation="relu", name=name)(h)
    return keras.Model(inp, keras.layers.Dense(n_numeric, name="reconstruction")(h))


def export_autoencoder(model: Any, cfg: AutoencoderConfig) -> list[Dense]:
    names = _hidden_names(cfg)
    return _dense_layers(model, [*names, "reconstruction"], ["relu"] * len(names) + ["linear"])


# --------------------------------------------------------------------------- training
def train_mlp(
    cfg: MLPConfig,
    *,
    numeric: Array,
    mcc_index: Array,
    vocab_size: int,
    y: Array,
    w: Array | None,
    ts: Array | None,
) -> tuple[NDArray[np.float32], list[Dense], dict[str, Any]]:
    """Fit the classifier; return (embedding matrix, dense layers, training summary)."""
    _, keras = _keras(cfg.seed, cfg.threads)
    n = len(y)
    yv = np.asarray(y, dtype=np.float32)
    sw = np.ones(n, np.float32) if w is None else np.asarray(w, dtype=np.float32).copy()
    sw[yv == 1] *= cfg.positive_weight
    idx = np.asarray(mcc_index, dtype=np.int32).reshape(-1, 1)
    num = np.asarray(numeric, dtype=np.float32)

    model = build_mlp(keras, cfg, num.shape[1], vocab_size)
    loss = (
        keras.losses.BinaryFocalCrossentropy(gamma=cfg.focal_gamma, from_logits=True)
        if cfg.loss == "focal"
        else keras.losses.BinaryCrossentropy(from_logits=True)
    )
    model.compile(optimizer=keras.optimizers.Adam(cfg.learning_rate), loss=loss)

    fit_idx, es_idx = time_tail_split(n, ts, cfg.early_stop_fraction)
    es = _early_stopping(keras, cfg.patience)
    t0 = time.perf_counter()
    hist = model.fit(
        [num[fit_idx], idx[fit_idx]], yv[fit_idx], sample_weight=sw[fit_idx],
        validation_data=([num[es_idx], idx[es_idx]], yv[es_idx], sw[es_idx]),
        batch_size=cfg.batch_size, epochs=cfg.max_epochs, shuffle=True, verbose=0,
        callbacks=[es],
    )  # fmt: skip
    info = _history(hist, es, time.perf_counter() - t0, len(fit_idx), len(es_idx))
    embedding, layers = export_mlp(model, cfg)
    keras.backend.clear_session()
    return embedding, layers, info


def train_autoencoder(
    cfg: AutoencoderConfig, z: Array, ts: Array | None
) -> tuple[list[Dense], dict[str, Any]]:
    """Fit the autoencoder on standardised legitimate rows; return (layers, summary)."""
    _, keras = _keras(cfg.seed, cfg.threads)
    x = np.asarray(z, dtype=np.float32)
    model = build_autoencoder(keras, cfg, x.shape[1])
    model.compile(optimizer=keras.optimizers.Adam(cfg.learning_rate), loss="mse")

    fit_idx, es_idx = time_tail_split(len(x), ts, cfg.early_stop_fraction)
    es = _early_stopping(keras, cfg.patience)
    t0 = time.perf_counter()
    hist = model.fit(
        x[fit_idx], x[fit_idx], validation_data=(x[es_idx], x[es_idx]),
        batch_size=cfg.batch_size, epochs=cfg.max_epochs, shuffle=True, verbose=0,
        callbacks=[es],
    )  # fmt: skip
    info = _history(hist, es, time.perf_counter() - t0, len(fit_idx), len(es_idx))
    layers = export_autoencoder(model, cfg)
    keras.backend.clear_session()
    return layers, info
