"""Phase 4 networks: TensorFlow trains them, NumPy serves them (ADR-0018).

The classes here are the registry-facing models. They hold only NumPy arrays, so a bundle
that contains one loads and scores without TensorFlow installed. ``fit`` imports
:mod:`riskpulse.ml.tf_train` lazily; that is the only place TensorFlow is used.

Preprocessing (standardise, clip, MCC vocabulary) is NumPy and identical in training and
serving, so the only thing that must match between Keras and this module is the forward
pass of the dense layers, which a parity test checks.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray

from riskpulse.features.spec import FEATURE_INDEX, FEATURE_NAMES

Array = NDArray[Any]
F32 = NDArray[np.float32]

NUMERIC: tuple[str, ...] = tuple(n for n in FEATURE_NAMES if n != "mcc")
CLIP = 8.0
MCC_MIN_COUNT = 50
Activation = Literal["relu", "linear"]


# --------------------------------------------------------------------------- preprocessing
@dataclass
class Standardizer:
    """Per-column (x - mean) / scale, clipped to ±``clip``. Fitted on the training window."""

    columns: tuple[str, ...]
    mean: F32
    scale: F32
    clip: float = CLIP

    @classmethod
    def fit(
        cls, X: Array, columns: tuple[str, ...] = NUMERIC, w: Array | None = None
    ) -> Standardizer:
        Xc = np.asarray(X[:, [FEATURE_INDEX[c] for c in columns]], dtype=np.float64)
        wv = np.ones(len(Xc)) if w is None else np.asarray(w, dtype=np.float64)
        mean = np.average(Xc, axis=0, weights=wv)
        var = np.average((Xc - mean) ** 2, axis=0, weights=wv)
        scale = np.sqrt(var)
        scale[scale < 1e-6] = 1.0  # constant columns pass through centred
        return cls(columns, mean.astype(np.float32), scale.astype(np.float32))

    def transform(self, X: Array) -> F32:
        Xc = np.asarray(X[:, [FEATURE_INDEX[c] for c in self.columns]], dtype=np.float32)
        z: F32 = np.clip((Xc - self.mean) / self.scale, -self.clip, self.clip)
        return z


@dataclass
class MccVocabulary:
    """MCC code -> embedding row. Row 0 is shared by rare and unseen codes."""

    codes: NDArray[np.int64]  # sorted

    @classmethod
    def fit(cls, mcc: Array, min_count: int = MCC_MIN_COUNT) -> MccVocabulary:
        values, counts = np.unique(np.asarray(mcc, dtype=np.int64), return_counts=True)
        return cls(np.sort(values[counts >= min_count]))

    @property
    def size(self) -> int:
        return len(self.codes) + 1

    def index(self, mcc: Array) -> NDArray[np.int64]:
        c = np.asarray(mcc, dtype=np.int64)
        if len(self.codes) == 0:
            return np.zeros(len(c), dtype=np.int64)
        pos = np.searchsorted(self.codes, c)
        hit = (pos < len(self.codes)) & (self.codes[np.minimum(pos, len(self.codes) - 1)] == c)
        out: NDArray[np.int64] = np.where(hit, pos + 1, 0).astype(np.int64)
        return out


# --------------------------------------------------------------------------- forward pass
@dataclass
class Dense:
    W: F32  # (in, out)
    b: F32  # (out,)
    activation: Activation

    def __call__(self, h: F32) -> F32:
        z: F32 = h @ self.W + self.b
        return np.maximum(z, 0.0) if self.activation == "relu" else z


def forward(layers: list[Dense], h: F32) -> F32:
    for layer in layers:
        h = layer(h)
    return h


def _sigmoid(z: Array) -> NDArray[np.float64]:
    zf = np.asarray(z, dtype=np.float64)
    out: NDArray[np.float64] = 0.5 * (1.0 + np.tanh(0.5 * zf))  # overflow-free logistic
    return out


# --------------------------------------------------------------------------- configs
@dataclass(frozen=True)
class MLPConfig:
    hidden: tuple[int, ...] = (128, 64)
    embedding_dim: int = 8
    dropout: float = 0.1
    loss: Literal["bce", "focal"] = "bce"
    focal_gamma: float = 2.0
    positive_weight: float = 1.0  # multiplies the sample weight of positives
    learning_rate: float = 1e-3
    batch_size: int = 2048
    max_epochs: int = 40
    patience: int = 4
    early_stop_fraction: float = 0.15  # last share of the training window, by event time
    seed: int = 0
    threads: int = 4


@dataclass(frozen=True)
class AutoencoderConfig:
    hidden: tuple[int, ...] = (32, 8, 32)
    learning_rate: float = 1e-3
    batch_size: int = 2048
    max_epochs: int = 40
    patience: int = 4
    early_stop_fraction: float = 0.15
    seed: int = 0
    threads: int = 4


# --------------------------------------------------------------------------- models
@dataclass
class MLPModel:
    """Embeddings + MLP classifier. ``score`` is the sigmoid of the network's logit."""

    config: MLPConfig = field(default_factory=MLPConfig)
    name: str = "mlp"
    features: tuple[str, ...] = FEATURE_NAMES
    produces_probability: bool = True
    standardizer: Standardizer | None = None
    vocabulary: MccVocabulary | None = None
    embedding: F32 | None = None
    layers: list[Dense] = field(default_factory=list)
    training: dict[str, Any] = field(default_factory=dict)  # epochs, losses, seconds

    def inputs(self, X: Array) -> tuple[F32, NDArray[np.int64]]:
        if self.standardizer is None or self.vocabulary is None:
            raise RuntimeError("model is not fitted")
        return self.standardizer.transform(X), self.vocabulary.index(X[:, FEATURE_INDEX["mcc"]])

    def fit(self, X: Array, y: Array, w: Array | None = None, ts: Array | None = None) -> MLPModel:
        from riskpulse.ml import tf_train  # noqa: PLC0415 -- TensorFlow only when training

        self.standardizer = Standardizer.fit(X, NUMERIC, w)
        self.vocabulary = MccVocabulary.fit(X[:, FEATURE_INDEX["mcc"]])
        num, idx = self.inputs(X)
        self.embedding, self.layers, self.training = tf_train.train_mlp(
            self.config,
            numeric=num,
            mcc_index=idx,
            vocab_size=self.vocabulary.size,
            y=y,
            w=w,
            ts=ts,
        )
        return self

    def logit(self, X: Array) -> F32:
        if self.embedding is None:
            raise RuntimeError("model is not fitted")
        num, idx = self.inputs(X)
        h = np.concatenate([num, self.embedding[idx]], axis=1)
        out: F32 = forward(self.layers, h)[:, 0]
        return out

    def score(self, X: Array) -> NDArray[np.float64]:
        return _sigmoid(self.logit(X))


@dataclass
class AutoencoderModel:
    """Trained on as-of legitimate rows; ``score`` is the mean squared reconstruction error."""

    config: AutoencoderConfig = field(default_factory=AutoencoderConfig)
    name: str = "autoencoder"
    features: tuple[str, ...] = NUMERIC
    produces_probability: bool = False
    standardizer: Standardizer | None = None
    layers: list[Dense] = field(default_factory=list)
    training: dict[str, Any] = field(default_factory=dict)

    def fit(
        self,
        X: Array,
        y: Array,
        w: Array | None = None,  # noqa: ARG002 -- legitimate rows share one weight (ADR-0010)
        ts: Array | None = None,
    ) -> AutoencoderModel:
        from riskpulse.ml import tf_train  # noqa: PLC0415 -- TensorFlow only when training

        legit = np.asarray(y) == 0
        Xl = X[legit]
        self.standardizer = Standardizer.fit(Xl, self.features)
        self.layers, self.training = tf_train.train_autoencoder(
            self.config,
            self.standardizer.transform(Xl),
            None if ts is None else np.asarray(ts)[legit],
        )
        self.training["rows"] = int(legit.sum())
        return self

    def reconstruct(self, X: Array) -> tuple[F32, F32]:
        if self.standardizer is None:
            raise RuntimeError("model is not fitted")
        z = self.standardizer.transform(X)
        return z, forward(self.layers, z)

    def score(self, X: Array) -> NDArray[np.float64]:
        z, r = self.reconstruct(X)
        out: NDArray[np.float64] = np.mean((r.astype(np.float64) - z) ** 2, axis=1)
        return out
