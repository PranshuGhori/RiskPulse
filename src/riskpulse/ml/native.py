"""Bridge to the native inference engine ``rp_native`` (ADR-0019).

* :func:`export` walks a fitted :class:`~riskpulse.ml.scorer.Scorer` and writes the engine's
  blob (format v1, little-endian, CRC-32). The blob is derived from the bundle and never
  stored in the registry.
* :func:`parity` compares the engine with the Python reference on the same float32 rows,
  against the contract of ADR-0019 §3.
* :func:`select_engine` is what serving and the promotion policy's latency gate call. It
  compiles, runs the load-time self-check on deterministic probe rows, and returns either a
  :class:`NativeScorer` or the reference scorer with the reason it was kept.

The Python path is the reference. The engine is trusted only after it agrees with it.
"""

from __future__ import annotations

import importlib
import struct
import zlib
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray

from riskpulse.features.spec import (
    DEFAULTS,
    FEATURE_INDEX,
    FEATURE_NAMES,
    FEATURE_SPEC_VERSION,
    N_FEATURES,
)
from riskpulse.ml.deep import AutoencoderModel, Dense, MLPModel, Standardizer
from riskpulse.ml.ensemble import StackedEnsemble
from riskpulse.observability.logging import get_logger


def _engine_module() -> Any:
    """The optional ``native`` extra, or None where it is not installed."""
    try:
        return importlib.import_module("riskpulse_native")
    except ImportError:  # pragma: no cover - exercised where the extra is not installed
        return None


_RN = _engine_module()
_Engine: Any = None if _RN is None else _RN.Engine
_ENGINE_FORMAT: int | None = None if _RN is None else int(_RN.FORMAT_VERSION)

log = get_logger(__name__)

Array = NDArray[Any]
EngineMode = Literal["auto", "native", "python"]

FORMAT_VERSION = 1
# ADR-0019 §3: fixed before the engine was measured.
SCORE_ABS_TOL = 1e-6
AE_REL_TOL = 1e-5
PROB_ABS_TOL = 1e-5
PROB_MIN_SHARE_WITHIN = 0.9999
CALIBRATOR_AGREEMENT = 1e-12
PROBE_ROWS = 1024
PROBE_SEED = 20261211

_TREES, _LINEAR, _MLP, _AUTOENCODER = 1, 2, 3, 4
_CALIBRATION = {"none": 0, "platt": 1, "isotonic": 2}


class UnsupportedModelError(Exception):
    """The bundle contains a component the engine does not implement (served by Python)."""


class ParityError(Exception):
    """The engine disagrees with the reference beyond the ADR-0019 contract."""


def available() -> bool:
    return _Engine is not None and _ENGINE_FORMAT == FORMAT_VERSION


# --------------------------------------------------------------------------- blob writer
class _Writer:
    def __init__(self) -> None:
        self._parts: list[bytes] = []

    def raw(self, b: bytes) -> None:
        self._parts.append(b)

    def u8(self, v: int) -> None:
        self._parts.append(struct.pack("<B", v))

    def u32(self, v: int) -> None:
        self._parts.append(struct.pack("<I", v))

    def i32(self, v: int) -> None:
        self._parts.append(struct.pack("<i", v))

    def f32(self, v: float) -> None:
        self._parts.append(struct.pack("<f", v))

    def f64(self, v: float) -> None:
        self._parts.append(struct.pack("<d", v))

    def array(self, values: Any, dtype: str) -> None:
        a = np.ascontiguousarray(np.asarray(values).reshape(-1), dtype=np.dtype(dtype))
        self._parts.append(struct.pack("<Q", a.size))
        self._parts.append(a.tobytes())

    def string(self, s: str) -> None:
        b = s.encode()
        self._parts.append(struct.pack("<Q", len(b)))
        self._parts.append(b)

    def finish(self) -> bytes:
        body = b"".join(self._parts)
        return body + struct.pack("<I", zlib.crc32(body))


# --------------------------------------------------------------------------- exporters
@dataclass
class _Export:
    mcc_codes: set[float] = field(default_factory=set)  # for the probe rows


def _spec_cols(model: Any, positions: Any) -> list[int]:
    return [FEATURE_INDEX[model.features[int(i)]] for i in positions]


def _is_passthrough(trans: Any) -> bool:
    """``"passthrough"`` before fitting; an identity FunctionTransformer after."""
    if isinstance(trans, str):
        return trans == "passthrough"
    from sklearn.preprocessing import FunctionTransformer  # noqa: PLC0415

    return isinstance(trans, FunctionTransformer) and trans.func is None


def _tree_inputs(model: Any, pre: Any, ex: _Export) -> tuple[list[int], int, Array, Array]:
    """Model input order, the ordinal-encoded input, and its category -> code table."""
    from sklearn.preprocessing import OrdinalEncoder  # noqa: PLC0415

    cols: list[int] = []
    cat_input = -1
    cat_values = cat_codes = np.empty(0)
    for name, trans, idx in pre.transformers_:
        if name == "remainder":
            if trans != "drop" and len(idx):
                raise UnsupportedModelError("trees: unexpected remainder columns")
        elif isinstance(trans, OrdinalEncoder):
            if len(idx) != 1 or cat_input != -1:
                raise UnsupportedModelError("trees: expected one ordinal-encoded column")
            if not (np.isnan(trans.unknown_value) and np.isnan(trans.encoded_missing_value)):
                raise UnsupportedModelError("trees: unknown and missing must encode to NaN")
            cats = np.asarray(trans.categories_[0], dtype=np.float64)
            cats = np.sort(cats[~np.isnan(cats)])
            codes = trans.transform(cats.reshape(-1, 1)).astype(np.float64).ravel()
            if np.any(np.isnan(codes)) or np.any((codes < 0) | (codes > 255)):
                raise UnsupportedModelError("trees: category codes outside [0, 255]")
            cat_input, cat_values, cat_codes = len(cols), cats, codes
            ex.mcc_codes.update(cats.tolist())
            cols.extend(_spec_cols(model, idx))
        elif _is_passthrough(trans):
            cols.extend(_spec_cols(model, idx))
        else:
            raise UnsupportedModelError(f"trees: unsupported transformer {name!r}")
    return cols, cat_input, cat_values, cat_codes


_NODE_FIELDS = ("value", "num_threshold", "feature_idx", "left", "right")


def _tree_nodes(clf: Any) -> dict[str, Array]:
    """Every predictor's node table, concatenated, with bitset indices made global."""
    offsets = [0]
    cols: dict[str, list[Array]] = {k: [] for k in (*_NODE_FIELDS, "bitset_idx", "flags")}
    raw_left: list[Array] = []
    n_bitsets = 0
    for iteration in clf._predictors:
        (pred,) = iteration
        nodes = pred.nodes
        for k in _NODE_FIELDS:
            cols[k].append(np.asarray(nodes[k]))
        is_cat = np.asarray(nodes["is_categorical"], dtype=bool)
        bitset_idx = np.asarray(nodes["bitset_idx"], dtype=np.int64)
        cols["bitset_idx"].append(np.where(is_cat, bitset_idx + n_bitsets, 0))
        cols["flags"].append(
            np.asarray(nodes["is_leaf"], dtype=np.uint8) * 1
            + np.asarray(nodes["missing_go_to_left"], dtype=np.uint8) * 2
            + is_cat.astype(np.uint8) * 4
        )
        rl = np.asarray(pred.raw_left_cat_bitsets, dtype=np.uint32).reshape(-1, 8)
        raw_left.append(rl)
        n_bitsets += len(rl)
        offsets.append(offsets[-1] + len(nodes))
    out = {k: np.concatenate(v) for k, v in cols.items()}
    out["offsets"] = np.asarray(offsets)
    out["raw_left"] = np.concatenate(raw_left) if raw_left else np.empty(0)
    return out


def _write_trees(w: _Writer, model: Any, ex: _Export) -> None:
    from sklearn.ensemble import HistGradientBoostingClassifier  # noqa: PLC0415

    pipe = model.estimator
    pre, clf = pipe.named_steps["pre"], pipe.named_steps["hgb"]
    if not isinstance(clf, HistGradientBoostingClassifier) or clf.n_trees_per_iteration_ != 1:
        raise UnsupportedModelError("trees: expected a binary HistGradientBoostingClassifier")
    cols, cat_input, cat_values, cat_codes = _tree_inputs(model, pre, ex)
    is_cat = getattr(clf, "is_categorical_", None)
    declared = [] if is_cat is None else np.flatnonzero(is_cat).tolist()
    if declared != ([cat_input] if cat_input >= 0 else []):
        raise UnsupportedModelError("trees: categorical features differ from the encoder")
    known, f_idx_map = clf._bin_mapper.make_known_categories_bitsets()
    t = _tree_nodes(clf)

    w.u32(_TREES)
    w.string(model.name)
    w.array(cols, "<i4")
    w.i32(cat_input)
    w.array(cat_values, "<f8")
    w.array(cat_codes, "<f8")
    w.f64(float(np.asarray(clf._baseline_prediction).ravel()[0]))
    w.array(t["offsets"], "<u4")
    w.array(t["value"], "<f8")
    w.array(t["num_threshold"], "<f8")
    for k in ("feature_idx", "left", "right", "bitset_idx"):
        w.array(t[k], "<u4")
    w.array(t["flags"], "<u1")
    w.array(t["raw_left"], "<u4")
    w.array(np.asarray(known, dtype=np.uint32), "<u4")
    w.array(np.asarray(f_idx_map, dtype=np.uint32), "<u4")


def _write_linear(w: _Writer, model: Any, ex: _Export) -> None:
    from sklearn.linear_model import LogisticRegression  # noqa: PLC0415
    from sklearn.preprocessing import OneHotEncoder, StandardScaler  # noqa: PLC0415

    pipe = model.estimator
    pre, lr = pipe.named_steps["pre"], pipe.named_steps["lr"]
    if not isinstance(lr, LogisticRegression) or lr.coef_.shape[0] != 1:
        raise UnsupportedModelError("linear: expected a binary LogisticRegression")
    coef = np.asarray(lr.coef_[0], dtype=np.float64)
    num_cols: list[int] = []
    mean = scale = num_coef = np.empty(0)
    cat_col = -1
    cat_values = cat_contrib = np.empty(0)
    for name, trans, idx in pre.transformers_:
        part = coef[pre.output_indices_[name]]
        if name == "remainder":
            if trans != "drop" and len(idx):
                raise UnsupportedModelError("linear: unexpected remainder columns")
        elif isinstance(trans, OneHotEncoder):
            if len(idx) != 1 or trans.handle_unknown != "ignore":
                raise UnsupportedModelError("linear: expected one one-hot column, unknown ignored")
            cats = np.asarray(trans.categories_[0], dtype=np.float64)
            cats = np.sort(cats[~np.isnan(cats)])
            onehot = trans.transform(cats.reshape(-1, 1).astype(np.float32))
            dense = onehot.toarray() if hasattr(onehot, "toarray") else np.asarray(onehot)
            unseen = trans.transform(np.array([[-1.0e9]], dtype=np.float32))
            unseen = unseen.toarray() if hasattr(unseen, "toarray") else np.asarray(unseen)
            if np.any(unseen != 0):
                raise UnsupportedModelError("linear: unknown categories do not encode to zeros")
            cat_col = _spec_cols(model, idx)[0]
            cat_values, cat_contrib = cats, dense @ part
            ex.mcc_codes.update(cats.tolist())
        elif isinstance(trans, StandardScaler):
            if not (trans.with_mean and trans.with_std):
                raise UnsupportedModelError("linear: scaler must centre and scale")
            num_cols = _spec_cols(model, idx)
            mean, scale, num_coef = trans.mean_, trans.scale_, part
        else:
            raise UnsupportedModelError(f"linear: unsupported transformer {name!r}")
    w.u32(_LINEAR)
    w.string(model.name)
    w.array(num_cols, "<i4")
    w.array(mean, "<f8")
    w.array(scale, "<f8")
    w.array(num_coef, "<f8")
    w.i32(cat_col)
    w.array(cat_values, "<f8")
    w.array(cat_contrib, "<f8")
    w.f64(0.0)
    w.f64(float(lr.intercept_[0]))


def _write_standardizer(w: _Writer, st: Standardizer) -> None:
    w.array([FEATURE_INDEX[c] for c in st.columns], "<i4")
    w.array(st.mean, "<f4")
    w.array(st.scale, "<f4")
    w.f32(float(st.clip))


def _write_layers(w: _Writer, layers: list[Dense]) -> None:
    w.u32(len(layers))
    for d in layers:
        W = np.asarray(d.W, dtype=np.float32)
        w.u32(W.shape[0])
        w.u32(W.shape[1])
        w.u8(1 if d.activation == "relu" else 0)
        w.array(W, "<f4")
        w.array(d.b, "<f4")


def _write_mlp(w: _Writer, model: MLPModel, ex: _Export) -> None:
    if model.standardizer is None or model.vocabulary is None or model.embedding is None:
        raise UnsupportedModelError("mlp: not fitted")
    w.u32(_MLP)
    w.string(model.name)
    _write_standardizer(w, model.standardizer)
    w.i32(FEATURE_INDEX["mcc"])
    w.array(model.vocabulary.codes, "<i8")
    emb = np.asarray(model.embedding, dtype=np.float32)
    w.u32(emb.shape[1])
    w.array(emb, "<f4")
    _write_layers(w, model.layers)
    ex.mcc_codes.update(float(c) for c in model.vocabulary.codes)


def _write_autoencoder(w: _Writer, model: AutoencoderModel) -> None:
    if model.standardizer is None:
        raise UnsupportedModelError("autoencoder: not fitted")
    w.u32(_AUTOENCODER)
    w.string(model.name)
    _write_standardizer(w, model.standardizer)
    _write_layers(w, model.layers)


def _write_base(w: _Writer, model: Any, ex: _Export) -> None:
    if isinstance(model, MLPModel):
        _write_mlp(w, model, ex)
    elif isinstance(model, AutoencoderModel):
        _write_autoencoder(w, model)
    elif model.name.startswith("hgb") and hasattr(model, "estimator"):
        _write_trees(w, model, ex)
    elif model.name == "logreg" and hasattr(model, "estimator"):
        _write_linear(w, model, ex)
    else:
        raise UnsupportedModelError(f"no native implementation for {model.name!r}")


def export(scorer: Any) -> tuple[bytes, set[float]]:
    """Blob for ``scorer`` and the MCC codes its components know (for probe rows)."""
    ex = _Export()
    w = _Writer()
    w.raw(b"RPNE")
    w.u32(FORMAT_VERSION)
    w.u32(N_FEATURES)
    w.string(FEATURE_SPEC_VERSION)
    model = scorer.model
    if isinstance(model, StackedEnsemble):
        if model.stacker is None:
            raise UnsupportedModelError("ensemble: stacker not fitted")
        w.u32(len(model.bases))
        for base in model.bases.values():
            _write_base(w, base, ex)
        sc, lr = model.stacker.named_steps["scale"], model.stacker.named_steps["lr"]
        w.u8(1)
        w.array(sc.mean_, "<f8")
        w.array(sc.scale_, "<f8")
        w.array(lr.coef_[0], "<f8")
        w.f64(float(lr.intercept_[0]))
    else:
        w.u32(1)
        _write_base(w, model, ex)
        w.u8(0)
    _write_calibrator(w, scorer.calibrator)
    return w.finish(), ex.mcc_codes


def _write_calibrator(w: _Writer, cal: Any) -> None:
    method = cal.method
    w.u32(_CALIBRATION[method])
    w.u8(1 if cal._transform_logit else 0)
    if method == "platt":
        w.f64(float(cal._model.coef_[0, 0]))
        w.f64(float(cal._model.intercept_[0]))
    else:
        w.f64(0.0)
        w.f64(0.0)
    if method == "isotonic":
        iso = cal._model
        w.array(iso.X_thresholds_, "<f8")
        w.array(iso.y_thresholds_, "<f8")
        w.f64(float(iso.X_min_))
        w.f64(float(iso.X_max_))
    else:
        w.array(np.empty(0), "<f8")
        w.array(np.empty(0), "<f8")
        w.f64(0.0)
        w.f64(0.0)


# --------------------------------------------------------------------------- probe rows
# A tuple in spec order: iterating a set of strings would make the draws depend on the
# per-process hash seed, and the probe rows would differ between processes.
_BINARY = tuple(n for n in FEATURE_NAMES if n.startswith("is_"))


def probe_rows(
    n: int = PROBE_ROWS, *, mcc_codes: set[float] | None = None, seed: int = PROBE_SEED
) -> NDArray[np.float32]:
    """Deterministic rows for the load-time self-check (ADR-0019 §5).

    Around the spec defaults at several scales, with binary flags drawn and known and unknown
    MCC codes. They exercise both sides of most splits and the clipping of the standardiser;
    they are not meant to look like traffic. There are no NaNs: the feature contract has no
    missing values (the spec fills defaults), and the Python reference rejects NaN for
    linear models, so NaN is not a valid serving input to compare on.
    """
    rng = np.random.default_rng(seed)
    base = np.asarray(DEFAULTS, dtype=np.float64)
    scale = rng.choice([0.0, 0.5, 2.0, 10.0], size=(n, 1))
    X = base + rng.normal(size=(n, N_FEATURES)) * (1.0 + np.abs(base)) * scale
    for name in _BINARY:
        X[:, FEATURE_INDEX[name]] = rng.integers(0, 2, size=n)
    known = sorted(mcc_codes or {5411.0})
    mcc = rng.choice(np.asarray(known), size=n)
    unknown = rng.random(n) < 0.15
    mcc[unknown] = rng.choice([0.0, 1.0, 99999.0], size=int(unknown.sum()))
    X[:, FEATURE_INDEX["mcc"]] = mcc
    return X.astype(np.float32)


# --------------------------------------------------------------------------- parity
def _max_abs(a: Array, b: Array) -> float:
    d = np.abs(np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64))
    both_nan = np.isnan(a) & np.isnan(b)
    d = np.where(both_nan, 0.0, d)
    return float(np.nanmax(np.where(np.isnan(d), np.inf, d))) if d.size else 0.0


def parity(reference: Any, engine: Any, X: Array) -> dict[str, Any]:
    """Compare the engine with the Python reference on rows ``X`` (ADR-0019 §3)."""
    X32 = np.ascontiguousarray(X, dtype=np.float32)
    model = reference.model
    s_ref = np.asarray(model.score(X32), dtype=np.float64)
    s_nat = engine.score(X32)
    p_ref = reference.predict_proba(X32)
    p_nat = engine.predict(X32)
    same_nan = np.isnan(p_ref) == np.isnan(p_nat)
    dp = np.where(np.isnan(p_ref) & np.isnan(p_nat), 0.0, np.abs(p_nat - p_ref))
    dp = np.where(np.isnan(dp), np.inf, dp)
    ds = np.where(np.isnan(s_ref) & np.isnan(s_nat), 0.0, np.abs(s_nat - s_ref))
    ds = np.where(np.isnan(ds), np.inf, ds)

    produces_probability = bool(getattr(model, "produces_probability", True))
    if produces_probability:
        score_ok = bool(np.all(ds <= SCORE_ABS_TOL))
    else:  # autoencoder error: relative
        rel = ds / np.maximum(np.abs(s_ref), 1e-12)
        score_ok = bool(np.all(rel <= AE_REL_TOL))

    over = dp > PROB_ABS_TOL
    explained = np.zeros(len(dp), dtype=bool)
    if over.any():  # ADR-0019 §3: the calibrator alone must account for the difference
        p_cal = reference.calibrator.predict(s_nat[over])
        explained[over] = (np.abs(p_cal - p_nat[over]) <= CALIBRATOR_AGREEMENT) & (
            ds[over] <= SCORE_ABS_TOL
        )
    share_within = float(np.mean(~over)) if len(dp) else 1.0
    prob_ok = share_within >= PROB_MIN_SHARE_WITHIN and bool(np.all(explained[over]))

    d_ref = reference.decide(p_ref, X32)
    d_nat = reference.decide(np.where(np.isnan(p_nat), p_ref, p_nat), X32)
    flips = np.flatnonzero(d_ref != d_nat)
    policy = getattr(reference, "policy", None)
    if policy is not None:
        thresholds = np.array([policy.decline_threshold, policy.review_threshold])
    else:
        thresholds = np.array([reference.thresholds["0.001"], reference.thresholds["0.01"]])
    near = (
        np.min(np.abs(p_ref[flips, None] - thresholds[None, :]), axis=1) <= dp[flips]
        if len(flips)
        else np.zeros(0, dtype=bool)
    )
    decisions_ok = bool(np.all(near))

    out: dict[str, Any] = {
        "rows": len(X32),
        "score_max_abs_diff": float(ds.max()) if len(ds) else 0.0,
        "prob_max_abs_diff": float(dp.max()) if len(dp) else 0.0,
        "prob_share_within_tol": round(share_within, 6),
        "prob_rows_over_tol": int(over.sum()),
        "prob_rows_over_tol_explained": int(explained[over].sum()),
        "nan_mismatch_rows": int((~same_nan).sum()),
        "decision_flips": len(flips),
        "decision_flips_at_threshold": int(near.sum()),
        "passed": bool(score_ok and prob_ok and decisions_ok and same_nan.all()),
    }
    bases_ok = True
    if isinstance(model, StackedEnsemble):  # the §3 tolerances apply to each base too
        bases_ok = _check_bases(model, engine, X32, out)
        out["passed"] = bool(out["passed"] and bases_ok)
    if not out["passed"]:
        out["failed"] = [
            k
            for k, ok in (
                ("score", score_ok),
                ("probability", prob_ok),
                ("decisions", decisions_ok),
                ("nan", bool(same_nan.all())),
                ("bases", bases_ok),
            )
            if not ok
        ]
    return out


def _check_bases(model: StackedEnsemble, engine: Any, X32: Array, out: dict[str, Any]) -> bool:
    parts = engine.base_scores(X32)
    ok = True
    out["base_max_abs_diff"] = {}
    for i, (name, m) in enumerate(model.bases.items()):
        ref = np.asarray(m.score(X32), dtype=np.float64)
        diff = _max_abs(parts[:, i], ref)
        out["base_max_abs_diff"][name] = diff
        if m.produces_probability:
            ok &= diff <= SCORE_ABS_TOL
        else:
            rel = np.abs(parts[:, i] - ref) / np.maximum(np.abs(ref), 1e-12)
            out.setdefault("base_max_rel_diff", {})[name] = float(rel.max())
            ok &= bool(np.all(rel <= AE_REL_TOL))
    return ok


# --------------------------------------------------------------------------- serving
@dataclass
class NativeScorer:
    """A Scorer whose probabilities come from ``rp_native``; everything else from the bundle."""

    reference: Any  # riskpulse.ml.scorer.Scorer
    engine: Any = field(repr=False)
    self_check: dict[str, Any] = field(default_factory=dict)

    engine_name: str = "native"

    @property
    def model(self) -> Any:
        return self.reference.model

    @property
    def features(self) -> tuple[str, ...]:
        f: tuple[str, ...] = self.reference.features
        return f

    @property
    def thresholds(self) -> dict[str, float]:
        t: dict[str, float] = self.reference.thresholds
        return t

    @property
    def policy(self) -> Any:
        return self.reference.policy

    @property
    def calibrator(self) -> Any:
        return self.reference.calibrator

    @property
    def feature_spec_version(self) -> str:
        return str(getattr(self.reference, "feature_spec_version", ""))

    def single_threaded(self) -> NativeScorer:
        self.reference.single_threaded()
        return self

    def predict_proba(self, X: Array) -> NDArray[np.float64]:
        if np.asarray(X).dtype != np.float32:
            raise TypeError("native scoring takes float32 feature rows, as serving produces")
        out: NDArray[np.float64] = self.engine.predict(np.ascontiguousarray(X))
        return out

    def decide(self, p: Array, X: Array | None = None) -> NDArray[np.int8]:
        out: NDArray[np.int8] = self.reference.decide(p, X)
        return out


def build_engine(blob: bytes) -> Any:
    """Parse a blob with the installed engine (raises if the extra is not installed)."""
    if _Engine is None:
        raise UnsupportedModelError("riskpulse-native is not installed (uv sync --extra native)")
    return _Engine.from_bytes(blob)


def compile_native(scorer: Any) -> tuple[Any, dict[str, Any]]:
    """Build the engine for ``scorer`` and run the load-time self-check; raises on failure."""
    if _Engine is None:
        raise UnsupportedModelError("riskpulse-native is not installed (uv sync --extra native)")
    if _ENGINE_FORMAT != FORMAT_VERSION:
        raise UnsupportedModelError(
            f"riskpulse-native speaks format {_ENGINE_FORMAT}, the exporter {FORMAT_VERSION}"
        )
    blob, codes = export(scorer)
    engine = _Engine.from_bytes(blob)
    check = parity(scorer, engine, probe_rows(mcc_codes=codes))
    if not check["passed"]:
        raise ParityError(f"load-time self-check failed: {check}")
    return engine, {"blob_bytes": len(blob), "self_check": check}


def select_engine(scorer: Any, mode: EngineMode = "auto") -> tuple[Any, dict[str, Any]]:
    """The scorer serving should use, and a report of how it was chosen (ADR-0019 §5)."""
    if mode == "python":
        return scorer, {"engine": "python", "mode": mode, "reason": "configured"}
    try:
        engine, info = compile_native(scorer)
    except (UnsupportedModelError, ParityError, ValueError, KeyError, AttributeError) as e:
        if mode == "native":
            raise
        log.warning("native_engine_unavailable", reason=str(e)[:300])
        return scorer, {"engine": "python", "mode": mode, "reason": str(e)[:300]}
    native = NativeScorer(scorer, engine, info["self_check"])
    return native, {"engine": "native", "mode": mode, **info}


# --------------------------------------------------------------------------- offline parity
def parity_chunked(reference: Any, engine: Any, X: Array, chunk: int = 65_536) -> dict[str, Any]:
    """:func:`parity` over many rows, in chunks to bound memory, with the results combined."""
    parts = [parity(reference, engine, X[i : i + chunk]) for i in range(0, len(X), chunk)]
    rows = sum(p["rows"] for p in parts)
    over = sum(p["prob_rows_over_tol"] for p in parts)
    explained = sum(p["prob_rows_over_tol_explained"] for p in parts)
    share = 1.0 - over / rows if rows else 1.0
    out: dict[str, Any] = {
        "rows": rows,
        "chunks": len(parts),
        "score_max_abs_diff": max(p["score_max_abs_diff"] for p in parts),
        "prob_max_abs_diff": max(p["prob_max_abs_diff"] for p in parts),
        "prob_share_within_tol": round(share, 7),
        "prob_rows_over_tol": over,
        "prob_rows_over_tol_explained": explained,
        "nan_mismatch_rows": sum(p["nan_mismatch_rows"] for p in parts),
        "decision_flips": sum(p["decision_flips"] for p in parts),
        "decision_flips_at_threshold": sum(p["decision_flips_at_threshold"] for p in parts),
    }
    for key in ("base_max_abs_diff", "base_max_rel_diff"):
        if key in parts[0]:
            out[key] = {n: max(p[key][n] for p in parts) for n in parts[0][key]}
    # The share criterion is judged on all rows together; every other check per chunk.
    per_chunk = all(set(p.get("failed", [])) <= {"probability"} for p in parts)
    out["passed"] = bool(
        per_chunk and share >= PROB_MIN_SHARE_WITHIN and explained == over and over <= rows
    )
    out["tolerances"] = {
        "score_abs": SCORE_ABS_TOL,
        "autoencoder_rel": AE_REL_TOL,
        "probability_abs": PROB_ABS_TOL,
        "probability_min_share_within": PROB_MIN_SHARE_WITHIN,
        "calibrator_agreement": CALIBRATOR_AGREEMENT,
    }
    return out
