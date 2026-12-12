"""The model-tier HTTP contract (ADR-0029): what ``/invocations`` accepts and returns.

The container serves the *model tier*: callers send feature rows built under the feature
spec the bundle was trained on, and get back the calibrated score and the decision of the
bundle's own policy. Online feature computation (Redis, T1/T2) stays with the caller. The
same request shape is used by every :mod:`~riskpulse.serving.backend`, so in-process, local
HTTP and SageMaker scoring are interchangeable and comparable.

Validation is strict, because a wrong row silently scored is the failure that matters:
the feature spec must match the bundle's, every row must have exactly ``N_FEATURES``
finite values, and a request may carry at most ``MAX_ROWS`` rows.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field

from riskpulse.features.spec import FEATURE_SPEC_VERSION, N_FEATURES
from riskpulse.ml.decision import APPROVE, DECLINE, REVIEW

CONTENT_TYPE = "application/json"
MAX_ROWS = 1_000
DECISIONS = {APPROVE: "approve", REVIEW: "review", DECLINE: "decline"}


class ContractError(ValueError):
    """A request that breaks the contract: the caller's fault, answered with HTTP 4xx."""

    def __init__(self, message: str, status: int = 400) -> None:
        super().__init__(message)
        self.status = status


class ScoreRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    feature_spec_version: str
    instances: list[list[float]] = Field(min_length=1)


class Prediction(BaseModel):
    score: float
    decision: str


class ScoreResponse(BaseModel):
    model_version: str
    feature_spec_version: str
    engine: str
    predictions: list[Prediction]


def rows_of(req: ScoreRequest, spec: str = FEATURE_SPEC_VERSION) -> NDArray[np.float32]:
    """The request's rows as the float32 matrix the scorers take, or a :class:`ContractError`."""
    if req.feature_spec_version != spec:
        raise ContractError(
            f"feature spec {req.feature_spec_version} does not match the model's {spec}", 409
        )
    if len(req.instances) > MAX_ROWS:
        raise ContractError(f"{len(req.instances)} rows > {MAX_ROWS} per request", 413)
    bad = [i for i, r in enumerate(req.instances) if len(r) != N_FEATURES]
    if bad:
        raise ContractError(f"rows {bad[:5]} do not have {N_FEATURES} features")
    X = np.asarray(req.instances, dtype=np.float32)
    if not np.isfinite(X).all():
        raise ContractError("non-finite feature values")
    return X


def response(
    p: NDArray[Any], codes: NDArray[Any], model_version: str, engine: str
) -> ScoreResponse:
    return ScoreResponse(
        model_version=model_version,
        feature_spec_version=FEATURE_SPEC_VERSION,
        engine=engine,
        predictions=[
            Prediction(score=float(s), decision=DECISIONS[int(c)])
            for s, c in zip(p, codes, strict=True)
        ],
    )


def request_body(X: NDArray[Any], spec: str = FEATURE_SPEC_VERSION) -> bytes:
    """The JSON body a backend sends for ``X`` (float32 rows, exactly as scorers see them)."""
    import orjson  # noqa: PLC0415

    rows = np.asarray(X, dtype=np.float32).astype(np.float64)  # float32 values, exact in JSON
    return orjson.dumps({"feature_spec_version": spec, "instances": rows.tolist()})
