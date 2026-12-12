"""Model backends: one interface, three places the model can run (ARCHITECTURE §8, ADR-0029).

* :class:`InProcessBackend`: the bundle in this process (the streaming scorer's path).
* :class:`HttpBackend`: the model-tier container over HTTP, for example the SageMaker image
  run locally (``docker run IMAGE serve``).
* :class:`SageMakerBackend`: a SageMaker endpoint, through ``sagemaker-runtime``
  ``InvokeEndpoint``. It needs the ``aws`` extra and credentials, and an endpoint that
  costs money, so nothing in this repository creates one without an explicit request.

Every backend takes the same float32 rows and returns ``(scores, decision codes,
model_version)``. The HTTP body is the :mod:`~riskpulse.serving.contract` request, whose
float32 values survive JSON exactly, so remote scores can be compared bit for bit with
in-process ones.
"""

from __future__ import annotations

import http.client
from typing import Any, Protocol
from urllib.parse import urlsplit

import numpy as np
import orjson
from numpy.typing import NDArray

from riskpulse.serving.contract import CONTENT_TYPE, DECISIONS, request_body
from riskpulse.serving.model import ServedModel

CODES = {v: k for k, v in DECISIONS.items()}
Result = tuple[NDArray[np.float64], NDArray[np.int8], str]


class BackendError(RuntimeError):
    pass


class ModelBackend(Protocol):
    name: str

    def score(self, X: NDArray[np.float32]) -> Result: ...


def _parse(body: bytes) -> Result:
    out = orjson.loads(body)
    preds = out["predictions"]
    p = np.fromiter((x["score"] for x in preds), dtype=np.float64, count=len(preds))
    codes = np.fromiter((CODES[x["decision"]] for x in preds), dtype=np.int8, count=len(preds))
    return p, codes, str(out["model_version"])


class InProcessBackend:
    name = "in_process"

    def __init__(self, model: ServedModel) -> None:
        self.model = model

    def score(self, X: NDArray[np.float32]) -> Result:
        p, codes = self.model.score(X)
        return p, codes, self.model.bundle_id


class HttpBackend:
    """A persistent HTTP/1.1 connection to ``/invocations`` (no new dependency)."""

    name = "http"

    def __init__(self, url: str, timeout_s: float = 2.0) -> None:
        u = urlsplit(url)
        if u.scheme != "http" or not u.hostname:
            raise ValueError(f"unsupported URL {url!r}: http://host:port only (local container)")
        self.host, self.port, self.timeout_s = u.hostname, u.port or 80, timeout_s
        self._conn: http.client.HTTPConnection | None = None

    def _connection(self) -> http.client.HTTPConnection:
        if self._conn is None:
            self._conn = http.client.HTTPConnection(self.host, self.port, timeout=self.timeout_s)
        return self._conn

    def ping(self) -> bool:
        try:
            conn = self._connection()
            conn.request("GET", "/ping")
            resp = conn.getresponse()
            resp.read()
        except OSError:
            self.close()
            return False
        return resp.status == 200

    def score(self, X: NDArray[np.float32]) -> Result:
        conn = self._connection()
        try:
            conn.request(
                "POST", "/invocations", body=request_body(X), headers={"Content-Type": CONTENT_TYPE}
            )
            resp = conn.getresponse()
            body = resp.read()
        except OSError as exc:
            self.close()
            raise BackendError(f"model tier unreachable: {exc}") from exc
        if resp.status != 200:
            raise BackendError(f"model tier answered {resp.status}: {body[:300]!r}")
        return _parse(body)

    def close(self) -> None:
        if self._conn is not None:
            self._conn.close()
            self._conn = None


class SageMakerBackend:
    """``InvokeEndpoint`` on a SageMaker endpoint running the same image (ADR-0029)."""

    name = "sagemaker"

    def __init__(self, endpoint: str, *, client: Any = None, region: str | None = None) -> None:
        if client is None:
            import boto3  # noqa: PLC0415  (the aws extra; serving never imports it)

            client = boto3.client("sagemaker-runtime", region_name=region)
        self.endpoint, self.client = endpoint, client

    def score(self, X: NDArray[np.float32]) -> Result:
        resp = self.client.invoke_endpoint(
            EndpointName=self.endpoint, ContentType=CONTENT_TYPE, Accept=CONTENT_TYPE,
            Body=request_body(X),
        )  # fmt: skip
        return _parse(resp["Body"].read())
