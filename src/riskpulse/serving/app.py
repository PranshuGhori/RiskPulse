"""The model-tier HTTP service: SageMaker's ``GET /ping`` and ``POST /invocations`` (ADR-0029).

The model is loaded when the app is built, so a bundle that fails its checks stops the
container at start, before it can answer ``/ping`` and receive traffic.
"""

from __future__ import annotations

import time
from pathlib import Path

from fastapi import FastAPI, Request, Response
from fastapi.responses import JSONResponse
from pydantic import ValidationError

from riskpulse.ml.native import EngineMode
from riskpulse.observability.logging import get_logger
from riskpulse.serving.contract import (
    CONTENT_TYPE,
    ContractError,
    ScoreRequest,
    response,
    rows_of,
)
from riskpulse.serving.model import ServedModel

log = get_logger(__name__)


def create_app(model_dir: Path, engine: EngineMode = "auto") -> FastAPI:
    model = ServedModel.from_dir(model_dir, engine)
    log.info("model_served", bundle=model.bundle_id, engine=model.engine, dir=str(model_dir))
    app = FastAPI(title="riskpulse-model", docs_url=None, redoc_url=None, openapi_url=None)
    app.state.model = model

    @app.get("/ping")
    def ping() -> Response:
        return Response(status_code=200)

    @app.post("/invocations")
    async def invocations(request: Request) -> Response:
        ctype = request.headers.get("content-type", "").split(";")[0].strip()
        if ctype != CONTENT_TYPE:
            return _error(f"content type {ctype or 'none'} is not {CONTENT_TYPE}", 415)
        t0 = time.perf_counter()
        try:
            req = ScoreRequest.model_validate_json(await request.body())
            X = rows_of(req)
        except ValidationError as exc:
            return _error(f"invalid request: {exc.error_count()} error(s)", 400)
        except ContractError as exc:
            return _error(str(exc), exc.status)
        p, codes = model.score(X)
        out = response(p, codes, model.bundle_id, model.engine)
        log.debug("invocation", rows=len(X), ms=round(1e3 * (time.perf_counter() - t0), 3))
        return Response(out.model_dump_json(), media_type=CONTENT_TYPE)

    return app


def _error(message: str, status: int) -> JSONResponse:
    return JSONResponse({"error": message}, status_code=status)
