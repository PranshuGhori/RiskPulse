# syntax=docker/dockerfile:1.7
# RiskPulse service image: simulator, bootstrap job, and the streaming services (T2
# aggregator, scorer with the rp_native engine, persistence writer).
# Multi-stage: dependencies are resolved from uv.lock in a builder stage, and the runtime
# stage gets only the virtualenv, running as a non-root user.

ARG PYTHON_VERSION=3.12

FROM ghcr.io/astral-sh/uv:0.14 AS uv

FROM python:${PYTHON_VERSION}-slim-bookworm AS builder
COPY --from=uv /uv /usr/local/bin/uv
# A C++20 compiler for the rp_native extension (ADR-0019). Builder stage only: the module
# links libstdc++ statically, so the runtime image needs no compiler runtime.
RUN apt-get update \
 && apt-get install -y --no-install-recommends g++ \
 && rm -rf /var/lib/apt/lists/*
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    UV_PROJECT_ENVIRONMENT=/opt/venv
WORKDIR /src
# Third-party dependencies first, for layer caching. The ml extra (scikit-learn) loads the
# model bundles; native is the inference engine; serve is the model-tier HTTP contract
# (ADR-0029). Spark, TensorFlow and boto3 stay out of the image.
RUN --mount=type=cache,target=/root/.cache/uv \
    --mount=type=bind,source=uv.lock,target=uv.lock \
    --mount=type=bind,source=pyproject.toml,target=pyproject.toml \
    uv sync --frozen --no-dev --extra ml --extra native --extra serve --no-install-project \
        --no-install-package riskpulse-native
COPY pyproject.toml uv.lock README.md LICENSE ./
COPY native ./native
COPY src ./src
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --extra ml --extra native --extra serve --no-editable \
 && /opt/venv/bin/python -c "import riskpulse_native, riskpulse.ml.native as n; assert n.available()"

FROM python:${PYTHON_VERSION}-slim-bookworm AS runtime
LABEL org.opencontainers.image.title="riskpulse" \
      org.opencontainers.image.description="Real-time fraud detection platform" \
      org.opencontainers.image.licenses="MIT"
# /app/state: service state such as the T2 checkpoint. A named volume mounted there inherits
# this directory's owner, so the non-root user can write to it.
RUN groupadd --system --gid 10001 riskpulse \
 && useradd --system --uid 10001 --gid riskpulse --home /app riskpulse \
 && mkdir -p /app/state && chown riskpulse:riskpulse /app/state
COPY --from=builder /opt/venv /opt/venv
COPY configs /app/configs
ENV PATH="/opt/venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    RISKPULSE_OBSERVABILITY__LOG_JSON=true
WORKDIR /app
USER riskpulse
ENTRYPOINT ["riskpulse"]
CMD ["--help"]

# SageMaker bring-your-own-container target (ADR-0029): `docker run IMAGE serve` answers
# /ping and /invocations on port 8080 from the artifact in /opt/ml/model; `train` runs the
# retraining controller's decision step on /opt/ml/input/data/features.
#   docker build --target sagemaker -t riskpulse-sagemaker .
FROM runtime AS sagemaker
# CloudWatch reads one JSON object per line; INFO keeps per-request debug lines out.
ENV RISKPULSE_OBSERVABILITY__LOG_JSON=true \
    RISKPULSE_OBSERVABILITY__LOG_LEVEL=INFO
EXPOSE 8080
ENTRYPOINT ["riskpulse-sagemaker"]
CMD ["serve"]
