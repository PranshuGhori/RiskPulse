# syntax=docker/dockerfile:1.7
# RiskPulse service image: simulator, bootstrap job and (later) scoring services.
# Multi-stage: dependencies are resolved from uv.lock in a builder stage, and the runtime
# stage gets only the virtualenv, running as a non-root user.

ARG PYTHON_VERSION=3.12

FROM ghcr.io/astral-sh/uv:0.11 AS uv

FROM python:${PYTHON_VERSION}-slim-bookworm AS builder
COPY --from=uv /uv /usr/local/bin/uv
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    UV_PROJECT_ENVIRONMENT=/opt/venv
WORKDIR /src
# Dependencies first, for layer caching. Only core runtime deps: ml/spark extras are opt-in.
RUN --mount=type=cache,target=/root/.cache/uv \
    --mount=type=bind,source=uv.lock,target=uv.lock \
    --mount=type=bind,source=pyproject.toml,target=pyproject.toml \
    uv sync --frozen --no-dev --extra ml --no-install-project
COPY pyproject.toml uv.lock README.md LICENSE ./
COPY src ./src
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --extra ml --no-editable

FROM python:${PYTHON_VERSION}-slim-bookworm AS runtime
LABEL org.opencontainers.image.title="riskpulse" \
      org.opencontainers.image.description="Real-time fraud detection platform" \
      org.opencontainers.image.licenses="MIT"
RUN groupadd --system --gid 10001 riskpulse \
 && useradd --system --uid 10001 --gid riskpulse --home /app riskpulse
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
