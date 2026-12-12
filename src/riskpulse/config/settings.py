"""Typed runtime settings.

All configuration comes from environment variables prefixed with ``RISKPULSE_``, using ``__``
as the nesting delimiter, for example ``RISKPULSE_KAFKA__BOOTSTRAP_SERVERS=broker:9092``.
A ``.env`` file in the working directory is also read. Defaults target the local docker
compose stack, so a fresh checkout works without any configuration.
"""

from __future__ import annotations

from enum import StrEnum
from functools import lru_cache
from typing import Literal

from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Environment(StrEnum):
    LOCAL = "local"
    TEST = "test"
    CI = "ci"
    AWS = "aws"


class KafkaSettings(BaseModel):
    bootstrap_servers: str = "localhost:9092"
    # 1 on the single-broker dev stack; 3 in any real deployment (see ARCHITECTURE §10).
    replication_factor: int = Field(default=1, ge=1)
    client_id: str = "riskpulse"


class RedisSettings(BaseModel):
    url: str = "redis://localhost:6379/0"
    socket_timeout_s: float = Field(default=0.25, gt=0)
    # How long a transaction's de-dup snapshot is kept (wall clock). ADR-0006's 24 h replay
    # window by default. Redis memory grows as rate x window (ADR-0031): size Redis for it,
    # or shorten it where redelivery is bounded by consumer restarts.
    dedupe_window_s: float = Field(default=86_400.0, gt=0)


class CassandraSettings(BaseModel):
    contact_points: list[str] = Field(default_factory=lambda: ["localhost"])
    port: int = 9042
    keyspace: str = "riskpulse"
    local_dc: str = "dc1"
    # Replication is environment-specific, so it lives in config, not in migration files.
    replication_factor: int = Field(default=1, ge=1)
    connect_timeout_s: float = 10.0
    request_timeout_s: float = 10.0
    # ONE on the single-node dev stack; LOCAL_QUORUM with RF=3 in production (ARCHITECTURE §7).
    consistency: str = Field(default="LOCAL_ONE", pattern=r"^(ONE|LOCAL_ONE|LOCAL_QUORUM|QUORUM)$")


class ObservabilitySettings(BaseModel):
    log_level: str = "INFO"
    log_json: bool = False
    metrics_port: int | None = None


class ScoringSettings(BaseModel):
    # ADR-0019 §5: auto = native when it compiles and passes the load-time self-check,
    # otherwise Python; native = fail startup instead of falling back; python = reference.
    engine: Literal["auto", "native", "python"] = "auto"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="RISKPULSE_",
        env_nested_delimiter="__",
        env_file=".env",
        extra="ignore",
    )

    env: Environment = Environment.LOCAL
    kafka: KafkaSettings = Field(default_factory=KafkaSettings)
    redis: RedisSettings = Field(default_factory=RedisSettings)
    cassandra: CassandraSettings = Field(default_factory=CassandraSettings)
    observability: ObservabilitySettings = Field(default_factory=ObservabilitySettings)
    scoring: ScoringSettings = Field(default_factory=ScoringSettings)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Process-wide settings singleton (call ``get_settings.cache_clear()`` in tests)."""
    return Settings()
