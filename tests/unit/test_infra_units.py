"""Unit tests for settings, topic specs and the migration runner (no live services)."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

from riskpulse.config.settings import Environment, get_settings
from riskpulse.infra.topics import ALL_TOPICS, TXN_RAW
from riskpulse.storage.migrations import (
    MigrationChecksumError,
    apply_migrations,
    keyspace_cql,
    load_migrations,
    split_statements,
)


def test_settings_env_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RISKPULSE_ENV", "ci")
    monkeypatch.setenv("RISKPULSE_KAFKA__BOOTSTRAP_SERVERS", "broker:19092")
    monkeypatch.setenv("RISKPULSE_CASSANDRA__CONTACT_POINTS", '["a", "b"]')
    s = get_settings()
    assert s.env is Environment.CI
    assert s.kafka.bootstrap_servers == "broker:19092"
    assert s.cassandra.contact_points == ["a", "b"]


def test_topic_specs() -> None:
    names = [t.name for t in ALL_TOPICS]
    assert len(names) == len(set(names))
    assert TXN_RAW.key == "card_id"  # per-card ordering is a design invariant (ARCHITECTURE §2)
    assert TXN_RAW.config(3)["min.insync.replicas"] == "2"
    assert TXN_RAW.config(1)["min.insync.replicas"] == "1"


def test_split_statements_drops_comments() -> None:
    cql = (
        "-- header\nCREATE TABLE a (x int PRIMARY KEY);\n"
        "// note\nCREATE TABLE b (y int PRIMARY KEY);\n"
    )
    assert split_statements(cql) == (
        "CREATE TABLE a (x int PRIMARY KEY)",
        "CREATE TABLE b (y int PRIMARY KEY)",
    )


def test_packaged_migrations_are_ordered_and_idempotent() -> None:
    migs = load_migrations()
    assert [m.version for m in migs] == sorted(m.version for m in migs)
    for m in migs:
        for stmt in m.statements:
            assert "IF NOT EXISTS" in stmt.upper(), f"{m.name}: statement must be idempotent"


def test_keyspace_cql() -> None:
    assert "SimpleStrategy" in keyspace_cql("riskpulse", 1, None)
    assert "'dc1': 3" in keyspace_cql("riskpulse", 3, "dc1")
    with pytest.raises(ValueError, match="invalid keyspace"):
        keyspace_cql("bad; DROP", 1, None)


class FakeSession:
    def __init__(self, applied: list[Any] | None = None) -> None:
        self.statements: list[str] = []
        self.applied = applied or []

    def execute(self, stmt: str, params: Any = None) -> list[Any]:
        self.statements.append(stmt)
        return self.applied if stmt.startswith("SELECT * FROM schema_migrations") else []

    def set_keyspace(self, ks: str) -> None:
        self.keyspace = ks


def test_apply_migrations_fresh_then_noop() -> None:
    fresh = FakeSession()
    applied = apply_migrations(fresh, "riskpulse", 1, "dc1")
    assert applied == [m.name for m in load_migrations()]

    already = [SimpleNamespace(version=m.version, checksum=m.checksum) for m in load_migrations()]
    assert apply_migrations(FakeSession(already), "riskpulse", 1, "dc1") == []


def test_apply_migrations_detects_edited_migration() -> None:
    tampered = [SimpleNamespace(version=m.version, checksum="0" * 64) for m in load_migrations()]
    with pytest.raises(MigrationChecksumError):
        apply_migrations(FakeSession(tampered), "riskpulse", 1, "dc1")
