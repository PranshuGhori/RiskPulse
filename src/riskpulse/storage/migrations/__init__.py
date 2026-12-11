"""Forward-only, checksummed CQL migrations.

Cassandra has no transactional DDL, so this runner keeps its guarantees deliberately simple:

* Migrations are ``NNNN_name.cql`` files, applied in numeric order, each exactly once.
* Every statement must be idempotent (``IF NOT EXISTS``), so re-running a migration that
  failed part-way through is safe.
* The SHA-256 checksum of every applied file is recorded. If an applied file is later edited,
  the runner refuses to continue rather than let environments diverge silently.
* The keyspace is created in code, because its replication settings depend on the
  environment (SimpleStrategy with RF 1 locally, NetworkTopologyStrategy with RF 3 in
  production).
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from importlib import resources
from typing import Any

from riskpulse.observability.logging import get_logger

log = get_logger(__name__)

_NAME_RE = re.compile(r"^(\d{4})_[a-z0-9_]+\.cql$")


@dataclass(frozen=True, slots=True)
class Migration:
    version: int
    name: str
    checksum: str
    statements: tuple[str, ...]


class MigrationChecksumError(RuntimeError):
    pass


def split_statements(cql: str) -> tuple[str, ...]:
    """Split a CQL script into statements, dropping ``--`` and ``//`` line comments."""
    lines = []
    for line in cql.splitlines():
        stripped = line.strip()
        if stripped.startswith(("--", "//")):
            continue
        lines.append(line)
    body = "\n".join(lines)
    return tuple(s.strip() for s in body.split(";") if s.strip())


def load_migrations() -> list[Migration]:
    pkg = resources.files(__name__)
    migrations = []
    for entry in pkg.iterdir():
        match = _NAME_RE.match(entry.name)
        if not match:
            continue
        text = entry.read_text(encoding="utf-8")
        migrations.append(
            Migration(
                version=int(match.group(1)),
                name=entry.name,
                checksum=hashlib.sha256(text.encode()).hexdigest(),
                statements=split_statements(text),
            )
        )
    migrations.sort(key=lambda m: m.version)
    versions = [m.version for m in migrations]
    if len(set(versions)) != len(versions):
        raise ValueError(f"duplicate migration versions: {versions}")
    return migrations


def keyspace_cql(keyspace: str, replication_factor: int, local_dc: str | None) -> str:
    if not re.fullmatch(r"[a-z_][a-z0-9_]{0,47}", keyspace):
        raise ValueError(f"invalid keyspace name: {keyspace!r}")
    if replication_factor == 1 or local_dc is None:
        repl = f"{{'class': 'SimpleStrategy', 'replication_factor': {replication_factor}}}"
    else:
        repl = f"{{'class': 'NetworkTopologyStrategy', '{local_dc}': {replication_factor}}}"
    return f"CREATE KEYSPACE IF NOT EXISTS {keyspace} WITH replication = {repl}"


def apply_migrations(
    session: Any, keyspace: str, replication_factor: int, local_dc: str
) -> list[str]:
    """Apply pending migrations on a connected ``cassandra.cluster.Session``.

    Returns the names of the migrations applied in this run.
    """
    session.execute(
        keyspace_cql(keyspace, replication_factor, local_dc if replication_factor > 1 else None)
    )
    session.set_keyspace(keyspace)
    session.execute(
        "CREATE TABLE IF NOT EXISTS schema_migrations ("
        "version int PRIMARY KEY, name text, checksum text, applied_at timestamp)"
    )
    applied = {row.version: row for row in session.execute("SELECT * FROM schema_migrations")}

    newly_applied = []
    for mig in load_migrations():
        prior = applied.get(mig.version)
        if prior is not None:
            if prior.checksum != mig.checksum:
                raise MigrationChecksumError(
                    f"{mig.name} was modified after being applied "
                    f"(recorded {prior.checksum[:12]}, now {mig.checksum[:12]})"
                )
            continue
        for stmt in mig.statements:
            session.execute(stmt)
        session.execute(
            "INSERT INTO schema_migrations (version, name, checksum, applied_at) "
            "VALUES (%s, %s, %s, toTimestamp(now()))",
            (mig.version, mig.name, mig.checksum),
        )
        log.info("migration_applied", migration=mig.name)
        newly_applied.append(mig.name)
    return newly_applied
