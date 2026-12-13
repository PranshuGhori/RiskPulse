"""Redis namespace inventory and retirement (ADR-0031, OI-23).

Every online key starts with ``rp:<namespace>:`` (:mod:`riskpulse.online.keys`). The
namespace is the feature-spec version, optionally followed by ``/<suffix>`` for an isolated
run (tests, chaos scenarios, benchmarks). A spec change starts a new namespace, so the old
one is never read again, but its keys stay until their TTLs expire (T2 entities: 35 days).

:func:`purge` deletes one namespace. It refuses when:

* it is the serving namespace (the current spec version, without a suffix);
* a key was **written** within ``min_idle_s``. Card state and T2 entities are rewritten
  with a fixed TTL on every update, so ``TTL - PTTL`` is the age of the newest write. This
  survives a Redis restart;
* a key was **read or written** within ``min_idle_s`` according to ``OBJECT IDLETIME``.
  A restart resets idle times, so this check applies only once Redis has been up for
  ``min_idle_s``. The report says when it was skipped.

It is a dry run unless ``execute=True``. The scan and the deletion use only the
namespace's exact prefix, and ``UNLINK`` frees memory off Redis's main thread.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from typing import Any

import redis

from riskpulse.features.spec import FEATURE_SPEC_VERSION
from riskpulse.online import keys
from riskpulse.online.t1 import STATE_TTL_MS
from riskpulse.online.t2 import ENTITY_TTL_MS

SCAN_COUNT = 5_000
SAMPLE_EVERY = 200  # MEMORY USAGE on one key in this many: an estimate, not a full walk
WRITE_TTL_MS = {"t1": STATE_TTL_MS, "t2": ENTITY_TTL_MS}  # kinds rewritten with a fixed TTL


@dataclass
class NamespaceStats:
    namespace: str
    keys: int = 0
    kinds: dict[str, int] = field(default_factory=dict)  # t1, seen, dec, t2, ...
    min_idle_s: int | None = None  # OBJECT IDLETIME of the most recently used key
    newest_write_age_s: float | None = None  # from the TTLs of t1 and t2 keys
    sampled_bytes: int = 0
    sampled_keys: int = 0

    @property
    def est_bytes(self) -> int:
        return round(self.sampled_bytes / self.sampled_keys * self.keys) if self.sampled_keys else 0

    @property
    def serving(self) -> bool:
        return self.namespace == FEATURE_SPEC_VERSION

    def to_dict(self) -> dict[str, Any]:
        return {**asdict(self), "est_bytes": self.est_bytes, "serving": self.serving}


def _glob(namespace: str) -> str:
    return re.sub(r"([*?\[\]\\])", r"\\\1", keys.prefix(namespace)) + "*"


def _namespace_of(key: str) -> str | None:
    parts = key.split(":", 2)
    return parts[1] if len(parts) == 3 and parts[0] == "rp" else None


def _kind(key: str) -> str:
    parts = key.split(":", 3)
    return parts[2] if len(parts) == 4 else "?"


def inventory(r: redis.Redis, match: str = "rp:*") -> dict[str, NamespaceStats]:
    """Every namespace under ``match``: key count, kinds, idle time, newest write, size."""
    out: dict[str, NamespaceStats] = {}
    batch: list[bytes] = []
    for raw in r.scan_iter(match=match, count=SCAN_COUNT):
        batch.append(raw)
        if len(batch) >= SCAN_COUNT:
            _measure(r, batch, out)
            batch = []
    if batch:
        _measure(r, batch, out)
    return out


def _measure(r: redis.Redis, batch: list[bytes], out: dict[str, NamespaceStats]) -> None:
    pipe = r.pipeline(transaction=False)
    for k in batch:
        pipe.object("idletime", k)
        pipe.pttl(k)
    sampled = batch[::SAMPLE_EVERY]
    for k in sampled:
        pipe.memory_usage(k)
    res = pipe.execute(raise_on_error=False)
    n = 2 * len(batch)
    for k, idle, pttl in zip(batch, res[0:n:2], res[1:n:2], strict=True):
        name = k.decode(errors="replace")
        ns = _namespace_of(name)
        if ns is None:
            continue
        st = out.setdefault(ns, NamespaceStats(ns))
        st.keys += 1
        kind = _kind(name)
        st.kinds[kind] = st.kinds.get(kind, 0) + 1
        if isinstance(idle, int):  # None: the key expired between SCAN and OBJECT
            st.min_idle_s = idle if st.min_idle_s is None else min(st.min_idle_s, idle)
        ttl = WRITE_TTL_MS.get(kind)
        if ttl is not None and isinstance(pttl, int) and pttl > 0:
            age = max(0.0, (ttl - pttl) / 1000)
            st.newest_write_age_s = (
                age if st.newest_write_age_s is None else min(st.newest_write_age_s, age)
            )
    for k, size in zip(sampled, res[n:], strict=True):
        ns = _namespace_of(k.decode(errors="replace"))
        if ns is not None and isinstance(size, int):
            out[ns].sampled_bytes += size
            out[ns].sampled_keys += 1


class PurgeRefusedError(RuntimeError):
    pass


def purge(
    r: redis.Redis, namespace: str, *, execute: bool = False, min_idle_s: int = 3_600
) -> dict[str, Any]:
    """Delete every key of ``namespace`` (dry run unless ``execute``). See the module doc."""
    if not namespace or ":" in namespace or "*" in namespace:
        raise PurgeRefusedError(f"not a namespace: {namespace!r}")
    if namespace == FEATURE_SPEC_VERSION:
        raise PurgeRefusedError(f"{namespace} is the serving namespace (feature spec in use)")
    before = inventory(r, _glob(namespace)).get(namespace, NamespaceStats(namespace))
    age = before.newest_write_age_s
    if age is not None and age < min_idle_s:
        raise PurgeRefusedError(
            f"{namespace}: written {age:.0f} s ago (< {min_idle_s} s); something may still use it"
        )
    uptime = int(r.info("server")["uptime_in_seconds"])
    idle_checked = uptime >= min_idle_s
    if idle_checked and before.min_idle_s is not None and before.min_idle_s < min_idle_s:
        raise PurgeRefusedError(
            f"{namespace}: a key was used {before.min_idle_s} s ago (< {min_idle_s} s); "
            "something may still use it"
        )
    report: dict[str, Any] = {
        "namespace": namespace, "serving_namespace": FEATURE_SPEC_VERSION,
        "before": before.to_dict(), "min_idle_s": min_idle_s,
        "idle_check": "applied" if idle_checked
        else f"skipped: Redis restarted {uptime} s ago, idle times were reset",
        "executed": execute, "deleted": 0,
    }  # fmt: skip
    if not execute:
        return report
    deleted = 0
    chunk: list[bytes] = []
    for k in r.scan_iter(match=_glob(namespace), count=SCAN_COUNT):
        chunk.append(k)
        if len(chunk) >= 1_000:
            deleted += int(r.unlink(*chunk))
            chunk = []
    if chunk:
        deleted += int(r.unlink(*chunk))
    report["deleted"] = deleted
    report["remaining"] = sum(1 for _ in r.scan_iter(match=_glob(namespace), count=SCAN_COUNT))
    return report
