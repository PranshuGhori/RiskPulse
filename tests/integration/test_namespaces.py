"""Namespace retirement against live Redis (OI-23): only the named namespace is touched."""

from __future__ import annotations

import uuid

import pytest
import redis

from riskpulse.config.settings import Settings
from riskpulse.online import keys
from riskpulse.online.namespaces import PurgeRefusedError, inventory, purge
from riskpulse.online.t1 import STATE_TTL_MS


def test_purge_deletes_one_retired_namespace_and_nothing_else(settings: Settings) -> None:
    r = redis.Redis.from_url(settings.redis.url)
    run = uuid.uuid4().hex[:8]
    retired, neighbour = f"0-retired-{run}", f"0-retired-{run}x"  # a prefix of the other
    for ns in (retired, neighbour):
        for i in range(25):
            r.set(keys.card_state(f"C{i}", ns), b"x", px=STATE_TTL_MS)  # as the T1 script does
            r.set(keys.seen(f"C{i}", f"t{i}", ns), b"y", px=600_000)
    try:
        stats = inventory(r, f"rp:0-retired-{run}*")
        assert stats[retired].keys == stats[neighbour].keys == 50
        assert stats[retired].kinds == {"t1": 25, "seen": 25}
        assert (stats[retired].newest_write_age_s or 0) < 60
        with pytest.raises(PurgeRefusedError, match="written"):  # just now: maybe in use
            purge(r, retired, execute=True)
        dry = purge(r, retired, min_idle_s=0)
        assert dry["deleted"] == 0
        assert inventory(r, f"rp:0-retired-{run}*")[retired].keys == 50
        done = purge(r, retired, execute=True, min_idle_s=0)
        assert (done["deleted"], done["remaining"]) == (50, 0)
        assert inventory(r, f"rp:0-retired-{run}*")[neighbour].keys == 50
    finally:
        for ns in (retired, neighbour):
            for k in r.scan_iter(match=f"rp:{ns}:*"):
                r.delete(k)
