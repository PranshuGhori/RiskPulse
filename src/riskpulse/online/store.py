"""Online feature store client: T0 + T1 + T2 for a micro-batch in one Redis round trip.

The pipeline holds, in order:

1. ``GET`` of the T2 watermark (first, so the published boundary is never over-claimed),
2. one ``EVALSHA`` of the T1 script per transaction (in arrival order, so two transactions
   of the same card in one batch see each other exactly as in the reference),
3. ``GET`` of each transaction's T2 entity keys.

Features are then computed with the reference engine's own transforms.

After scoring, :meth:`OnlineFeatureStore.remember` stores each fresh decision's memo
(ADR-0032), so a redelivery re-emits it unchanged.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import redis
from redis.exceptions import NoScriptError

from riskpulse.features.engine import TxnIn, t0_features, t1_features, t2_features
from riskpulse.features.spec import FEATURE_SPEC_VERSION, PARAMS, FeatureParams
from riskpulse.online import keys, t1, t2
from riskpulse.online.memo import Memo


@dataclass(frozen=True, slots=True)
class OnlineFeatures:
    features: tuple[float, ...]
    duplicate: bool  # T1 returned the snapshot stored at first delivery
    t2: t2.T2Read
    memo: Memo | None = None  # the first delivery's decision, if it was stored (ADR-0032)


class OnlineFeatureStore:
    def __init__(
        self,
        client: redis.Redis,
        params: FeatureParams = PARAMS,
        spec: str = FEATURE_SPEC_VERSION,
        seen_ttl_ms: int = t1.SEEN_TTL_MS,
    ) -> None:
        self.r = client
        self.seen_ttl_ms = seen_ttl_ms
        self.p = params
        self.spec = spec
        self._src = t1.render_script(params)
        self.sha: str = self.r.script_load(self._src)

    def compute(self, txns: list[TxnIn]) -> list[OnlineFeatures]:
        if not txns:
            return []
        try:
            res = self._round_trip(txns)
        except NoScriptError:  # Redis restarted and lost its script cache
            self.sha = self.r.script_load(self._src)
            res = self._round_trip(txns)
        wm = t2.decode_watermark(res[0])
        n = len(txns)
        replies = res[1 : 1 + n]
        raws = iter(res[1 + n :])
        out = []
        for t, reply in zip(txns, replies, strict=True):
            snap, dup, raw_memo = t1.parse_reply(reply)
            ent = [next(raws) if k else None for k in t2.entity_keys(t, self.spec)]
            read = t2.assemble(t, wm, ent)
            feats = (
                *t0_features(t),
                *t1_features(t, snap, self.p),
                *t2_features(read.values, self.p),
            )
            memo = Memo.decode(raw_memo) if raw_memo is not None else None
            out.append(OnlineFeatures(feats, dup, read, memo))
        return out

    def remember(self, txns: list[TxnIn], memos: list[Memo]) -> None:
        """Store decision memos, first one wins (``NX``), with the de-dup key's TTL."""
        if not txns:
            return
        pipe = self.r.pipeline(transaction=False)
        for t, memo in zip(txns, memos, strict=True):
            pipe.set(
                keys.decision(t.card, t.txn_id, self.spec), memo.encode(),
                px=self.seen_ttl_ms, nx=True,
            )  # fmt: skip
        pipe.execute(raise_on_error=True)

    def _round_trip(self, txns: list[TxnIn]) -> list[Any]:
        pipe = self.r.pipeline(transaction=False)
        pipe.get(keys.t2_watermark(self.spec))
        for t in txns:
            args = t1.script_args(t, self.seen_ttl_ms)
            pipe.evalsha(self.sha, 3, *t1.script_keys(t, self.spec), *args)
        for t in txns:
            for k in t2.entity_keys(t, self.spec):
                if k:
                    pipe.get(k)
        result: list[Any] = pipe.execute(raise_on_error=True)
        return result


def publish_t2(
    client: redis.Redis,
    writes: dict[str, bytes],
    watermark: int | None,
    spec: str = FEATURE_SPEC_VERSION,
    chunk: int = 2_000,
) -> None:
    """Write entity versions, then advance the watermark (in that order)."""
    items = list(writes.items())
    for i in range(0, len(items), chunk):
        pipe = client.pipeline(transaction=False)
        for k, v in items[i : i + chunk]:
            pipe.set(k, v, px=t2.ENTITY_TTL_MS)
        pipe.execute()
    if watermark is not None:
        client.set(keys.t2_watermark(spec), watermark)


def reset_watermark(
    client: redis.Redis, watermark: int | None, spec: str = FEATURE_SPEC_VERSION
) -> None:
    """On aggregator restart: move the watermark back to the checkpoint (conservative)."""
    if watermark is None:
        client.delete(keys.t2_watermark(spec))
    else:
        client.set(keys.t2_watermark(spec), watermark)
