# Known limitations

**What this is:** everything RiskPulse does not do, does not guarantee, or has not shown, as
of Phase 8 (2026-12-12).
- **Tracking:** each item points to where it is tracked: an open issue (OI) in
  [PLAN](PLAN.md#open-issues-before-final-completion), an ADR, or a result file.
- **Scope:** this file adds no new decisions; it collects them.
- **Order:** most consequential first.

## 1. What the evidence is

- **Simulated data.** Almost every model, policy and drift result comes from RiskPulse's own
  agent-based simulator ([ADR-0005](adr/0005-simulator-and-external-validation.md)).
  - The simulator encodes our assumptions about fraud. A model that learns them is
    evidence the pipeline works, not that it detects real fraud.
  - The fraud scenarios, drift schedule and label delays are all parameters we chose.
- **One public dataset.** ULB credit-card fraud was run (Phase 2b): PCA features, two days,
  no entities, so it validates the modelling code only, not the online features.
  - TabFormer and IEEE-CIS adapters are ready but unrun: they need manual downloads, and the
    project uses no one's Kaggle credentials (OI-3).
- **Labels.** Promotion decisions use operator-observable labels (owner's decision, OI-13).
  - On the simulator, 28 % of the ensemble's operator false positives were fraud that was
    never reported.
  - Real label noise is unknown.

## 2. Models and promotion policy

- **Retraining cannot yet recover from new fraud caught in the review band** (OI-15).
  - **Policy v3:** promoted nothing in 23 retrains under drift (ADR-0027).
  - **Policy v4:** fixed the primary-metric gate (G1) and was then validated on a fresh
    seed. It also promoted nothing ([ADR-0030](adr/0030-policy-v4-independent-validation.md)).
    - The review-route G1 passed: +0.098 review recall.
    - The non-inferiority gates the owner kept, G2b (decline) and G3 (PR-AUC), each failed
      by about half a point, and G7 blocked the next decision.
  - **Consequence:** a drifting champion stays in service. On the drift arm, mimicry review
    recall stayed at 0.03–0.07 for six weeks.
  - **Defaults:** policy v3, guard v1.
- **The default bake guard (v1) does not see under-flagging** (OI-16).
  - Thresholds ×2 and ×4 pass it.
  - Guard v2 catches both: ×2 at 160k rows and ×4 at 50k on fresh data. It is not the
    default, because no legitimate promotion happened during validation, so its false-
    rollback rate on fresh data is untested.
- **Thresholds on isotonic plateaus** (OI-17).
  - Under the default placement, up to about 20 % of rows can share the exact threshold
    score.
  - Max-margin placement fixes this, with weekly flag counts within one row of v3, but it is
    part of v4 and not the default.
- **The gates that block retrains.**
  - G7 at the decline level partly measures label completeness (OI-13).
  - Across ADR-0030's 22 policy-v3 retrains:
    - G3 (PR-AUC non-inferiority) failed 16 times and G1 15 times;
    - in 6, no candidate passed the serving gates.
- **Feature trends.** `card_log_devices` and `log_km_from_centroid` trend upward with
  device churn (OI-12). The warm-up inside the v3 training window is unmeasured (OI-10).
- **The ensemble overshot its FPR budget** in Phase 4: 1.18 % against 1 %, because of
  autoencoder input drift (ARCHITECTURE §11). The current v3 champion is an HGB.

## 3. Online path

- **A replay returns the same T0+T1 features, not necessarily the same score**
  ([ADR-0006 amendment](adr/0006-replay-safety.md#amendment-2026-12-12-phase-8-chaos-finding-what-a-replay-returns)).
  - **T2 is re-read on redelivery.** Within T2's 15-minute version retention it can only
    move from stale to exact. Beyond it the read is an approximation.
  - **Measured:** no decision changed in 39 redeliveries, but nothing guarantees it.
  - **Consumer contract:** the first `txn.scored` record per `txn_id` is the decision of
    record.
  - **Cassandra keeps the last record instead.** `scores_by_txn` is a plain upsert, so
    after a crash it can show a replay's score rather than the acted-on one (an audit gap).
  - **Fixes:** both have costs, and neither is adopted without the owner.
- **Redis capacity bounds throughput × de-dup window**
  ([ADR-0031](adr/0031-dedupe-window-and-redis-capacity.md)).
  - **Cost:** about 0.53 KB per transaction is kept for the de-dup window, 24 h by default.
  - **Local limits:** the 192 MB cap sustains about 5 tx/s over a day, or about 450k
    transactions in a burst.
  - **When it is full,** every transaction is scored by the T0-only degraded model. There
    are now alerts for this, but nothing routes them (§6).
  - **Production sizing** is a calculation from local measurements, not a tested deployment.
- **A feature-spec migration leaves the old namespace in Redis** for up to 35 days. Nothing
  removes it.
  - The development Redis still holds about 400k spec-v2 keys: cache data, left for the
    owner to remove.
- **Recovery gaps after faults** (`make chaos`):
  - **Killed scorer:** its partitions stall for about 10 s (`session.timeout.ms`) until the
    group rebalances.
  - **Redis outage:** about 5 s of traffic stays degraded after Redis returns (the breaker
    cooldown).
  - **Velocity state:** batches scored during an outage never update T1 state, so velocity
    features undercount for those cards until a rebuild (Phase 3).
- **End-to-end latency tail at 5,000/s is not established** (OI-1).
  - Three runs gave p99 of 795 ms, 5.8 s and 1.2 s on a swapping laptop, and one run fell
    behind the producer.
  - §11 has no end-to-end p99 target.
- **T2 freshness in real time is inferred, not measured** (OI-2). Every measurement was
  time-compressed 60–5,400×.
- **T2 memory on a full single-population backlog replay is not established** (OI-9).
  - **Measured:** at least 481 MB on a mixed backlog. The container limit is now 768 MB.
  - **Late events:** events earlier than the published watermark are dropped. On a topic
    that mixes simulator runs, that was 77 % of them.
- **One T2 aggregator instance** with a single watermark key. No sharding (Phase 3).
- **Degraded mode is much weaker than the champion.** The degraded model is T0-only, and
  escalation rules are not applied in degraded mode.

## 4. Controller and operations (OI-18)

- **The shadow stage** is an offline replay of day D−1, not a live shadow consumer.
- **Training lag:** training ends 28 days before a decision, so a fraud pattern reaches
  training about four weeks after it starts.
- **The guard** compares flag rates only, and needs one process per registry.
- **No scheduler:** `riskpulse retrain step` is run by cron or by hand.

## 5. Serving and AWS

- **Not built:**
  - `POST /v1/score` (FastAPI), the OpenTelemetry tracing and the serving API of Phase 5b
    (OI-8). The Phase 8 brief rules out new scope.
  - SageMaker Pipelines (OI-21).
- **Not run on AWS:** SageMaker serving, training and Terraform are built and tested
  locally (OI-19). Nothing has been deployed; that needs your approval and is optional.
- **The Kafka scorer cannot call a remote model tier.** `ModelBackend` exists, but the
  streaming worker scores in process (OI-20).
- **Bundle IDs are not reproducible across platforms.** The Linux image and macOS produce
  identical scores but different pickle bytes, so different IDs (Phase 7).

## 6. Reliability testing gaps

- **CI has never run:** nothing has been pushed (OI-4). Locally, every job's tests pass:
  - 14 of 14 integration tests;
  - 4 of 4 chaos scenarios;
  - the alert-rule tests.
- **Faults not exercised:** Cassandra outages (the writer's retry and backpressure are
  untested) and Spark faults. Each chaos scenario ran once.
- **No memory-leak soak.** On this laptop RSS swings with swap (424 → 13 → 420 MB within one
  run), so a leak slope would mean nothing. The benchmark records RSS series for a host
  that is not swapping.
- **Alerts go nowhere.** The Prometheus rules evaluate and are unit-tested with promtool,
  but no Alertmanager or receiver is configured.

## 7. Measurement caveats

- **Host:** every timing comes from one 8 GB laptop that was 5–7 GB into swap. Other
  projects' containers sometimes ran at the same time, and each benchmark says when.
  Numbers are indicative, not capacity planning.
- **Repetition:** several results are single runs: the chaos scenarios, the v4 validation,
  and each experiment arm. Where three runs exist, BENCHMARKS gives all three.
- **Spark:** 1.5× slower than the single-threaded reference on one machine. Its advantage
  needs executors this laptop does not have (OI-14).

## 8. Security

- **Bundles are joblib pickles.**
  - The registry re-hashes each file on load and refuses a mismatch. That protects
    integrity, not authenticity: anyone who can write to the registry can run code in the
    scorer.
- **No authentication or TLS** on the local Kafka, Redis or Cassandra.
- **Replication factor 1** for Kafka and Cassandra locally. Both are configurable.
- **No secrets manager.** Settings come from environment variables and `.env`.

See also: [SECURITY.md](../SECURITY.md), [ARCHITECTURE](ARCHITECTURE.md) (§10 fault tolerance,
§12 resource budget), [WALKTHROUGH](WALKTHROUGH.md).
