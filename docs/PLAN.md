# RiskPulse — Phased Implementation Plan

The design behind this plan is in [ARCHITECTURE.md](ARCHITECTURE.md). Each phase ends in a
working, tested state with explicit exit criteria. The order is chosen to **reduce the
biggest risks first**:

1. **ML signal before infrastructure.** If the simulator and features don't produce a
   learnable but non-trivial problem, no amount of Kafka plumbing helps. Phases 1–2 settle
   that offline, cheaply.
2. **Training/serving consistency before scale.** The feature spec and the parity tests come
   before the streaming path, not after it.
3. **Measure before optimizing.** The C++ work (Phase 5) starts only once a Python baseline
   latency exists to beat.

## Status

| Phase | Status |
|---|---|
| 0 Foundations | ✅ Done (2026-12-10) |
| 1 Simulator and event contracts | ✅ Done (2026-12-10) |
| 2 Features, offline pipeline, baselines | ✅ Done (2026-12-11) |
| 2b Independent dataset validation | ✅ ULB done; TabFormer / IEEE-CIS adapters ready, awaiting the user's download |
| 3 Streaming path end to end | ✅ Done (2026-12-11); Spark T2 deferred (ADR-0016) |
| 4 TensorFlow models and ensemble | ✅ Done (2026-12-11); ensemble promoted under policy v2; see OI-6, OI-7 |
| 5 Native inference engine, policy v3, `make demo` | ✅ Done (2026-12-12); OI-7 closed. Serving API, tracing and hot reload moved to 5b (OI-8) |
| 5b Serving API (FastAPI), tracing, hot reload | Partly built: hot reload in 6b; a FastAPI model-tier contract (`/invocations`, feature rows in) in 7. Still planned: the transaction-level decision API (raw transaction in, online features computed) and tracing |
| 6 Drift detection, feature spec v3, Spark backfill, fresh-holdout v3 run | ✅ Done (2026-12-12); no champion promoted under policy v3 ([ADR-0024](adr/0024-fresh-holdout-evaluation-under-policy-v3.md)). Retraining controller and drift experiment moved to 6b (OI-11) |
| 6b Retraining controller, automatic rollback, drift experiment | ✅ Built (2026-12-12): controller, bake guard and hot reload ([ADR-0026](adr/0026-retraining-controller-and-automatic-rollback.md)); OI-13 investigated, policy unchanged ([ADR-0025](adr/0025-operator-observable-labels-and-label-maturity.md)). Pre-registered drift experiment ([ADR-0027](adr/0027-controlled-drift-experiment.md)): detection held; **recovery failed under policy v3** (OI-15); the guard misses under-flagging (OI-16) |
| 6c Policy v4 proposal and validation | ✅ Decided (2026-12-12). The owner accepted v4 for validation only ([ADR-0028](adr/0028-promotion-policy-v4-proposal.md)). The pre-registered fresh-seed run ([ADR-0030](adr/0030-policy-v4-independent-validation.md)) failed A1: v4 promoted nothing. **Not adopted**: v3 and guard v1 stay the defaults |
| 7 AWS SageMaker | ✅ Built and tested locally (2026-12-12, [ADR-0029](adr/0029-sagemaker-model-tier.md)): BYOC image, contract tests in CI, planned AWS calls, Terraform validated. **Nothing deployed**: the AWS half of the exit criterion awaits explicit approval (OI-19) |
| 8 Hardening, benchmarking, documentation | ✅ Done locally (2026-12-12), committed as `1fe2415`. Chaos suite, integration suite run locally, stream benchmarks, T2 backlog replay, de-dup capacity ([ADR-0031](adr/0031-dedupe-window-and-redis-capacity.md)), replay semantics (ADR-0006 amendment), records verification in CI, [LIMITATIONS](LIMITATIONS.md), [WALKTHROUGH](WALKTHROUGH.md). The exit criterion is met for every §11 target except `/v1/score`, which is not built (OI-8). OI-1 and OI-9 stay open |
| Final stabilization | ✅ Done locally (2026-12-12). Immutable decision of record: a decision memo re-emitted on redelivery and an append-only score log ([ADR-0032](adr/0032-immutable-decision-of-record.md); OI-22 closed). Retired Redis namespace verified and removed with a guarded command (OI-23 closed). Docs finalized for publication |

### Open issues before final completion

Each issue stays open until its closure criterion is met and the evidence is linked here. None
of them is claimed as a result anywhere in the docs. Targets that do not exist yet are fixed
**before** the measurement that closes the issue, as model selection is (ADR-0015).

| ID | Area | Status and evidence | Closure criterion | Phase |
|---|---|---|---|---|
| OI-1 | **End-to-end latency tail** | At 5,000/s the end-to-end p99 is 842 ms with 2 scorers and 1,037 ms with 1 (p50 35–51 ms). At 2,000/s it is 63 ms. Measured on the 8 GB laptop under swap, with one scorer near its capacity ([BENCHMARKS](BENCHMARKS.md#phase-3-streaming-path)). §11 has no end-to-end p99 target yet. **Phase 8** (native engine, v3 HGB champion, 2 scorers, 3 runs of 300k events, dedicated Redis): 0 lost and 0 degraded in every run. Throughput 4,985 / 4,808 / 4,991 per second; end-to-end p99 795 / 5,756 / 1,199 ms. Host 5.3 GB into swap ([BENCHMARKS](BENCHMARKS.md#streaming-5000s-with-2-scorers-oi-1)). | Fix an end-to-end p99 target in ARCHITECTURE §11. Then measure 5,000/s on a host that is not swapping (CI's 16 GB runner, or the laptop with nothing else running), with the scorer count chosen from the measured per-scorer capacity, and with the champion of the time on the native engine (the Phase 3 runs used logreg on Python). | 8 |
| OI-2 | **T2 feature freshness in real time** | Exact T2 reads were measured only under replays compressed 60–5,400× in time. That compression turns tens of milliseconds of aggregator lag into seconds or minutes of event time. The real-time behaviour is inferred from a model that matched the 60× run, not measured. The most contended run had 3 late events. | Two runs with time compression c ≈ 1, each at least 30 minutes long. The first is a replay at real-time rate; with the default population that is only about 1 transaction/s. The second uses a population large enough that thousands of transactions per second are real time, so freshness is measured under load without compression. Each run reports the exact-read share, the staleness distribution against spec v2's 5–10 s design bound, and the late events. Close it with 0 late events and staleness inside the bound, or explain each departure. | 8 |
| OI-3 | **Public dataset validation** | ULB done (Phase 2b). The TabFormer and IEEE-CIS adapters are ready but not run: both are manual downloads under their owners' terms, and the project never uses anyone's Kaggle credentials. Both sets stay sealed (ADR-0015). | Once you have downloaded them: `riskpulse external prepare <name> && riskpulse external run <name>`, with the protocol and candidate list frozen before the run, and the run recorded in the evaluation ledger. | when the data is available |
| OI-4 | **CI verification** | Nothing has been pushed, so CI has run none of the following: the 11 Phase 3 integration tests (parity, duplicate delivery, crash recovery, DLQ, degraded mode, persistence), the TensorFlow unit tests and the coverage gate with them (Phase 4 adds the `deep` extra to the unit job), and the image build. Phase 5 adds the native extra to the unit and integration jobs, a C++ sanitizer job, and an image build that compiles `rp_native`. Phase 6 adds a Spark parity job (Temurin 17 through `setup-java`) and promtool alert-rule tests in the integration job. All of them pass locally; the Spark test was run in a JRE container, not with `setup-java`. **Phase 8, locally against the stack:** 14 of 14 integration tests, 4 of 4 chaos scenarios, both promtool rule files. The ledger and pre-registration check (`scripts/verify_records.py`) is added to the CI lint job. | A green CI run on the pushed commit, linked here. | next push |
| OI-5 | ~~`make demo`~~ **Closed 2026-12-12** | `make demo` runs from a clean state: demo models (27 s) into `data/demo/registry`, the image with `rp_native`, the full stack as the isolated compose project `riskpulse-demo`, and an unseen population streamed at 500/s. Scorer on the native engine for both roles (self-check Δp 1e-15 and 0), T2 and persistence running with no restarts, and a summary from Prometheus. Memory at about 350/s: T2 66 MB, scorer 180 MB, persist 149 MB, simulator 235 MB. | Met. | 5 ✅ |
| OI-6 | ~~Non-stationary `card_age_days`; threshold stability~~ **Closed 2026-12-12** | (1) Feature spec v3 removes `card_age_days` and `card_log_txn_count`, both unbounded in observation time, on evidence from the unburned days 0–41 only ([ADR-0022](adr/0022-feature-spec-v3-stationary-card-history.md), `3-7939b9d7da`). Capped replacements were measured and rejected: in a closed population their only variation is warm-up. (2) G7 in policy v3 ([ADR-0020](adr/0020-promotion-policy-v3-latency-and-threshold-stability.md)). (3) The fresh-seed run, pre-registered and opened once ([ADR-0024](adr/0024-fresh-holdout-evaluation-under-policy-v3.md)): no champion. The two tied leaders, the ensemble and the MLP, fail G7 at decline (1.51 and 1.49). G7 matched the realised label-based test outcome at decline for all five candidates. On ground truth, the decline excess is mostly unreported fraud (OI-13). The ensemble's test review FPR still overran slightly (1.26× on eventual labels). | Done as specified. What remains is tracked as OI-10, OI-12 and OI-13. | 6 ✅ |
| OI-7 | ~~In-process scoring latency with the ensemble champion~~ **Closed 2026-12-12** | Phase 4: p50 2.25 ms against the 1 ms target. Phase 5 native engine ([ADR-0019](adr/0019-native-inference-engine.md)), 3 runs of `bench_scoring` with the ensemble: one transaction including Redis p50 **0.386 ms** [0.375–0.406], p99 **1.29 ms** [1.22–1.32]; model step 21 µs ([BENCHMARKS](BENCHMARKS.md#phase-5-native-inference-engine-rp_native)). The single-row check is now gate G6 of promotion policy v3 ([ADR-0020](adr/0020-promotion-policy-v3-latency-and-threshold-stability.md)), fixed before any v3 evaluation. The end-to-end re-run with the ensemble moves to OI-1. | Met in every run; G6 by ADR. | 5 ✅ |
| OI-8 | **Serving API, tracing, hot reload (Phase 5b)** | Deferred from Phase 5 by the Phase 5 brief: FastAPI endpoints, OpenTelemetry through Kafka headers, hot reload of the champion pointer, `models promote` and `rollback` with a CI rollback test, an ONNX Runtime or Treelite reference point. The §11 HTTP target (p99 ≤ 15 ms at 500 requests/s) is unmeasured. | Delivered and measured against §11, or each item explicitly re-scoped by ADR. | 5b |
| OI-9 | **T2 aggregator memory when replaying a backlog** | Found while building `make demo`: with no checkpoint, T2 starts from the earliest offset. On the development stack's `txn.raw` (5.02M events from several Phase 3 runs and populations), it grew past 256 and then 512 MiB and was killed (exit 137), restarting in a loop. After restarts it restored a checkpoint, but that did not stop the next kill. On a clean topic it uses 66 MB. Phase 3 measured 320–394 MB at 5,000/s. The demo now runs isolated, so it is not affected. Not worked on in Phase 6b. **Phase 8:** replaying the 2.26M-event development backlog from earliest, T2 finished (exit 0) with peak RSS **at least 481 MB**. Measured under swap, so a lower bound. 1.75M events were dropped as late, because the topic mixes runs. The container limit is raised from 512 to 768 MB ([t2-replay-memory.json](../reports/phase8/t2-replay-memory.json)). | Still to do: measure a **single-population** full replay on a host that is not swapping, and show memory is bounded by the longest window (30 days of event time). The limit is now set from the measurement. | 8 |
| OI-10 | **Warm-up inside the v3 training window** (layout done; effect not measured) | The v3 layout trains from day 7, while the 30-day merchant window and label delay fill until about day 24–28. On fresh-v3, `merchant_cb_rate_30d` has PSI 0.67 in days 7–13 and `card_log_devices` 0.29 ([drift report](../reports/phase6/drift/fresh-v3-days7-62-weekly.json)). **Phase 6b:** the controller's rolling layout has a 35-day burn-in, fixed by [ADR-0026](adr/0026-retraining-controller-and-automatic-rollback.md) before the experiment's data was generated, and the experiment trained only under it. No burn-in-7 vs burn-in-35 comparison was run. | A burn-in-7 vs burn-in-35 comparison on a new, unburned seed, pre-registered. Until then the burn-in is a design choice, not a measured improvement. | 8 |
| OI-11 | ~~Retraining controller, automatic rollback, drift experiment~~ **Closed 2026-12-12** | Built ([ADR-0026](adr/0026-retraining-controller-and-automatic-rollback.md)). `make drift-experiment` runs the pre-registered experiment ([ADR-0027](adr/0027-controlled-drift-experiment.md)) from one command in 38 min. Alarms, retrains, rollbacks and recovery are documented with charts in [`reports/phase6b/drift-experiment/`](../reports/phase6b/drift-experiment/REPORT.md). H1–H4 held. H5 (recovery) failed: policy v3 promoted none of the 23 retrains (OI-15). H6 partly failed: ×4 thresholds passed the guard (OI-16). Live Kafka rollback test: `tests/integration/test_rollback.py`. | Met as specified. The failures it found are OI-15 to OI-17. | 6b ✅ |
| OI-12 | **`card_log_devices` trends upward (and `log_km_from_centroid`)** | Bounded (a capped LRU of devices), but device churn keeps filling it. On fresh-v3 its PSI against validation was 0.004, 0.013, 0.028 over three weeks. **Phase 6b, measured** on the experiment's 161-day unburned control arm, against the champion's validation days 63–69: 0.029 (days 91–97), 0.103 (119–125), 0.212 (147–153). It keeps rising. `log_km_from_centroid` follows: 0.023, 0.076, 0.138. Recall on control did not move (ratio to reference 0.975–1.001). | The criterion's condition is met (it keeps rising). Replace it in a spec v4 with a windowed count, for example devices in 30 days, by ADR, and decide on `log_km_from_centroid` with it. Until then the drift trigger will eventually fire on harmless drift (ADR-0027). | spec v4 |
| OI-13 | **G7 at the decline level measures label completeness as much as stability** (decided; candidates open) | **Owner's decision (2026-12-12):** operator-observable metrics remain the primary promotion criteria; ground truth is a secondary research diagnostic. **Investigation** ([ADR-0025](adr/0025-operator-observable-labels-and-label-maturity.md), [audit](../reports/phase6b/label-audit/REPORT.md)): the ensemble's 1.51× falls to 1.30× on eventual labels and 0.87× on truth. Of its 839 operator false positives, 58 % are legitimate, 14 % fraud labelled later and 28 % fraud never reported. At equal label age the excess persists (1.24–1.33×). Most of it is card-testing sampling variance in validation (reported share of true fraud 89 % against 80 %). **Policy v3 unchanged.** Drift experiment: G7 at decline blocked the selection at 5 of 9 scheduled retrains on control and 4 of 9 on drift. | Three v4 candidates are recorded in ADR-0025 and not adopted. **v4 ([ADR-0028](adr/0028-promotion-policy-v4-proposal.md)) leaves G7 unchanged**, by the owner's decision. The replay found G7's 90 % interval wholly above 1.25 in only 2 of 36 candidate fits; this is evidence for the owner, not a change. | owner |
| OI-14 | **Spark is slower than the reference on one machine** | The Spark job is 1.5× slower than the single-threaded reference (276 s against 188 s on 4.47M rows; 347–357 s against 228 s on 6.1M), with local mode at 4 cores in a 3 GB container. Every transaction is replayed four times (once per entity), plus the Arrow transfer. Its advantage, independent groups, needs more executors than this laptop has. | Measure it on a multi-executor cluster when one is available (AWS is optional and unpaid, so not now). Card groups could be made cheaper by skipping their unused T2 work, but only if parity stays bit-identical. | 8 |
| OI-15 | **Policy v3 does not let retraining recover from new fraud caught in the review band** | ADR-0027: mimicry cut review recall from 0.937 to 0.812, and 23 retrains (18 scheduled, 5 triggered) promoted nothing. At decision 154 the HGB challenger, trained on two weeks of mimicry, passed G2–G7 with review recall **+0.090 [+0.068, +0.115]**, but failed G1: the primary metric is recall at 0.1 % FPR (decline level), +0.007 [−0.014, +0.029]. Elsewhere G7 at decline blocked it (OI-13). | **Validated, not adopted** ([ADR-0030](adr/0030-policy-v4-independent-validation.md), fresh seed 20261214): v4 promoted nothing (A1 fails). At day 147 the HGB challenger passed G1 through the review route (+0.098 [+0.072, +0.124]). It then failed G2b (decline non-inferiority, p05 −0.025 against −0.02) and G3 (PR-AUC, p05 −0.025), and at day 154 G7 blocked every candidate. Under v3 the same challenger fails G1. **Open:** the owner kept the margins, so any next step is a new ADR on an unburned seed: training-window lag (OI-18(2)), a challenger that keeps decline recall, or something else. | owner |
| OI-16 | **The bake guard does not see under-flagging** | Thresholds ×2 and ×4 passed the paired canary (review ratios 1.0 and 0.70): the calibrated scores have gaps, and raising a threshold inside a gap changes few flags. Fewer alerts is the dangerous direction for fraud. Legitimate retrains move the ratios by 0.72–1.30 (post-hoc, [`posthoc-canary.json`](../reports/phase6b/drift-experiment/posthoc-canary.json)). | **Remedy proven, not adopted.** On fresh data (ADR-0030 A4) guard v2 caught ×2 at 160k rows (review anchored 0.708 [0.631, 0.795]) and ×4 at 50k (0.631 [0.509, 0.781]); guard v1 caught neither. Its false-rollback rate on fresh legitimate promotions is untested, because there were none. Opt-in: `riskpulse models guard --anchored`. | owner |
| OI-17 | **Decision thresholds sit on an isotonic plateau** | The bootstrap champion has 35 distinct calibrated values. Its review threshold is one of them, and 21 % of traffic (48,149 of 231,309 rows) scores exactly that value. The decision is `p > threshold`, so a change in the last bit of the score would move a fifth of traffic into review. Native and Python engines agree exactly today (0 mismatches). | **Remedy proven, not adopted.** Max-margin placement is part of v4. On fresh data the v4 and v3 bootstrap champions (the same model, thresholds placed differently) differed by at most one row a week in any flag count. It stays with v4, not the default. | owner |
| OI-18 | **What the controller does not do yet** | (1) The shadow stage is an offline paired replay of day D−1, not a live shadow consumer. (2) In the rolling layout, training ends 28 days and selection 21 days before *D*. A fraud pattern that starts on day *t* reaches training only at a decision after *t* + 28 (decision 147 for mimicry on the weekly grid), while the performance trigger can fire at *t* + 14. (3) The guard compares flag rates only; it needs one process per registry. (4) Production gets no scheduler: `retrain step` is run by cron or by hand. | Each item becomes its own ADR when needed. (2) is a property of the v3 layout. v4 does not address it: the replay's recovery came at decision 154, the first one able to. | 8 |
| OI-19 | **SageMaker is untested on AWS** | Everything in [ADR-0029](adr/0029-sagemaker-model-tier.md) is built and tested locally: the image, the contract, the `train` entry point, planned calls, approval checks, and Terraform `validate`. Unverified until a real run: the non-root user's access to `/opt/ml` as SageMaker mounts it; instance sizing; `InvokeEndpoint` limits; the Model Package approval flow; endpoint latency and cost. | With the owner's explicit approval and AWS credentials: `terraform apply`, push the image, one training job, one endpoint, a benchmark, then teardown (Phase 7's exit criterion, second half). | owner |
| OI-20 | **The Kafka scorer cannot use a remote model tier** | `ModelBackend` exists (in-process, HTTP, SageMaker), but the streaming scorer calls the model in-process only. A remote tier needs failure semantics: a timeout budget, and the degraded model as fallback. Loopback HTTP costs 15–40× the in-process single-row time (BENCHMARKS, Phase 7). | An ADR deciding whether a remote tier is wanted at all; if so, the timeout and fallback, tested with the chaos suite. | 8 |
| OI-21 | **SageMaker Pipelines not built** | Optional in the plan. The controller already runs as a training job, so a pipeline would only orchestrate it. | Build it only if the owner wants scheduled training on AWS. | optional |
| OI-22 | **A redelivered transaction can get a different score** | Chaos suite: redeliveries return identical T0+T1, but T2 is re-read. Within T2's retention it can only become more exact; beyond it, it is an approximation. 0 of 39 redeliveries changed decision. Cassandra `scores_by_txn` keeps the last record, not the acted-on one ([ADR-0006 amendment](adr/0006-replay-safety.md#amendment-2026-12-12-phase-8-chaos-finding-what-a-replay-returns)). | **Closed (2026-12-12).** The owner asked for immutable first-decision records. [ADR-0032](adr/0032-immutable-decision-of-record.md): a decision memo is stored before the record is produced and re-emitted on redelivery, and `score_log_by_txn` appends every record keyed by its log position. Evidence: unit test with the champion swapped between deliveries; the integration crash test (redelivered records equal the first in every field but `replayed`); the chaos suite ([final run](../reports/final/chaos.json)). Residual cases (expired window, degraded first delivery, Redis loss) are in LIMITATIONS §3 | done |
| OI-23 | **Spec migrations leave the old namespace in Redis** | About 400k spec-v2 keys (card state up to 30 days, T2 entities up to 35) stay after v3, unread. Together with earlier runs' de-dup keys they filled the development Redis during a benchmark: 55,882 transactions were degraded ([ADR-0031](adr/0031-dedupe-window-and-redis-capacity.md)). | **Closed (2026-12-12).** `riskpulse infra redis-namespaces` and `riskpulse infra purge-namespace` (dry run by default; refuses the serving namespace and any namespace written or read within an hour). The local spec-v2 namespace was verified retired and removed: 400,342 keys, 148.7 MB → 1.3 MB ([record](../reports/final/redis-purge-spec-v2.json)). Running it after a migration is still a manual step | done |
| OI-24 | **No long soak; alerts have no receiver** | The 1-hour leak soak was not run, because RSS on the swapping laptop is not a usable leak signal. Capacity and degraded-mode alerts exist and are promtool-tested, but no Alertmanager routes them. | A 1-hour soak on a host that is not swapping, with a flat RSS slope for every process. An Alertmanager receiver in the deployment that needs one. | when a host is available |

Public-dataset runs are **evaluations of the frozen protocol**, not tuning rounds. Their
results do not feed back into model choices.

## Cross-cutting tracks (every phase contributes)

| Track | Rule | Reference |
|---|---|---|
| **Replay safety** | Every new state mutation ships with a duplicate-delivery test | [ADR-0006](adr/0006-replay-safety.md) |
| **Observability** | Every new component exports RED metrics and `build_info`, and appears on a provisioned dashboard before it counts as done | [ADR-0008](adr/0008-observability.md) |
| **Model versioning and rollback** | From Phase 2 on, every trained model is an immutable bundle with a model card. The file registry (content-hashed bundles, stages, atomic rollback) exists since Phase 2; hot reload in serving lands in Phase 5b, automatic rollback in Phase 6 | [ADR-0007](adr/0007-model-versioning-and-rollback.md) |
| **Measured claims** | Every performance number links to a JSON result in `benchmarks/results/` | [BENCHMARKS.md](BENCHMARKS.md) |
| **CI/CD** | Lint, strict types, unit tests (coverage ≥ 85%), integration tests against live services, image build, CodeQL. Images go to GHCR from `main` and from tags | `.github/workflows/` |

---

## Phase 0 — Foundations ✅

Delivered: a `uv` project pinned to Python 3.12 with a lockfile; typed settings; structured
logging; Prometheus conventions; a Docker Compose stack with profiles and **measured** memory
limits; idempotent topic provisioning and checksummed CQL migrations; a Makefile; and
pre-commit hooks. CI/CD: lint, strict mypy, unit tests with an 85% coverage gate, integration
tests against live Kafka, Redis and Cassandra, an image build and smoke test, CodeQL,
Dependabot, a weekly full-stack dependency smoke test, and release to GHCR (multi-arch,
SBOM, provenance attestation). Repository standards: LICENSE, CONTRIBUTING, SECURITY,
CHANGELOG, PR and issue templates, ADRs.

| Exit criterion | Result |
|---|---|
| The full stack imports on the pinned Python | ✅ TF 2.22, PySpark 4.3, sklearn 1.10, cassandra-driver 3.30, confluent-kafka 2.16 on 3.12 ([ADR-0002](adr/0002-python-version-and-dependencies.md)) |
| The `core` stack is healthy within the memory budget | ✅ about 1.45 GB idle, all health checks green ([ADR-0003](adr/0003-local-infrastructure.md)) |
| CI passes | ✅ Locally: ruff, mypy `--strict` (28 files), 83 tests at 91% coverage; actionlint is clean. The first GitHub run happens on the first push |

## Phase 1 — Transaction simulator and event contracts ✅

Delivered: versioned contracts (`TransactionEvent`, `LabelEvent`, `ScoredTransaction`); an
agent-based simulator with five fraud scenarios, friendly-fraud label noise, merchant
breaches feeding a stolen-card pool, delayed labels and drift phases; a Parquet sink with a
content-hash manifest; and a Kafka sink with event-time ordering, an idempotent producer,
pacing, resume, and background prefetch. See [SIMULATOR.md](SIMULATOR.md).

| Exit criterion | Target | Result |
|---|---|---|
| Generate 8 weeks to Parquet | a few minutes | ✅ **4.47M transactions in 21 s** (224 MB peak memory) |
| Stream to Kafka | ≥ 5,000 events/s | ✅ **59k events/s** maximum and a sustained 9.5k events/s paced, with ack p99 39 ms ([BENCHMARKS.md](BENCHMARKS.md)) |
| Determinism | same seed gives identical output | ✅ byte-identical Parquet (tested), and legitimate traffic is independent of the fraud config (tested) |
| Scenario signatures | each scenario detectable by its intended feature tier | ✅ one test per signature |

## Phase 2 — Feature spec, offline features, baseline models ✅

What was built, and where it departs from the original plan:

- `features/spec.py`: 34 features (T0 8, T1 20, T2 6) and every semantic parameter,
  hashed into `FEATURE_SPEC_VERSION`.
- `features/engine.py`: the **reference engine is the executable specification**
  ([ADR-0009](adr/0009-feature-semantics-and-point-in-time-correctness.md)). Backfill replays
  history through it, so point-in-time correctness holds by construction. *Change from
  plan:* the backfill is this engine, not Spark. Spark would have been a second
  implementation to keep equivalent, and there is no JDK and no memory headroom on the host.
  The online path is parity-tested against the engine instead (Phase 3: bit for bit;
  the Spark T2 job was deferred, ADR-0016).
- T3 profile features are deferred (moved from Phase 3 to Phase 6, alongside the Spark
  batch jobs). The baselines show T0+T1+T2 already saturate most scenarios.
- `LabelEvent.merchant_id` (additive contract change plus migration 0002) enables the
  merchant chargeback-rate feature.
- Temporal protocol with label cutoff and maturity
  ([ADR-0010](adr/0010-temporal-validation-and-label-maturity.md)); metrics, operating points
  and card-cluster bootstrap ([ADR-0011](adr/0011-evaluation-methodology.md)); calibration by
  temporal cross-fit ([ADR-0012](adr/0012-probability-calibration.md)).
- Model zoo: prior, amount-only LR, expert rules, LR, random forest, HGB (with T0 / T0+T1 tier
  ablations), isolation forest. Ablations: oracle labels and a naive random split.
- File model registry: content-hashed bundles, model cards, stages, atomic rollback,
  feature-spec compatibility check (ADR-0007, CLI `riskpulse models ...`).

| Exit criterion | Result |
|---|---|
| Reproducible report | ✅ `make features baselines` regenerates [reports/phase2/simulator/REPORT.md](../reports/phase2/simulator/REPORT.md) (re-run gives identical metrics) |
| Point-in-time correctness and leakage tests | ✅ future-perturbation property test, staleness boundary, label-visibility and dedupe tests |
| GBM meets target or the gap is understood | ✅ HGB test PR-AUC **0.648 [0.597, 0.694]** on eventual labels (0.905 against ground truth), recall **91.3 %** at a realised FPR of 0.97 % (target 1 %). The gap to ground truth is understood: unreported fraud counts as false positives and friendly fraud is unpredictable |
| Problem not too easy | ✅ PR-AUC well below 1; mimicry is detected at 8 % by LR and 67 % by HGB; rules reach 0.29 |
| Python reference matches Spark | ↪ superseded in Phase 3: the online path (Lua T1, T2 aggregator) matches the reference bit for bit; Spark T2 deferred (ADR-0016) |

Findings worth carrying forward:
- **Champion selection is noisy.** On validation PR-AUC, LR, RF and HGB are within 0.007
  (about 1,000 positives). The pre-registered rule picked LR, which is the weakest of the
  three on test at the 0.1 % operating point (recall 0.78 against 0.84). From Phase 4, the
  promotion gate uses validation recall at the decline-FPR operating point with a paired
  bootstrap. This change is made *after* seeing these results, and is recorded here as such.
- **T2 adds little on this simulator** (HGB 0.648 with T2 against 0.652 without, within the
  CI) but lifts mimicry (0.61 → 0.67) and ring (0.95 → 0.97) recall.
- **Calibration under immature labels** underpredicts by about 9 % (ADR-0010).
- **Isotonic ties** cost HGB 0.015 PR-AUC relative to its raw score (ADR-0012).
- **Single-row scikit-learn inference is overhead-bound.** HGB takes 12.5 ms p50 per row
  with default OpenMP threads and about 0.8 ms with one thread (docs/BENCHMARKS.md).
  Phase 3 pins scorer threads and batches micro-batches from the consumer.

## Phase 2b — Independent dataset validation ✅ (ULB) / ready (TabFormer, IEEE-CIS)

[ADR-0013](adr/0013-public-dataset-validation.md). A dataset registry records licence,
citation and a pinned SHA-256. Data stays under `data/external/` and is never committed.

| Dataset | Status | Result |
|---|---|---|
| ULB credit card (OpenML 1597) | ✅ run | HGB PR-AUC **0.818 [0.733, 0.904]**, RF 0.794, LR 0.684, IF 0.040; time-blind split 0.904. Same family ranking and same direction of split optimism as the simulator ([report](../reports/phase2b/ulb/REPORT.md)) |
| IBM TabFormer | adapter + tests | needs a manual download: `riskpulse external prepare tabformer` then `riskpulse external run tabformer` |
| IEEE-CIS | adapter + tests | needs Kaggle rules acceptance by the user; same commands with `ieee_cis` |

What holds beyond the simulator: gradient boosting > random forest > linear > unsupervised;
time-blind evaluation inflates PR-AUC by about 0.1; Platt calibration after a temporal
split gives ECE ≤ 0.0003. What does not transfer: absolute PR-AUC (it depends on
the label definition and prevalence of each dataset).

## Phase 3 — Streaming path, end to end ✅ (Spark deferred; see below)

As built ([ADR-0016](adr/0016-online-feature-path.md), [ADR-0017](adr/0017-scoring-worker-delivery-and-degradation.md)):

- ✅ **T1 Redis Lua script**: de-dup, snapshot and update in one atomic call, with hash-tagged
  keys namespaced by spec version. Bit-exact with the reference: Python sends the
  transcendental values, Lua does only arithmetic.
- ✅ **T2 snapshot aggregator** (replaces the planned Spark job): spec v2 puts T2 on a 5 s
  event-time grid. Per-entity versions, watermark, retention and late-event accounting.
  Checkpoint plus positions; restarts re-publish identical versions.
- ✅ **Scoring worker**:
  - micro-batches, one pipelined Redis round trip per batch, one single-threaded model call;
  - flush then synchronous commit (at-least-once with idempotent effects);
  - DLQ, circuit breaker with a T0-only degraded model, graceful shutdown,
    cooperative-sticky rebalancing.
- ✅ **Persistence writer**: Kafka to Cassandra. Prepared concurrent upserts, retries with
  backoff, commit after the write.
- ✅ **Promotion policy fixed before any v2 test evaluation** ([ADR-0015](adr/0015-model-promotion-policy.md)).
  The v2 run selected **logreg** (tied with HGB within the bootstrap noise, and cheaper),
  with `hgb_t0` as the degraded model.
- ✅ **Parity**: all 34 features online equal the reference **bit for bit** (about 19.5k
  transactions).
- ✅ **Replay safety**: a duplicate-delivery property test, a crash-before-commit test, DLQ and
  degraded-mode tests, all against live Kafka and Redis.
- ✅ **Observability**: scorer, T2 and persistence metrics; Grafana dashboard
  `RiskPulse · Scoring, T2 and persistence`; Prometheus targets 9110–9112.
- ✅ **Benchmarks**: pipeline (`bench_scoring.py`) and end to end (`bench_stream.py`). Results
  are in [BENCHMARKS.md](BENCHMARKS.md#phase-3-streaming-path).
- ⏸ **Spark Structured Streaming T2**: deferred (ADR-0016). Spark keeps the batch role in
  Phase 6.
- ⏸ **`make demo`**: the pieces are `make up`, then `make t2`, `make score`, `make persist`
  and `make sim-stream` in separate terminals. A single orchestrated target waits for the
  Phase 5 container images of the services.

### Findings and limitations

- **Time-compressed replays make T2 stale in event time.** A replay at thousands of
  transactions per second runs the simulator's clock thousands of times faster than real
  time, so milliseconds of aggregator lag become minutes of event time. The benchmarks report
  the compression factor next to the share of exact reads (see BENCHMARKS).
- **Batches during a Redis outage do not update T1 state.** Velocity features undercount for
  cards active during the outage until a replay rebuilds them.
- **One aggregator instance.** Sharding T2 by entity is Phase 7 work. The watermark is a
  single key.
- **TTLs are wall-clock**; features use event time. A replay older than the TTLs is a
  documented rebuild (ADR-0006).
- **Redis memory is sized by the de-dup window**: about 300 B per transaction for 24 h plus
  about 1 KB per active card. The development cap of 192 MB holds about 500k transactions
  of de-dup state; production sizing is in ARCHITECTURE §7.

## Phase 4 — TensorFlow models and ensemble ✅

Pre-registered in [ADR-0018](adr/0018-deep-models-ensemble-and-decision-rules.md) before any
network was trained on simulator data. As built:

- ✅ **`mlp`**: an embeddings-plus-MLP classifier. The grid covered weighted BCE, positives ×5,
  and focal loss; BCE with positives ×5 was selected. Early stopping uses the latest 15 % of
  the training window, so validation stays reserved for selection.
- ✅ **`autoencoder`**: trained on as-of legitimate rows only, in one fixed configuration with
  no label-based tuning.
- ✅ **Stacker**: logistic regression over hgb, mlp and the log of the autoencoder error. It is
  fit on validation and judged out of fold: the stacker and its calibrator are cross-fitted
  on validation halves.
- ✅ **Serving without TensorFlow**: weights live in the bundle and a NumPy forward pass
  serves them. A test checks that the scorer never imports TF; Keras parity holds to 1e-5.
- ✅ **Decision policy**: two thresholds plus escalation-only rules, with a jointly chosen
  review threshold and a pre-declared enablement criterion. Rules are not applied in
  degraded mode. The scorer exports `riskpulse_scorer_rule_escalations_total`.
- ✅ **Degraded-mode model** (T0 only): delivered in Phase 3 (`hgb_t0`) and re-confirmed by the
  policy.
- ✅ **Ablations**: each model alone and the ensemble, with the stacker coefficients. The
  novelty ablation holds out five attack types; `riskpulse train novelty` re-runs it alone,
  and its reproducibility is checked.
- ✅ **Promotion** (policy v2): the **ensemble** replaced logreg after passing gates G1–G5 on
  validation. G1 was Δ recall at FPR 0.1 % = +0.084, p05 +0.050.

**Exit criteria.**
- The ensemble beats the best single model on PR-AUC: ✅ on validation, out of fold
  (+0.031, p05 +0.005), and on the burned test window (0.685 against 0.675 for mlp).
- Metric targets: decline FPR ✅ 0.073 % realised. Recall at 1 % FPR is 0.930, but at a
  realised review FPR of 1.18 %, over budget (OI-6). PR-AUC against operator labels is
  0.685; against ground truth 0.945 (the §11 caveat about the two label views still applies).
- In-process latency p50 is ❌ with the ensemble (OI-7).

**Not built:** a hashed-merchant embedding (the merchant id is not a spec feature; ADR-0018).
The SavedModel export moves to Phase 7.

## Phase 5 — Native inference engine, promotion policy v3, `make demo` ✅

Re-scoped at the start of the phase: the user's brief put C++ inference, numerical parity,
reproducible benchmarks and the unified demo first. The serving API moved to Phase 5b.

**Delivered**
- `rp_native` ([ADR-0019](adr/0019-native-inference-engine.md)): a C++20 engine for HGB
  trees, the logreg pipeline, the MLP and autoencoder forward passes, the stacker, and
  Platt/isotonic calibration. It has a pybind11 binding and is the optional
  `riskpulse-native` distribution. The engine is compiled from the bundle at load time
  (checksummed, bounds-checked, fuzzed) and served only after a load-time self-check
  against the Python reference (`auto | native | python`).
- Parity contract fixed before measurement, and met on all 557,877 validation rows: trees
  bit-exact, ensemble max |Δp| 5.2e-5, with every row over 1e-5 explained by the isotonic
  step. One optimisation (compact nodes, lockstep walks) was verified as a bitwise no-op on
  outputs.
- Benchmarks ([BENCHMARKS](BENCHMARKS.md#phase-5-native-inference-engine-rp_native)): C++
  single-row p99 13.6 µs (target 50 µs); serving call 104× faster than Python; in-process
  with Redis p50 0.386 ms / p99 1.29 ms over 3 runs, which closes OI-7.
- Promotion policy v3 ([ADR-0020](adr/0020-promotion-policy-v3-latency-and-threshold-stability.md)):
  G6 single-transaction latency and G7 threshold stability, fixed before any v3 evaluation
  and reserved for unburned data (first use: OI-6's fresh-seed run).
- `make demo` (closes OI-5): demo models in their own registry, the image with the engine
  compiled in, the full stack as an isolated compose project (`riskpulse-demo`), live scoring
  of an unseen population, and a summary from Prometheus.
- CI: native extra in the unit and integration jobs, a sanitizer job for the C++ tests, and
  an image check that the engine loads.

**Deferred to Phase 5b** (OI-8): FastAPI (`POST /v1/score`, `GET /v1/cards/{id}/transactions`,
`GET /v1/models/current`, health and readiness endpoints); OpenTelemetry tracing through
Kafka headers; hot reload of the champion pointer; `riskpulse models promote | rollback`
with the CI rollback test; an ONNX Runtime or Treelite reference point in the benchmark.

**Re-scoped, with reasons in ADR-0019:** native feature assembly stays in Python and Redis
Lua. After the engine, Redis plus features are 95 % of the in-process call, and a second
feature implementation would double the bit-exact parity surface.

**Exit criteria:** native matches the reference within the contract ✅; native latency meets
its target with a measured speed-up over the Phase 4 baseline ✅ (2.25 → 0.386 ms p50).

## Phase 6 — Drift detection, feature spec v3, Spark backfill, fresh-holdout run ✅

Priorities from the owner's Phase 6 brief: Spark batch processing, feature parity, drift
detection, threshold stability, and evaluation on fresh holdout data under policy v3.

- **Drift detection** ([ADR-0021](adr/0021-drift-detection-and-alerting.md)):
  - **Reference profile:** frozen into every model card at training. It covers the
    validation window: quantile bins with point masses separated, binary and top-K
    categorical bins, score bins and flag rates.
  - **Statistics:** PSI and offline KS. `riskpulse monitor drift` reports any days the
    caller may read.
  - **Online:** a sliding 50k-row window in the scorer, updated after each commit. It costs
    0.29 µs on the scoring path, down from 117.8 µs in the first, inline version, which was
    rejected.
  - **Alerting:** four Prometheus rules, unit-tested with promtool, plus a Grafana drift row.
- **Feature spec v3** ([ADR-0022](adr/0022-feature-spec-v3-stationary-card-history.md)):
  removes the two features that grow without bound with observation time. The evidence came
  from the unburned days 0–41 only and is reproducible with
  `scripts/drift_spec_v2_evidence.py`. The change is transform-only, so the Lua state and
  the parity contract are unchanged. `load_split` now refuses a backfill from another spec.
- **Spark batch backfill** ([ADR-0023](adr/0023-spark-batch-backfill.md)):
  - **Design:** entity-partitioned (card, merchant with its labels, device, IP). Each group
    is replayed by the reference engine itself, so the output is **bit-identical** to the
    reference backfill.
  - **Parity:** identical on 4,465,717 rows (default) and on 6,114,697 rows (fresh-v3).
  - **Tooling:** `Dockerfile.spark` with JRE 17, `make spark-image`, `spark-test` and
    `backfill-spark`, and a CI job.
  - **Speed:** slower than the reference on this laptop (OI-14).
- **Threshold stability:** G7 applied for the first time, together with online flag-rate
  monitoring against the card's rates (alert band 0.8–1.25×).
- **Fresh-holdout evaluation under policy v3**
  ([ADR-0024](adr/0024-fresh-holdout-evaluation-under-policy-v3.md)):
  - **Protocol:** pre-registered and hash-checked, then a new seed and 77 days, opened once.
  - **Outcome: no champion.** The tied leaders fail G7 at decline. G7's decline verdict
    matched the realised label-based test outcome for every candidate. On ground truth, most
    of the decline excess is unreported fraud (OI-13).

**Not done, moved to Phase 6b (OI-11):** the retraining controller (trigger policy with
cooldown → Spark extract → train → gates → register → shadow → promote), automatic rollback
on post-promotion guardrails, and the reproducible drift experiment, which was Phase 6's
original exit criterion. Label-matured PR-AUC and recall monitoring belongs with the
controller.

## Phase 6b — Retraining controller, automatic rollback, drift experiment ✅

- **OI-13 first** ([ADR-0025](adr/0025-operator-observable-labels-and-label-maturity.md)).
  - **Decision (owner):** operator-observable metrics stay primary; ground truth is a
    diagnostic.
  - **Label audit:** rebuilt the fresh-v3 models exactly and decomposed G7's excess. Label
    maturity: median delay about 5 days, 68 % of labels within 7 days. Policy unchanged.
- **Controller** ([ADR-0026](adr/0026-retraining-controller-and-automatic-rollback.md)):
  - `retrain step` with schedule, drift and performance triggers, at a fixed label age;
  - a rolling v3 layout with a 35-day burn-in;
  - a shadow replay, then a conditional promotion.
- **Automatic rollback** ([ADR-0026](adr/0026-retraining-controller-and-automatic-rollback.md)):
  - a locked registry with compare-and-swap moves and bake state;
  - the paired-canary bake guard on `txn.scored`;
  - scorer hot reload. Live end-to-end test: guard rollback, then the scorer follows.
- **Drift experiment** ([ADR-0027](adr/0027-controlled-drift-experiment.md),
  pre-registered and hash-checked; `make drift-experiment`, 38 min):
  - **Detection:** H1–H4 held. The performance trigger fired exactly at the first cohort
    with mimicry, never on holiday or control traffic.
  - **Recovery (H5) failed**, because of the policy (OI-15).
  - **Guard:** gross faults were rolled back at 50k rows, but under-flagging passed
    (OI-16, OI-17).
- **Dev compatibility:**
  - spec-tagged registries and backfills (`models/registry-v3`,
    `data/features/default-v3`, `data/demo/<spec>`);
  - `models check` before `make score`;
  - backfills refuse to overwrite another spec;
  - the spec-v2 artifacts and committed reports are untouched.
- **Spark:** unchanged in 6b. Its measured single-machine slowdown stays documented (OI-14,
  ADR-0023).

## Phase 7 — AWS SageMaker

- BYOC image with `serve` and `train` entry points. The local contract test (`/ping` and
  `/invocations`) runs in CI.
- Terraform for S3, ECR and the IAM execution role. SageMaker SDK scripts for the training
  job, the Model Package Group, and an endpoint with production variants.
- `SageMakerBackend` for the scorer, and a latency comparison against in-process scoring.
- Optional: a SageMaker Pipelines definition that mirrors the local retraining controller.

**Exit criteria:** the container passes the local contract tests. With AWS credentials and
explicit approval, one training job and one endpoint run, are benchmarked, and are torn down.

**As built (2026-12-12, [ADR-0029](adr/0029-sagemaker-model-tier.md)).** The first half of the
exit criterion is met; the second awaits approval (OI-19).
- **Image:** the `sagemaker` target of the one Dockerfile, non-root, port 8080.
  - `serve` answers `/ping` and `/invocations` from a packaged registry, hash-checked before
    unpickling.
  - `train` runs the retraining controller's decision step on a backfill channel. In the
    image it reproduced the host's day-91 decision exactly.
- **Contract:** strict JSON, versioned by feature spec, with float32 values carried exactly.
  - Tested in process (16 unit tests) and against the container (`make sagemaker-contract`,
    in CI's image job).
- **Governance:**
  - packages are created `PendingManualApproval`;
  - deploying refuses unapproved packages before sending anything;
  - a challenger is a second production variant.
- **AWS calls:** boto3, chosen in place of the SageMaker SDK for literal, testable plans.
  - `riskpulse sagemaker plan-train | plan-deploy | plan-teardown` print every call;
    `--execute --i-accept-aws-charges` sends them.
- **Terraform:** S3, ECR and IAM, least privilege. `make tf-validate` runs in CI; it is
  never applied.
- **Backends:** in-process, HTTP and SageMaker, compared on loopback (BENCHMARKS, Phase 7).
  - The Kafka scorer stays in-process (OI-20).
  - Pipelines are not built (OI-21).

## Phase 8 — Hardening, benchmarking, documentation ✅ (locally)

**Planned:**
- chaos tests (kill the scorer, Redis, Spark, Cassandra or the broker mid-run);
- load and 1-hour soak tests;
- BENCHMARKS, runbook, ADRs, README.

**Exit criterion:** every §11 target has a measured value, a method and a link to raw
results.

**Done:**
- **Policy v4 validated, not adopted** ([ADR-0030](adr/0030-policy-v4-independent-validation.md)):
  - pre-registered and hashed before any data existed;
  - seed 20261214, both arms burned in the ledger before labels were read;
  - A1 failed (no promotion), A4 held. Defaults unchanged.
- **Chaos suite** (`make chaos`, `tests/chaos`):
  - faults: scorer SIGKILL, T2 SIGKILL, broker restart and Redis restart, mid-stream;
  - all four pass: 0 lost, T0+T1 equal the reference, nothing over-counted;
  - finding: redelivered T2 and the score
    ([ADR-0006 amendment](adr/0006-replay-safety.md#amendment-2026-12-12-phase-8-chaos-finding-what-a-replay-returns), OI-22).
- **Integration suite** run locally against the stack: 14 of 14. The rollback test no longer
  leaks Redis keys (new `redis_namespace` fixture).
- **Redis capacity** ([ADR-0031](adr/0031-dedupe-window-and-redis-capacity.md)):
  - measured cost per transaction;
  - failure at `maxmemory` demonstrated;
  - configurable de-dup window, with the 24 h default kept;
  - three promtool-tested alerts (memory 80 % / 95 %, degraded share > 1 %).
- **Stream benchmark at 5,000/s,** 2 scorers on the native engine, 3 runs (OI-1, still open).
  `bench_stream.py` now records RSS and Redis series, RSS slopes and per-minute latency.
- **T2 backlog replay** (OI-9, partly): at least 481 MB. The container limit is raised to
  768 MB.
- **Records verification:**
  - `scripts/verify_records.py` checks every pre-registration hash and that the evaluation
    ledger is append-only;
  - it runs as `make verify-records` and in the CI lint job, and is tested to catch
    tampering.
- **Docs:**
  - [LIMITATIONS](LIMITATIONS.md) and [WALKTHROUGH](WALKTHROUGH.md);
  - ARCHITECTURE: §2 as-built note, §7 Redis table, §10 replay text, §11 and §12
    measurements, §16 layout as built;
  - BENCHMARKS Phase 8.

**Not done, and why:**
- **The 1-hour leak soak** (OI-24): RSS on this swapping host is not a leak signal.
- **Cassandra and Spark fault injection.**
- **`/v1/score`** (OI-8): new scope, excluded by the brief.
- **CI** has still never run (OI-4): nothing is pushed.

---

## Final stabilization ✅ (locally)

**Brief (2026-12-12):** prioritize immutable first-decision records, replay-safe scoring and
audit correctness; clean up retired Redis feature data safely; keep policy v3; no new
scope; finalize the documentation for publication.

**Done:**
- **Decision of record** ([ADR-0032](adr/0032-immutable-decision-of-record.md), OI-22):
  - the decision memo (`online/memo.py`, 92 B) is written `NX` before produce and
    returned by the T1 script on redelivery, in the same round trip;
  - `score_log_by_txn` (migration 0003) is append-only, keyed by log position, and
    `decision_of_record()` reads its first row;
  - the bake guard skips `replayed` records, which it used to count twice;
  - the chaos suite now requires redelivered records to be identical to the first.
- **Redis namespaces** (OI-23): an inventory and a guarded purge command. The spec-v2
  namespace was removed after verification.
- **Broker-restart fix**, found by the chaos suite: scorers and the persistence writer
  retry transient commit errors (`COORDINATOR_LOAD_IN_PROGRESS`) instead of exiting.
- **`make demo`** ran end to end on spec v3 ([summary](../reports/final/demo-spec-v3.txt)).
- **Chaos output** no longer overwrites a committed report: `make chaos` writes
  `build/chaos.json` unless `CHAOS_OUT` is set, and refuses an existing file under
  `reports/`.
- **Docs:** README rewritten for publication; LIMITATIONS gained the list of unverified
  performance targets; ARCHITECTURE §7, §10 and §11, WALKTHROUGH, BENCHMARKS and ADR-0031
  updated.

**Not done:** the items in LIMITATIONS, unchanged by this pass. No new scope (no
`/v1/score`, no soak, no AWS).

---

## Key risks

| Risk | Mitigation |
|---|---|
| 8 GB of RAM can't run everything at once (measured: about 6 GB swap in use before anything started) | Compose profiles with measured limits, Spark started on demand, the full integration suite on 16 GB CI runners, and swapping noted on every benchmark |
| The synthetic data is too easy, so the metrics mean little | Calibration loop in Phase 2, label noise, mimicry, and baselines always reported |
| Online and offline features diverge | Single spec, generated layouts, parity tests as a CI gate |
| Dependency drift breaks the full stack | Resolved: smoke test passed in Phase 0 and is re-run weekly in CI |
| AWS cost or access | Everything verifiable locally, and AWS steps run only when explicitly requested |

## Decisions from the project owner (2026-12-10)

1. **AWS stays optional, with no paid infrastructure for now.** Phase 7 delivers a locally
   verified SageMaker container and the deployment scripts. Nothing is deployed to AWS
   without an explicit request.
2. **The project will be public on GitHub.** CI/CD, repository standards, and GHCR image
   publishing (free for public repositories) are set up from Phase 0.

### 2026-12-11

3. **Spark is retained for distributed batch processing.** The online T2 path stays the
   snapshot aggregator (ADR-0016). Spark's role is batch: feature backfills and training
   extracts at a scale one process cannot handle. Phase 6 builds the Spark backfill and checks
   it against the reference engine with the same bit-level parity test that the online path
   passes.
4. **Performance targets never justify weaker correctness.** Open issues stay on
   the record until they are closed with evidence. Where a target and a correctness property
   conflict, the property wins and the target is reported as missed.

### 2026-12-11 (Phase 5 brief)

5. **Phase 5 focuses on C++ inference optimisation, numerical parity with the Python
   implementation, reproducible single-transaction and batch benchmarks, and the unified demo
   command.** The serving API moves to Phase 5b.
6. **Future promotion criteria include single-transaction latency and threshold stability,
   established before evaluation on fresh holdout data.** This is ADR-0020 (policy v3). No
   tuning against previously evaluated test data, and model correctness is never traded for
   a performance target.

### 2026-12-12 (Phase 6 brief)

7. **Phase 6 prioritises Spark batch processing, feature parity, drift detection, threshold
   stability, and evaluation on fresh holdout data under policy v3.** Remaining open issues
   stay tracked. Correctness is not compromised to meet benchmark targets, and measured
   results and trade-offs are documented. The retraining controller and the drift experiment
   therefore move to Phase 6b.

### 2026-12-12 (Phase 6b brief)

8. **OI-13:** operator-observable metrics remain the primary operational promotion
   criteria, and ground-truth metrics are secondary research diagnostics. Label maturity and
   incomplete-label bias were investigated before any policy change, and none was made
   (ADR-0025).
9. **Phase 6b** builds the retraining controller, automatic rollback and controlled drift
   experiments:
   - the development registry and the feature schema are made compatible before
     integration;
   - Spark's measured limitations stay documented;
   - existing data and artifacts are preserved.

### 2026-12-12 (Phase 8 brief)

10. **Commit** the policy v4 proposal and Phase 7 locally, without pushing (`8396593`).
11. **Policy v4:**
    - approved for a fresh pre-registered experiment;
    - the existing false-positive budgets and stability requirements are kept;
    - adopted as default only if independent validation supports it. It did not
      (ADR-0030).
12. **AWS** stays optional; no paid resources.
13. **Phase 8:**
    - priorities: correctness, performance, reliability, integration testing and
      reproducibility;
    - complete and polish the existing system, without expanding its scope;
    - document all remaining limitations, and prepare an architecture and repository
      walkthrough.

### 2026-12-12 (final stabilization brief)

14. **Commit** Phase 8 locally, without pushing (`1fe2415`).
15. **Priorities:** immutable first-decision records, replay-safe scoring and audit
    correctness (resolves OI-22: ADR-0032).
16. **Clean up retired Redis feature data** after verifying its namespace and that no active
    data is affected (OI-23).
17. **Policy v3 stays the default.** The unsuccessful recovery experiments are documented,
    and no further policy tuning is done against previously evaluated data.
18. **AWS** stays optional; no paid resources.
19. **Finalize** the README, diagrams, walkthrough, demo, benchmark summaries and technical
    docs for publication; no scope expansion.
