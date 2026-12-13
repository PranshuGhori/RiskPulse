# RiskPulse

**A real-time fraud detection platform for payment-card transactions**, built the way a
production system would be. It covers:
- streaming ingestion;
- point-in-time features computed identically offline and online;
- calibrated supervised and anomaly models with a C++ inference engine;
- replay-safe scoring with an immutable decision of record;
- historical storage;
- drift monitoring;
- governed retraining with automatic rollback.

Everything runs locally on Docker. AWS SageMaker is an optional model tier that has never
been deployed.

> **Status: complete locally, not deployed.** All phases (0–8 and a final stabilization
> pass) are built and tested on one laptop. CI is configured but has not run yet, because
> nothing has been pushed. The results include negative ones, reported as such:
> - **Retraining cannot yet recover from a new fraud pattern** caught in the review band.
>   Three attempts are recorded in [EXPERIMENTS](docs/EXPERIMENTS.md), the last one
>   pre-registered on a fresh seed; none promoted a model. Policy v3 stays the default.
> - **Several performance targets are unverified:**
>   - `POST /v1/score` is not built;
>   - 5,000/s with bounded lag is not established on this laptop.
>
>   They are listed in [LIMITATIONS §7](docs/LIMITATIONS.md#7-performance-targets-not-verified).

| | |
|---|---|
| Stack | Python 3.12 · C++20 · CQL/SQL · Kafka 4.4 (KRaft) · Redis 8 · Cassandra 5 · Spark 4.3 (batch) · scikit-learn · TensorFlow · FastAPI (model container) · Prometheus/Grafana · Docker · AWS SageMaker + Terraform (optional, never applied) |
| Quality gates | ruff · mypy `--strict` · pytest: about 300 unit tests (85 % coverage gate), 15 integration tests against live Kafka/Redis/Cassandra, a chaos suite · C++ tests under ASan/UBSan · promtool alert tests · pre-registration hash checks · CodeQL · Dependabot |
| Delivery | GitHub Actions: CI, plus a multi-arch image to GHCR with SBOM and provenance (configured; not yet run) |

## Architecture (as built)

```mermaid
flowchart LR
    SIM[Simulator<br/>seeded, agent-based] -->|txn.raw key=card<br/>txn.labels delayed| K[(Kafka)]
    K --> SC[Scoring workers<br/>Python + rp_native C++]
    SC <-->|T1: atomic Lua per txn<br/>T2: snapshot read<br/>decision memo| R[(Redis)]
    K --> T2[T2 snapshot aggregator] -->|versioned snapshots| R
    SC -->|txn.scored| K
    K --> PW[Persistence writer] --> C[(Cassandra<br/>history, labels,<br/>append-only score log)]
    K -->|txn.scored| G[Bake guard] -->|automatic rollback| REG[(Model registry)]
    REG -->|hot reload| SC
    BF[Offline backfill<br/>reference engine or Spark] --> CTRL[Retraining controller] -->|promotion policy| REG
    SC -->|metrics| P[Prometheus / Grafana<br/>drift and capacity alerts]
    REG -.->|package| SM[SageMaker container<br/>built locally, not deployed]
```

**One transaction, end to end:**
1. The scorer consumes a micro-batch from `txn.raw`.
2. One pipelined Redis round trip computes three tiers of features:
   - **T0** from the event;
   - **T1**, per-card velocity, de-duplicated by an atomic Lua script that stores the
     pre-transaction snapshot;
   - **T2**, entity aggregates read from point-in-time snapshots.
3. The model runs in process: C++ when it matches the Python reference within a fixed
   parity contract.
4. The decision is stored as a memo, then produced to `txn.scored`, then the offset is
   committed.

A crash anywhere redelivers the batch, and a redelivery re-emits the *first* decision
unchanged ([ADR-0032](docs/adr/0032-immutable-decision-of-record.md)).

**Where to read more:**
- [docs/WALKTHROUGH.md](docs/WALKTHROUGH.md): a guided tour of the code. Start here.
- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md): the design and its trade-offs, including
  where the built system differs from it.
- [docs/adr/](docs/adr/README.md): 32 decision records.

## What is worth looking at

- **Online/offline feature parity, bit for bit.** One reference engine
  (`features/engine.py`) is the executable spec. The Redis/Lua online path and a Spark
  batch backfill reproduce it exactly, and tests compare every feature as float32
  (ADR-0006, 0016, 0023).
- **Replay safety with an immutable decision of record.**
  - **Delivery:** at-least-once, with idempotent effects everywhere.
  - **Redelivery:** a redelivered transaction never double counts card state, and it
    re-emits its first decision even if T2 or the champion changed in between.
  - **Audit:** Cassandra appends every score keyed by its log position, so the first
    decision is never overwritten. Chaos tests kill and restart components mid-stream to
    check all of this (ADR-0006, 0017, 0032).
- **A C++ inference engine held to a pre-registered numerical contract.** Trees are
  bit-exact; probabilities are within the contract. It is 104× faster than the Python
  reference per transaction, and has a load-time self-check with fallback (ADR-0019).
- **Governance that can say no.**
  - **Promotion:** gated by a versioned policy whose thresholds are fixed on validation
    data.
  - **Evaluation:** every opening of held-out labels is recorded in an append-only ledger
    before it is read, and experiments are hashed before any data exists.
  - **Rollback:** a paired-canary bake guard rolls bad promotions back automatically.
  - **Outcomes:** the policy has refused to promote in every recovery experiment so far,
    and that is reported rather than tuned away (ADR-0015, 0026, 0027, 0030,
    [EXPERIMENTS](docs/EXPERIMENTS.md)).
- **Measured, not claimed.** Every number in [BENCHMARKS](docs/BENCHMARKS.md) has a kind
  (component, pipeline or end-to-end), a command and a committed raw result, and is
  labelled with the host's condition (ADR-0014).

## Quick start

Prerequisites: [uv](https://docs.astral.sh/uv/) and Docker with Compose v2. The full demo
needs about 3 GB of RAM for its containers.

```bash
make demo          # one command: demo models, image (compiles rp_native), the whole stack as
                   # its own compose project, an unseen population streamed at 500/s, a summary
make demo-status   # what it is doing now; Grafana and Prometheus URLs
make demo-down     # remove the demo's containers and volumes (the dev stack is not touched)
```

Development:

```bash
make install                       # Python 3.12 env, dev tools, git hooks
make check                         # lint + strict types + unit tests (no containers)
make up && make bootstrap          # Kafka + Redis + Cassandra; topics and migrations
make test-integration              # 15 tests against the live stack
make chaos                         # kill/restart scorer, T2, broker, Redis mid-stream
make verify-records                # pre-registration hashes, append-only ledger
make down                          # volumes are kept; `make reset` deletes them
```

<details>
<summary>Every other entry point (data, models, streaming, native engine, Spark, retraining, SageMaker)</summary>

```bash
make sim-data SIM_CONFIG=configs/simulator/small.yaml   # dataset in about 1 s
make sim-data                      # default 8-week dataset (4.47M transactions, ~20 s)
make features                      # point-in-time feature backfill (~4 min)
make baselines                     # train, calibrate and evaluate the baseline zoo (~3 min)
make models                        # + TensorFlow models and stacked ensemble (deep extra, ~6 min)
make external-ulb                  # public ULB data from OpenML, pinned SHA-256

# streaming path, each in its own terminal, after make up / bootstrap
make t2                            # T2 snapshot aggregator (metrics :9111)
make score                         # scoring worker (metrics :9110)
make persist                       # Kafka → Cassandra writer (metrics :9112)
make sim-stream                    # feed it
make bench-stream                  # or: the measured end-to-end benchmark
make up PROFILE="core observability"   # + Prometheus :9090, Grafana :3000

# native inference engine, needs a C++20 compiler
make native                        # build and install rp_native
make native-test                   # C++ tests under ASan/UBSan, incl. 20k fuzzed blobs
make bench-inference               # Python vs native vs standalone C++

# Spark (in Docker; no local JRE needed), drift, alert rules
make spark-test                    # Spark backfill, bit for bit against the reference
make drift-report FEATURES=data/features/default DAYS=7:35 REFERENCE=28:35 BY=7
make alerts-test                   # promtool: config check + alert-rule unit tests

# retraining and governance (feature spec v3)
make dev-registry                  # the spec-v3 dev registry, models/registry-v3
make models-check                  # can this code serve $(REGISTRY)?
make guard                         # bake guard: automatic rollback (metrics :9113)
make drift-experiment              # ADR-0027, ~38 min
make v4-validation                 # ADR-0030, ~1 h
make label-audit                   # ADR-0025 label maturity audit

# Redis housekeeping (ADR-0031)
uv run riskpulse infra redis-namespaces                    # keys and memory per namespace
uv run riskpulse infra purge-namespace <retired-spec>      # dry run; add --execute

# SageMaker model tier, locally. Nothing here touches AWS.
make sagemaker-image && make sagemaker-contract
make sagemaker-package             # model.tar.gz of $(REGISTRY) into build/sagemaker/
make tf-validate                   # terraform fmt + validate (never plan or apply)
uv run --extra aws riskpulse sagemaker plan-deploy --help  # prints AWS calls; sends nothing
```

</details>

**AWS is optional and costs money.** Every `riskpulse sagemaker plan-*` command prints the
exact calls it would make. It sends them only with `--execute --i-accept-aws-charges`, and
deploying refuses a model package that a human has not approved
([ADR-0029](docs/adr/0029-sagemaker-model-tier.md)). This repository has created no AWS
resources.

If a port clashes with another local service, see [CONTRIBUTING.md](CONTRIBUTING.md#development-setup).

## Results

All measured on one 8 GB Apple M3 under heavy swap, so treat them as indicative. Full
tables, methods and raw files: [BENCHMARKS](docs/BENCHMARKS.md#summary-as-of-the-final-stabilization-2026-12-12).

| | Result | Target |
|---|---|---|
| Model inference, one transaction (C++, component) | p99 **13.6 µs** | ≤ 50 µs ✅ |
| In-process scoring incl. Redis features and the decision memo | p50 **0.40 ms**, p99 **0.99 ms** | ≤ 1 / 5 ms ✅ |
| Faults mid-stream (scorer, T2, broker, Redis) | **0 lost, 0 double counted**; 33 of 33 redeliveries identical to the first record | ✅ locally |
| Online/offline and Spark/reference feature parity | **bit for bit** | ✅ |
| Streaming at 5,000/s, 2 scorers, end to end | 4,808–4,991 tx/s, p99 0.8–5.8 s over 3 runs, 0 lost | ⚠️ lag not bounded in 1 of 3 runs (OI-1) |
| `POST /v1/score` | not built | ❌ (OI-8) |
| Dataset generation | 4.47M transactions in 21 s, reproducible to the byte | — |

**Detection quality** (simulator, temporal split, thresholds fixed on validation, 95 %
card-level bootstrap CIs; [Phase 4 report](reports/phase4/simulator/REPORT.md), feature
spec v2). These test weeks had been opened before, so they report results and select
nothing (ADR-0015):

| Model | PR-AUC | Recall @ FPR 0.1 % | Realised FPR / recall at the 1 % threshold |
|---|---|---|---|
| Stacked ensemble | **0.685 [0.631, 0.731]** | **0.843 [0.820, 0.869]** | 1.18 % / 0.930: over the 1 % budget (OI-6) |
| Embeddings + MLP (TensorFlow) | 0.675 [0.628, 0.716] | 0.824 [0.797, 0.847] | 0.43 % / 0.894 |
| HistGradientBoosting | 0.646 [0.593, 0.690] | 0.831 [0.805, 0.859] | 0.64 % / 0.903 |
| Logistic regression | 0.616 [0.556, 0.662] | 0.778 [0.743, 0.809] | 0.78 % / 0.876 |
| Expert rules | 0.292 [0.244, 0.335] | 0.377 [0.341, 0.410] | 0.75 % / 0.497 |
| HGB, naive random split (leaky) | 0.757 | n/a | n/a |
| HGB on real ULB card data ([report](reports/phase2b/ulb/REPORT.md)) | 0.818 [0.733, 0.904] | 0.840 [0.758, 0.914] | 0.095 % / 0.840 (at the 0.1 % threshold) |

**How to read these numbers:**
- **Labels:** PR-AUC is against labels as an operator sees them (delayed chargebacks,
  including friendly fraud). Against simulator ground truth the ensemble reaches 0.945.
- **Serving model:** the serving spec-v3 registry's champion is an HGB. Its fresh-holdout
  run under policy v3 promoted no new champion
  ([ADR-0024](docs/adr/0024-fresh-holdout-evaluation-under-policy-v3.md)).

**Drift and retraining** ([EXPERIMENTS](docs/EXPERIMENTS.md)):
- **Detection works:** the label-matured trigger fired at the earliest decision the label
  horizon allows, with no false fires.
- **Recovery does not:** in three recorded attempts (policy v3; a v4 counterfactual on
  burned data; v4 on a fresh pre-registered seed), no retrained model passed the kept
  non-inferiority and stability gates.
- **Rollback:**
  - the default bake guard rolls back gross faults at 50,000 rows;
  - it misses under-flagging (OI-16);
  - guard v2 catches under-flagging, and is opt-in.

## Documentation

| | |
|---|---|
| [WALKTHROUGH](docs/WALKTHROUGH.md) | Study guide: the system as built, file by file |
| [ARCHITECTURE](docs/ARCHITECTURE.md) | Design, trade-offs, targets, resource budget |
| [LIMITATIONS](docs/LIMITATIONS.md) | Everything it does not do or has not shown, including unverified targets |
| [EXPERIMENTS](docs/EXPERIMENTS.md) | Every evaluation of held-out data, and the recovery record |
| [BENCHMARKS](docs/BENCHMARKS.md) | Every measured number, with method and raw result |
| [PLAN](docs/PLAN.md) | Phases, open issues (OI-n), the owner's decisions |
| [ADRs](docs/adr/README.md) · [SIMULATOR](docs/SIMULATOR.md) · [CHANGELOG](CHANGELOG.md) | |
| [CONTRIBUTING](CONTRIBUTING.md) · [SECURITY](SECURITY.md) | |

## Data notice

All data is synthetic. No real cardholder data is used or needed. Public datasets used for
independent validation (Phase 2b) are downloaded by each user under the dataset's own terms
and are never redistributed by this repository.

## License

[MIT](LICENSE)
