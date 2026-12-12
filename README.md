# RiskPulse

**A real-time fraud detection platform for payment-card transactions**, built the way a
production system would be: streaming ingestion, online feature computation, supervised and
anomaly models, low-latency scoring, historical storage, drift monitoring, and automated
retraining with rollback.

> **Status:** Phases 0–6 are complete:
> - foundations and the transaction simulator;
> - point-in-time features and calibrated baselines under a pre-registered promotion policy;
> - the streaming path (Kafka → Redis online features → scoring → Kafka → Cassandra), with
>   bit-exact online/offline parity;
> - TensorFlow models and a stacked ensemble, now the champion
>   ([ADR-0018](docs/adr/0018-deep-models-ensemble-and-decision-rules.md));
> - `rp_native`, a C++ inference engine held to a numerical parity contract with the Python
>   reference, 104× faster per transaction
>   ([ADR-0019](docs/adr/0019-native-inference-engine.md)), and `make demo`;
> - drift detection against a reference frozen with each model, with tested alert rules
>   ([ADR-0021](docs/adr/0021-drift-detection-and-alerting.md)); feature spec v3
>   ([ADR-0022](docs/adr/0022-feature-spec-v3-stationary-card-history.md)); and a Spark
>   backfill whose output is bit-identical to the reference engine's
>   ([ADR-0023](docs/adr/0023-spark-batch-backfill.md));
> - a pre-registered fresh-holdout run under promotion policy v3. It **promoted no
>   champion**: the leading models failed the threshold-stability gate, and the gate's
>   verdict matched what happened on test
>   ([ADR-0024](docs/adr/0024-fresh-holdout-evaluation-under-policy-v3.md)).
>
> Known gaps are tracked as
> [open issues before final completion](docs/PLAN.md#open-issues-before-final-completion):
> - which FPR the budgets should hold, as labelled or true, is an open owner decision
>   (OI-13);
> - the retraining controller, automatic rollback and the drift experiment are Phase 6b;
> - the HTTP serving API is Phase 5b;
> - TabFormer and IEEE-CIS are not yet evaluated;
> - CI has not run yet.
>
> Spark serves batch processing (ADR-0023); the online T2 path is an exact snapshot
> aggregator ([ADR-0016](docs/adr/0016-online-feature-path.md)).

| | |
|---|---|
| Stack | Python 3.12 · C++20 · SQL/CQL · Kafka 4.4 (KRaft) · Spark 4.3 · scikit-learn · TensorFlow · Redis 8 · Cassandra 5 · FastAPI · AWS SageMaker (optional) · Docker |
| Quality gates | ruff · mypy `--strict` · pytest (unit tests with an 85% coverage gate, plus integration tests against live Kafka, Redis and Cassandra) · CodeQL · Dependabot |
| Delivery | Multi-arch image to GHCR, with SBOM and provenance attestation |

## Architecture at a glance

```mermaid
flowchart LR
    SIM[Simulator] -->|txn.raw / txn.labels| K[(Kafka)]
    K --> SC[Scoring workers<br/>Python + C++]
    SC <--> R[(Redis<br/>online features)]
    K --> SP[T2 snapshot aggregator] --> R
    SC -->|txn.scored| K
    K --> PW[Persistence] --> C[(Cassandra)]
    K --> MON[Drift monitor] --> RT[Retraining] --> REG[(Model registry)] --> SC
    API[FastAPI] --> SC
```

The full design, with trade-offs: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md). The decision
records: [docs/adr/](docs/adr/README.md).

## Quick start

Prerequisites: [uv](https://docs.astral.sh/uv/) and Docker with Compose v2.

```bash
make demo                          # everything in one command: demo models, image, stack,
                                   # live scoring on the C++ engine, summary (Docker + uv; ~3 GB RAM)
make demo-status                   # what it is doing now; Grafana/Prometheus URLs
make demo-down                     # remove the demo (its own compose project and volumes)

make install                       # Python 3.12 env, dev tools, git hooks
make check                         # lint + strict types + unit tests

make sim-data SIM_CONFIG=configs/simulator/small.yaml   # dataset in about 1 s
uv run riskpulse sim summary data/sim/small

make sim-data                      # default 8-week dataset (4.47M transactions, ~20 s)
make features                      # point-in-time feature backfill (~4 min)
make baselines                     # train/calibrate/evaluate the baseline zoo (~3 min)
make models                        # Phase 4: + TensorFlow models and stacked ensemble (needs the deep extra, ~6 min)
make external-ulb                  # public ULB data from OpenML, pinned SHA-256

make up                            # Kafka + Redis + Cassandra (~1.5 GB of RAM)
make bootstrap                     # topics + Cassandra migrations (idempotent)
make health
uv run riskpulse sim stream -c configs/simulator/small.yaml --speedup 3600
make test-integration

make up PROFILE="core observability"   # + Prometheus :9090, Grafana :3000

# streaming path (Phase 3), each in its own terminal, after make up / bootstrap / baselines
make t2                            # T2 snapshot aggregator (metrics :9111)
make score                         # scoring worker (metrics :9110)
make persist                       # Kafka → Cassandra writer (metrics :9112)
make sim-stream                    # feed it
make bench-stream                  # or: the measured end-to-end benchmark

# native inference engine (Phase 5), needs a C++20 compiler
make native                        # build and install rp_native
make native-test                   # C++ tests under ASan/UBSan, incl. 20k fuzzed blobs
make bench-inference               # Python vs native vs standalone C++

# Phase 6: Spark (in Docker; no local JRE needed), drift, alert rules
make spark-image                   # JRE 17 + the spark extra
make spark-test                    # Spark backfill of the small dataset, bit for bit vs the reference
make backfill-spark DATASET=default
make drift-report FEATURES=data/features/default DAYS=7:35 REFERENCE=28:35 BY=7
make alerts-test                   # promtool: config check + alert-rule unit tests
```

If a port clashes with another local service, see [CONTRIBUTING.md](CONTRIBUTING.md#development-setup).

## Measured so far

From [docs/BENCHMARKS.md](docs/BENCHMARKS.md), measured on an 8 GB M3 under memory pressure:

| | |
|---|---|
| Dataset generation | 4.47M transactions (8 weeks, 50k customers) in **21 s**, 224 MB peak RSS, reproducible down to the byte |
| Kafka production (`acks=all`, idempotent) | **59k events/s** maximum. At a sustained 10k/s: ack p50 6.4 ms, p99 39 ms |
| Spark batch backfill | **Bit-identical** to the reference engine on all 6,114,697 rows of the fresh-v3 dataset. 357 s in local mode on 4 cores, against 228 s for the single-threaded reference: slower on one machine ([ADR-0023](docs/adr/0023-spark-batch-backfill.md), OI-14) |
| Online/offline feature parity | Every feature **bit for bit** (34 in spec v2; re-verified on spec v3's 32 in Phase 6) equal between the Redis online path and the offline reference (about 19.5k transactions; duplicate-delivery property and crash-before-commit tests included) |
| Scoring, one transaction, in process incl. Redis | Ensemble champion on the native engine: p50 **0.386 ms**, p99 **1.29 ms** (3 runs; target 1 ms / 5 ms). On the Python path it was 2.25 ms, which missed the target |
| Model inference, one transaction (component) | Ensemble: **11.0 µs** p50, **13.6 µs** p99 in C++ (target p99 ≤ 50 µs); 14.6 µs through Python including the decision policy, against 1,527 µs for the Python reference. Native batch throughput 110k rows/s. Native/Python parity on all 557,877 validation rows: trees bit-exact, probabilities within the [pre-registered contract](docs/adr/0019-native-inference-engine.md#3-numerics-and-the-parity-contract-fixed-before-measurement) |
| End to end (producer → Kafka → T2 + scorer → Kafka → consumer), logreg champion | **5,029 transactions/s** with 2 scorers, 0 lost; p50 35 ms. At 2,000/s: p50 19 ms, p99 63 ms. Tails at 5k/s are queueing on a contended laptop ([details](docs/BENCHMARKS.md#phase-3-streaming-path)) |

**Fresh holdout, policy v3, spec v3** (new seed, pre-registered, opened once;
[ADR-0024](docs/adr/0024-fresh-holdout-evaluation-under-policy-v3.md)). No champion was
promoted. The two tied leaders failed G7 at the decline level. Test PR-AUC on eventual
labels: ensemble 0.738 [0.690, 0.784], MLP 0.733, HGB 0.722. The ensemble's decline FPR on
test is 1.56× its budget on labels and 1.06× on ground truth.

Detection quality, with a temporal split and label cutoff, thresholds fixed on validation,
and 95 % card-level bootstrap CIs. All simulator rows come from one run, the
[Phase 4 report](reports/phase4/simulator/REPORT.md) (feature spec v2). The test weeks have
been opened before, so they report results but do not select models (ADR-0015):

| Model (simulator test weeks) | PR-AUC | Recall @ FPR 0.1 % | Realised FPR / recall at the 1 % threshold |
|---|---|---|---|
| **Stacked ensemble (Phase 4 champion)** | **0.685 [0.631, 0.731]** | **0.843 [0.820, 0.869]** | **1.18 % / 0.930**: over the 1 % budget (OI-6) |
| Embeddings + MLP (TensorFlow, NumPy-served) | 0.675 [0.628, 0.716] | 0.824 [0.797, 0.847] | 0.43 % / 0.894 |
| HistGradientBoosting | 0.646 [0.593, 0.690] | 0.831 [0.805, 0.859] | 0.64 % / 0.903 |
| Random forest | 0.631 [0.569, 0.681] | 0.824 [0.789, 0.848] | 0.74 % / 0.890 |
| Logistic regression (Phase 3 champion) | 0.616 [0.556, 0.662] | 0.778 [0.743, 0.809] | 0.78 % / 0.876 |
| Expert rules | 0.292 [0.244, 0.335] | 0.377 [0.341, 0.410] | 0.75 % / 0.497 |
| Same HGB, naive random split (leaky) | 0.757 | n/a | n/a |
| HGB on real ULB card data ([report](reports/phase2b/ulb/REPORT.md)) | 0.818 [0.733, 0.904] | 0.840 [0.758, 0.914] | 0.095 % / 0.840 (at the 0.1 % threshold) |

PR-AUC is measured against labels as an operator sees them (delayed chargebacks, including
friendly fraud). Against simulator ground truth, the ensemble reaches 0.945 and HGB 0.901. Scoring latency is
measured end to end in Phase 3 with logreg (table above). Component numbers (feature engine,
model inference) are in [docs/BENCHMARKS.md](docs/BENCHMARKS.md) and are labelled as such
([ADR-0014](docs/adr/0014-benchmark-taxonomy.md)).

## Documentation

- [Architecture](docs/ARCHITECTURE.md) · [Plan](docs/PLAN.md) · [ADRs](docs/adr/README.md)
- [Simulator](docs/SIMULATOR.md) · [Benchmarks](docs/BENCHMARKS.md)
- [Contributing](CONTRIBUTING.md) · [Security](SECURITY.md) · [Changelog](CHANGELOG.md)

## Data notice

All data is synthetic. No real cardholder data is used or needed. Public datasets used for
independent validation (Phase 2b) are downloaded by each user under the dataset's own terms
and are never redistributed by this repository.

## License

[MIT](LICENSE)
