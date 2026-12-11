"""``riskpulse`` command-line interface."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Annotated

import typer

from riskpulse import __version__
from riskpulse.config.settings import get_settings
from riskpulse.observability.logging import configure_logging, get_logger

app = typer.Typer(no_args_is_help=True, add_completion=False, help="RiskPulse platform CLI")
sim_app = typer.Typer(no_args_is_help=True, help="Transaction simulator")
infra_app = typer.Typer(no_args_is_help=True, help="Infrastructure provisioning and health")
app.add_typer(sim_app, name="sim")
app.add_typer(infra_app, name="infra")

log = get_logger("riskpulse.cli")

ConfigOpt = Annotated[Path, typer.Option("--config", "-c", exists=True, dir_okay=False)]
SeedOpt = Annotated[int | None, typer.Option(help="Override the config seed")]
DaysOpt = Annotated[int | None, typer.Option(help="Override the number of simulated days")]
CustOpt = Annotated[int | None, typer.Option("--customers", help="Override population size")]


@app.callback()
def _main() -> None:
    obs = get_settings().observability
    configure_logging("riskpulse-cli", obs.log_level, obs.log_json)


@app.command()
def version() -> None:
    """Print the package version."""
    typer.echo(__version__)


def _load_sim_config(config: Path, seed: int | None, days: int | None, customers: int | None):  # type: ignore[no-untyped-def]
    from riskpulse.simulator.config import SimulatorConfig

    return SimulatorConfig.from_yaml(
        config, seed=seed, days=days, **{"population.n_customers": customers}
    )


@sim_app.command("generate")
def sim_generate(
    config: ConfigOpt,
    out: Annotated[Path, typer.Option("--out", "-o", help="Output dataset directory")],
    seed: SeedOpt = None,
    days: DaysOpt = None,
    customers: CustOpt = None,
    overwrite: Annotated[bool, typer.Option(help="Replace an existing dataset")] = False,
) -> None:
    """Generate a reproducible Parquet dataset (with manifest)."""
    from riskpulse.simulator.sinks.parquet import generate_dataset

    cfg = _load_sim_config(config, seed, days, customers)
    manifest = generate_dataset(cfg, out, overwrite=overwrite)
    typer.echo(
        json.dumps(
            {k: manifest[k] for k in ("dataset", "fingerprint", "fraud_rate", "counts",
                                       "generation_seconds")},
            indent=2,
        )
    )  # fmt: skip


@sim_app.command("stream")
def sim_stream(
    config: ConfigOpt,
    rate: Annotated[float | None, typer.Option(help="Fixed events/second")] = None,
    speedup: Annotated[float | None, typer.Option(help="Event-time replay speed factor")] = None,
    max_events: Annotated[int | None, typer.Option(help="Stop after N events")] = None,
    skip_events: Annotated[int, typer.Option(help="Resume: skip the first N events")] = 0,
    prefetch: Annotated[
        bool,
        typer.Option(help="Generate on a background thread (steadier pacing; ~17% lower peak)"),
    ] = True,
    seed: SeedOpt = None,
    days: DaysOpt = None,
    customers: CustOpt = None,
) -> None:
    """Stream the simulation into Kafka (txn.raw + txn.labels) in event-time order."""
    from confluent_kafka import Producer

    from riskpulse.observability.metrics import build_info, serve_metrics
    from riskpulse.simulator.pacing import (
        Pacer,
        RatePacer,
        SpeedupPacer,
        UnpacedPacer,
    )
    from riskpulse.simulator.sinks.kafka import KafkaStreamer, producer_config

    if rate is not None and speedup is not None:
        raise typer.BadParameter("use either --rate or --speedup, not both")
    settings = get_settings()
    if settings.observability.metrics_port:
        build_info("simulator")
        serve_metrics(settings.observability.metrics_port)

    pacer: Pacer = RatePacer(rate) if rate else SpeedupPacer(speedup) if speedup else UnpacedPacer()
    cfg = _load_sim_config(config, seed, days, customers)
    producer = Producer(
        producer_config(settings.kafka.bootstrap_servers, f"{settings.kafka.client_id}-simulator")
    )
    streamer = KafkaStreamer(
        cfg,
        producer,
        pacer,
        max_events=max_events,
        skip_events=skip_events,
        prefetch=prefetch,
    )
    streamer.install_signal_handlers()
    stats = streamer.run()
    typer.echo(
        json.dumps(
            {
                "transactions": stats.transactions,
                "labels": stats.labels,
                "delivered": stats.delivered,
                "failed": stats.failed,
                "wall_seconds": round(stats.wall_seconds, 2),
                "events_per_second": round(stats.events_per_second),
            }
        )
    )
    if stats.failed:
        raise typer.Exit(code=1)


@sim_app.command("summary")
def sim_summary(path: Annotated[Path, typer.Argument(exists=True, file_okay=False)]) -> None:
    """Summarise a generated dataset: volumes, fraud mix, label delay."""
    import pyarrow.compute as pc
    import pyarrow.dataset as ds

    from riskpulse.simulator.sinks.parquet import load_manifest

    manifest = load_manifest(path)
    truth = ds.dataset(path / "ground_truth", format="parquet", partitioning="hive").to_table()
    delay_h = pc.divide(
        pc.cast(pc.subtract(truth["label_ts"], truth["event_ts"]), "int64"), 3_600_000
    )
    typer.echo(
        json.dumps(
            {
                "dataset": manifest["dataset"],
                "fingerprint": manifest["fingerprint"][:16],
                "counts": manifest["counts"],
                "fraud_rate": manifest["fraud_rate"],
                "label_delay_hours_p50": pc.approximate_median(delay_h).as_py(),
                "reported_share": pc.mean(pc.cast(truth["reported"], "int8")).as_py(),
            },
            indent=2,
        )
    )


@infra_app.command("bootstrap")
def infra_bootstrap(
    kafka: Annotated[bool, typer.Option(help="Provision Kafka topics")] = True,
    cassandra: Annotated[bool, typer.Option(help="Apply Cassandra migrations")] = True,
) -> None:
    """Idempotently provision Kafka topics and apply Cassandra migrations."""
    from riskpulse.infra.bootstrap import bootstrap_cassandra, bootstrap_kafka

    settings = get_settings()
    if kafka:
        typer.echo(json.dumps({"kafka_topics": bootstrap_kafka(settings)}))
    if cassandra:
        typer.echo(json.dumps({"cassandra_migrations_applied": bootstrap_cassandra(settings)}))


@infra_app.command("health")
def infra_health() -> None:
    """Check connectivity to Kafka, Redis and Cassandra. Exit code 1 if any is down."""
    from riskpulse.infra.bootstrap import check_health

    results = check_health(get_settings())
    for r in results:
        typer.echo(f"{'OK ' if r.ok else 'FAIL'} {r.component:10s} {r.detail}")
    if not all(r.ok for r in results):
        sys.exit(1)


# --------------------------------------------------------------------------- features / ML
# ML imports are lazy: scikit-learn is the optional ``ml`` extra.
features_app = typer.Typer(no_args_is_help=True, help="Feature engineering")
train_app = typer.Typer(no_args_is_help=True, help="Model training and evaluation")
models_app = typer.Typer(no_args_is_help=True, help="Model registry: stages and rollback")
app.add_typer(features_app, name="features")
app.add_typer(train_app, name="train")
app.add_typer(models_app, name="models")

RegistryOpt = Annotated[Path, typer.Option("--registry", help="Model registry root")]
DEFAULT_REGISTRY = Path("models/registry")


def _days(value: str) -> tuple[int, int]:
    a, _, b = value.partition(":")
    return int(a), int(b)


@features_app.command("backfill")
def features_backfill(
    dataset: Annotated[Path, typer.Argument(exists=True, file_okay=False)],
    out: Annotated[Path, typer.Option("--out", "-o", help="Feature output directory")],
) -> None:
    """Replay a dataset through the reference feature engine (point-in-time correct)."""
    from riskpulse.features.backfill import backfill

    m = backfill(dataset, out)
    m.pop("features")
    typer.echo(json.dumps(m, indent=2))


@train_app.command("baselines")
def train_baselines(
    features: Annotated[Path, typer.Argument(exists=True, file_okay=False)],
    report_dir: Annotated[Path, typer.Option("--report-dir", help="Where to write reports")],
    registry: RegistryOpt = DEFAULT_REGISTRY,
    train: Annotated[str, typer.Option(help="Train days start:end (end exclusive)")] = "7:28",
    valid: Annotated[str, typer.Option(help="Validation days start:end")] = "28:35",
    test: Annotated[str, typer.Option(help="Test days start:end")] = "42:56",
    cutoff: Annotated[int, typer.Option(help="Label cutoff day (= training time)")] = 42,
    neg_rate: Annotated[float, typer.Option(help="Training negative sampling rate")] = 0.2,
    n_boot: Annotated[int, typer.Option(help="Bootstrap replicates for CIs")] = 200,
    seed: Annotated[int, typer.Option(help="Random seed")] = 0,
    ablations: Annotated[bool, typer.Option(help="Run oracle and naive-split ablations")] = True,
    ledger: Annotated[
        Path, typer.Option(help="Evaluation ledger (ADR-0015): every opened test set is logged")
    ] = Path("reports/evaluation_ledger.jsonl"),
    deep: Annotated[
        bool, typer.Option(help="Add the TensorFlow models and the stacked ensemble (ADR-0018)")
    ] = False,
    novelty: Annotated[
        bool, typer.Option(help="With --deep: run the held-out attack type ablation")
    ] = True,
) -> None:
    """Train, calibrate and evaluate the model zoo under the temporal protocol."""
    from riskpulse.ml.data import TemporalSplit
    from riskpulse.ml.experiment import ExperimentConfig, run_experiment

    cfg = ExperimentConfig(
        split=TemporalSplit(_days(train), _days(valid), _days(test), cutoff),
        neg_sample_rate=neg_rate,
        seed=seed,
        n_boot=n_boot,
        run_ablations=ablations,
        ledger=str(ledger),
        deep=deep,
        novelty=novelty,
    )
    r = run_experiment(features, report_dir, registry, cfg)
    typer.echo(
        json.dumps(
            {
                "champion": r["champion"],
                "degraded": r.get("degraded_model"),
                "bundles": r.get("registered_bundles"),
                "report": str(report_dir / "REPORT.md"),
                "wall_seconds": r["wall_seconds"],
            },
        )
    )


@train_app.command("novelty")
def train_novelty(
    features: Annotated[Path, typer.Argument(exists=True, file_okay=False)],
    report_dir: Annotated[Path, typer.Option("--report-dir", help="An existing --deep report")],
    ledger: Annotated[Path, typer.Option(help="Evaluation ledger (ADR-0015)")] = Path(
        "reports/evaluation_ledger.jsonl"
    ),
) -> None:
    """Re-run only the novelty ablation of a --deep report (decides nothing)."""
    from riskpulse.ml.experiment import rerun_novelty

    nov = rerun_novelty(features, report_dir, ledger)
    typer.echo(json.dumps({"types": list(nov["types"]), "report": str(report_dir / "REPORT.md")}))


@models_app.command("list")
def models_list(registry: RegistryOpt = DEFAULT_REGISTRY) -> None:
    """List registered bundles with their stage."""
    from riskpulse.ml.registry import Registry

    reg = Registry(registry)
    champion = reg.champion()
    for path in sorted((registry / "bundles").iterdir()):
        if path.name.startswith("."):
            continue
        b = reg.get(path.name)
        mark = "*" if b.bundle_id == champion else " "
        typer.echo(
            f"{mark} {b.bundle_id} {reg.stage_of(b.bundle_id)!s:10s} {b.card.get('model', '?'):18s}"
            f" spec={b.card['feature_spec_version']} at={b.card['registered_at']}"
        )


@models_app.command("promote")
def models_promote(
    bundle_id: str,
    stage: Annotated[str, typer.Option(help="candidate | shadow | champion")] = "champion",
    reason: Annotated[str, typer.Option(help="Why (recorded in history)")] = "",
    registry: RegistryOpt = DEFAULT_REGISTRY,
) -> None:
    """Move a bundle to a stage. Promoting a champion demotes the current one."""
    from riskpulse.ml.registry import Registry, Stage

    Registry(registry).promote(bundle_id, Stage(stage), reason=reason)
    typer.echo(f"{bundle_id} -> {stage}")


@models_app.command("rollback")
def models_rollback(
    reason: Annotated[str, typer.Option(help="Why (recorded in history)")],
    registry: RegistryOpt = DEFAULT_REGISTRY,
) -> None:
    """Restore the previous champion (atomic pointer flip)."""
    from riskpulse.ml.registry import Registry

    typer.echo(f"champion is now {Registry(registry).rollback(reason=reason)}")


# --------------------------------------------------------------------------- external data
external_app = typer.Typer(no_args_is_help=True, help="Public datasets (Phase 2b validation)")
app.add_typer(external_app, name="external")


@external_app.command("list")
def external_list() -> None:
    """Show registered public datasets, licences and whether they are present locally."""
    from riskpulse.external.registry import DATASETS, DatasetUnavailableError, verify

    for ds in DATASETS.values():
        try:
            verify(ds)
            status = "present"
        except DatasetUnavailableError:
            status = "missing"
        typer.echo(f"{ds.name:10s} {ds.acquisition:9s} {status:8s} {ds.title}")
        typer.echo(f"{'':10s} licence: {ds.licence}")


@external_app.command("fetch")
def external_fetch(name: str) -> None:
    """Download an automatically fetchable dataset and verify its pinned SHA-256."""
    from riskpulse.external.registry import DATASETS, fetch

    typer.echo(str(fetch(DATASETS[name])))


@external_app.command("prepare")
def external_prepare(
    name: Annotated[str, typer.Argument(help="tabformer | ieee_cis")],
    label_delay_days: Annotated[float, typer.Option(help="Assumed report delay")] = 30.0,
    start: Annotated[str | None, typer.Option(help="TabFormer window start (ISO date)")] = None,
    end: Annotated[str | None, typer.Option(help="TabFormer window end (ISO date)")] = None,
    max_users: Annotated[int | None, typer.Option(help="TabFormer: keep users < N")] = None,
) -> None:
    """Convert a manually downloaded dataset to the canonical layout."""
    from riskpulse.external import adapters
    from riskpulse.external.registry import DATASETS, dataset_dir, verify

    ds = DATASETS[name]
    sources = verify(ds)
    d = dataset_dir(name)
    if name == "tabformer":
        df = adapters.tabformer_frame(d / ds.files[0], start=start, end=end, max_users=max_users)
        params = {"start": start, "end": end, "max_users": max_users}
    elif name == "ieee_cis":
        df = adapters.ieee_frame(d / ds.files[0], d / ds.files[1])
        params = {}
    else:
        raise typer.BadParameter(f"{name} has no transaction-level adapter")
    m = adapters.write_canonical(
        df, d / "canonical", dataset=name, sources=sources,
        label_delay_days=label_delay_days, params=params,
    )  # fmt: skip
    typer.echo(json.dumps({k: m[k] for k in ("dataset", "rows", "frauds", "days")}))


@external_app.command("run")
def external_run(
    name: str,
    report_root: Annotated[Path, typer.Option(help="Report root")] = Path("reports/phase2b"),
    n_boot: Annotated[int, typer.Option(help="Bootstrap replicates")] = 200,
) -> None:
    """Run the Phase 2 protocol on a public dataset and write its report."""
    from riskpulse.external.registry import dataset_dir
    from riskpulse.simulator.sinks.parquet import load_manifest

    if name == "ulb":
        from riskpulse.external.ulb import run_ulb

        r = run_ulb(report_root / name, n_boot=n_boot)
        typer.echo(json.dumps({"champion": r["champion"], "wall_seconds": r["wall_seconds"]}))
        return

    from riskpulse.external.adapters import split_days_for
    from riskpulse.features.backfill import backfill
    from riskpulse.ml.data import TemporalSplit
    from riskpulse.ml.experiment import ExperimentConfig, run_experiment

    canonical = dataset_dir(name) / "canonical"
    man = load_manifest(canonical)
    tr, va, te, cutoff = split_days_for(man["days"], man["label_delay_days"])
    features = dataset_dir(name) / "features"
    backfill(canonical, features)
    cfg = ExperimentConfig(split=TemporalSplit(tr, va, te, cutoff), n_boot=n_boot)
    r = run_experiment(features, report_root / name, None, cfg)
    typer.echo(json.dumps({"champion": r["champion"], "wall_seconds": r["wall_seconds"]}))


# --------------------------------------------------------------------------- Phase 3 stream
stream_app = typer.Typer(no_args_is_help=True, help="Online services: scorer, T2, persistence")
app.add_typer(stream_app, name="stream")

NamespaceOpt = Annotated[
    str | None,
    typer.Option(help="Redis key namespace (default: the feature spec version)"),
]
IdleExitOpt = Annotated[
    float | None, typer.Option(help="Exit after this many idle seconds (bounded runs)")
]


def _service_metrics(service: str) -> None:
    from riskpulse.observability.metrics import build_info, serve_metrics

    port = get_settings().observability.metrics_port
    if port:
        build_info(service)
        serve_metrics(port)


@stream_app.command("score")
def stream_score(
    registry: RegistryOpt = DEFAULT_REGISTRY,
    group: Annotated[str, typer.Option(help="Consumer group")] = "riskpulse-scorer",
    namespace: NamespaceOpt = None,
    batch_max: Annotated[int, typer.Option(help="Max transactions per micro-batch")] = 500,
    offset_reset: Annotated[str, typer.Option(help="earliest | latest")] = "earliest",
    max_events: Annotated[int | None, typer.Option(help="Stop after N events")] = None,
    idle_exit: IdleExitOpt = None,
) -> None:
    """Score txn.raw into txn.scored (at-least-once, idempotent; ADR-0017)."""
    from riskpulse.features.spec import FEATURE_SPEC_VERSION
    from riskpulse.online.scoring import ScoringWorker

    s = get_settings()
    _service_metrics("scorer")
    worker = ScoringWorker(
        bootstrap=s.kafka.bootstrap_servers, redis_url=s.redis.url, registry=registry,
        group=group, namespace=namespace or FEATURE_SPEC_VERSION, batch_max=batch_max,
        offset_reset=offset_reset, redis_timeout_s=s.redis.socket_timeout_s,
        max_events=max_events, idle_exit_s=idle_exit,
    )  # fmt: skip
    worker.install_signal_handlers()
    typer.echo(json.dumps({"handled": worker.run()}))


@stream_app.command("t2")
def stream_t2(
    checkpoint: Annotated[Path, typer.Option(help="Checkpoint file")] = Path(
        "data/checkpoints/t2.pkl"
    ),
    namespace: NamespaceOpt = None,
    group: Annotated[str, typer.Option(help="Group for offset/lag reporting")] = "riskpulse-t2",
    retention_s: Annotated[
        float | None, typer.Option(help="Event-time version retention; omit for 15 min")
    ] = None,
    start: Annotated[
        str, typer.Option(help="earliest | latest (without a checkpoint)")
    ] = "earliest",
    idle_exit: IdleExitOpt = None,
) -> None:
    """Aggregate T2 snapshots from txn.raw + txn.labels into Redis (ADR-0016)."""
    from riskpulse.features.spec import FEATURE_SPEC_VERSION
    from riskpulse.online.aggregator import AggregatorService

    s = get_settings()
    _service_metrics("t2-aggregator")
    svc = AggregatorService(
        bootstrap=s.kafka.bootstrap_servers, redis_url=s.redis.url, checkpoint=checkpoint,
        namespace=namespace or FEATURE_SPEC_VERSION, group=group,
        retention_ms=int(retention_s * 1000) if retention_s else 15 * 60_000,
        start=start, idle_exit_s=idle_exit,
    )  # fmt: skip
    svc.install_signal_handlers()
    svc.run()


@stream_app.command("persist")
def stream_persist(
    group: Annotated[str, typer.Option(help="Consumer group")] = "riskpulse-persist",
    idle_exit: IdleExitOpt = None,
) -> None:
    """Upsert txn.raw, txn.scored and txn.labels into Cassandra."""
    from riskpulse.online.persist import PersistenceWriter

    _service_metrics("persistence-writer")
    w = PersistenceWriter(get_settings(), group=group, idle_exit_s=idle_exit)
    w.install_signal_handlers()
    typer.echo(json.dumps({"written": w.run()}))
