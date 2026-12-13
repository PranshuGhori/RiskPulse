"""``riskpulse`` command-line interface."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Annotated, Any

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


@infra_app.command("redis-namespaces")
def infra_redis_namespaces() -> None:
    """List Redis namespaces: keys, key kinds, idle time, estimated memory (OI-23)."""
    import redis

    from riskpulse.online.namespaces import inventory

    r = redis.Redis.from_url(get_settings().redis.url)
    stats = sorted(inventory(r).values(), key=lambda s: -s.keys)
    typer.echo(json.dumps([s.to_dict() for s in stats], indent=2))


@infra_app.command("purge-namespace")
def infra_purge_namespace(
    namespace: Annotated[str, typer.Argument(help="e.g. a retired feature-spec version")],
    execute: Annotated[bool, typer.Option(help="Delete; without it, only report")] = False,
    min_idle_s: Annotated[int, typer.Option(help="Refuse if any key was used more recently")] = (
        3_600
    ),
) -> None:
    """Delete a retired Redis namespace. Never the serving one, never one in use (OI-23)."""
    import redis

    from riskpulse.online.namespaces import PurgeRefusedError, purge

    r = redis.Redis.from_url(get_settings().redis.url)
    try:
        report = purge(r, namespace, execute=execute, min_idle_s=min_idle_s)
    except PurgeRefusedError as exc:
        typer.echo(f"refused: {exc}", err=True)
        raise typer.Exit(2) from exc
    typer.echo(json.dumps(report, indent=2))


# --------------------------------------------------------------------------- features / ML
# ML imports are lazy: scikit-learn is the optional ``ml`` extra.
features_app = typer.Typer(no_args_is_help=True, help="Feature engineering")
train_app = typer.Typer(no_args_is_help=True, help="Model training and evaluation")
models_app = typer.Typer(no_args_is_help=True, help="Model registry: stages and rollback")
app.add_typer(features_app, name="features")
app.add_typer(train_app, name="train")
app.add_typer(models_app, name="models")

RegistryOpt = Annotated[Path, typer.Option("--registry", help="Model registry root")]
DEFAULT_REGISTRY = Path("models/registry-v3")  # per feature spec; v2 stays in models/registry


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


@features_app.command("backfill-spark")
def features_backfill_spark(
    dataset: Annotated[Path, typer.Argument(exists=True, file_okay=False)],
    out: Annotated[Path, typer.Option("--out", "-o", help="Feature output directory")],
    master: Annotated[str, typer.Option(help="Spark master URL")] = "local[*]",
    driver_memory: Annotated[str, typer.Option(help="Spark driver JVM heap")] = "2g",
    check_against: Annotated[
        Path | None,
        typer.Option(help="A reference backfill to compare with, bit for bit (exit 1 if not)"),
    ] = None,
) -> None:
    """The same backfill, distributed by entity on Spark (ADR-0023; needs a JRE)."""
    from riskpulse.features.spark_backfill import compare_backfills, spark_backfill

    m = spark_backfill(dataset, out, master=master, driver_memory=driver_memory)
    m.pop("features")
    if check_against is not None:
        m["parity"] = compare_backfills(check_against, out)
        m["parity"]["columns"] = {
            k: v for k, v in m["parity"]["columns"].items() if v["rows_differing"]
        }
    typer.echo(json.dumps(m, indent=2))
    if check_against is not None and not m["parity"]["identical"]:
        raise typer.Exit(1)


@features_app.command("compare")
def features_compare(
    a: Annotated[Path, typer.Argument(exists=True, file_okay=False)],
    b: Annotated[Path, typer.Argument(exists=True, file_okay=False)],
) -> None:
    """Compare two backfills row by row, bit for bit (exit 1 unless identical)."""
    from riskpulse.features.spark_backfill import compare_backfills

    r = compare_backfills(a, b)
    typer.echo(json.dumps(r, indent=2))
    if not r["identical"]:
        raise typer.Exit(1)


@train_app.command("baselines")
def train_baselines(
    features: Annotated[Path, typer.Argument(exists=True, file_okay=False)],
    report_dir: Annotated[Path, typer.Option("--report-dir", help="Where to write reports")],
    registry: RegistryOpt = DEFAULT_REGISTRY,
    policy: Annotated[
        int, typer.Option(help="Promotion policy: 3 (ADR-0020, default) or 2 (Phase 4 records)")
    ] = 3,
    train: Annotated[str | None, typer.Option(help="Train days start:end (end exclusive)")] = None,
    valid: Annotated[str | None, typer.Option(help="Validation days start:end")] = None,
    stability: Annotated[
        str | None, typer.Option(help="Stability window start:end (policy 3; ADR-0020)")
    ] = None,
    test: Annotated[str | None, typer.Option(help="Test days start:end")] = None,
    cutoff: Annotated[int | None, typer.Option(help="Label cutoff day (= training time)")] = None,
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
    """Train, calibrate and evaluate the model zoo under the temporal protocol.

    The layout defaults follow the policy: v3 uses TemporalSplit.policy_v3() (a 77-day
    dataset with a stability window), v2 the Phase 2-4 layout. Any option overrides it. A
    custom layout under v3 must also name its stability window: the default one is never
    mixed into windows given by hand.
    """
    from riskpulse.ml.data import TemporalSplit
    from riskpulse.ml.experiment import ExperimentConfig, run_experiment

    base = TemporalSplit.policy_v3() if policy >= 3 else TemporalSplit()
    custom = any(v is not None for v in (train, valid, test, cutoff))
    split = TemporalSplit(
        _days(train) if train else base.train_days,
        _days(valid) if valid else base.valid_days,
        _days(test) if test else base.test_days,
        cutoff if cutoff is not None else base.label_cutoff_day,
        _days(stability) if stability else (None if custom else base.stability_days),
    )
    cfg = ExperimentConfig(
        split=split,
        policy_major=policy,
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


@train_app.command("label-audit")
def train_label_audit(
    features: Annotated[Path, typer.Argument(exists=True, file_okay=False)],
    report_dir: Annotated[Path, typer.Option("--report-dir", help="A burned run's report")],
    out: Annotated[Path, typer.Option("--out", "-o", help="Audit output directory")],
    models: Annotated[
        str, typer.Option(help="Candidates to rebuild and audit, comma-separated")
    ] = "logreg,random_forest,hgb,mlp,ensemble",
    ledger: Annotated[Path, typer.Option(help="Evaluation ledger (ADR-0015)")] = Path(
        "reports/evaluation_ledger.jsonl"
    ),
) -> None:
    """Label maturity and incomplete-label bias of a run's thresholds (ADR-0025, no decision)."""
    from riskpulse.ml.label_audit import run_label_audit

    names = tuple(m for m in models.split(",") if m)
    run_label_audit(features, report_dir, out, ledger=ledger, names=names)
    typer.echo(json.dumps({"report": str(out / "REPORT.md")}))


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


@models_app.command("export-native")
def models_export_native(
    bundle_id: str,
    out: Annotated[Path, typer.Option("--out", "-o", help="Blob file to write")],
    registry: RegistryOpt = DEFAULT_REGISTRY,
) -> None:
    """Write a bundle's rp_native blob (for the standalone C++ benchmark; ADR-0019 §2)."""
    from riskpulse.ml.native import export
    from riskpulse.ml.registry import Registry

    blob, _ = export(Registry(registry).load(bundle_id))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(blob)
    typer.echo(json.dumps({"bundle": bundle_id, "out": str(out), "bytes": len(blob)}))


@models_app.command("parity")
def models_parity(
    bundle_id: str,
    features: Annotated[Path, typer.Argument(help="Feature directory (backfill output)")],
    out: Annotated[Path | None, typer.Option("--out", "-o", help="JSON report")] = None,
    registry: RegistryOpt = DEFAULT_REGISTRY,
) -> None:
    """Native vs Python on every validation-window row (ADR-0019 §3). Never reads test rows."""
    from riskpulse.ml.data import TemporalSplit, load_split, start_ms_of
    from riskpulse.ml.native import build_engine, export, parity_chunked
    from riskpulse.ml.registry import Registry

    split = TemporalSplit()
    cutoff = start_ms_of(features) + split.label_cutoff_day * 86_400_000
    valid = load_split(features, "valid", split.valid_days, cutoff)
    scorer = Registry(registry).load(bundle_id).single_threaded()
    blob, _ = export(scorer)
    report = {
        "bundle": bundle_id,
        "model": type(scorer.model).__name__,
        "calibration": scorer.calibrator.method,
        "window": {"name": "valid", "days": list(split.valid_days)},
        **parity_chunked(scorer, build_engine(blob), valid.X),
    }
    text = json.dumps(report, indent=2, sort_keys=True)
    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text + "\n")
    typer.echo(text)
    if not report["passed"]:
        raise typer.Exit(1)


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
    drift_window: Annotated[
        int, typer.Option(help="Rows in the drift monitor's window (0: off; ADR-0021)")
    ] = 50_000,
    reload_every: Annotated[
        float, typer.Option(help="Seconds between registry pointer checks (0: never; ADR-0026)")
    ] = 2.0,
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
        max_events=max_events, idle_exit_s=idle_exit, engine=s.scoring.engine,
        drift_window=drift_window, reload_every_s=reload_every,
        dedupe_window_s=s.redis.dedupe_window_s,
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


# --------------------------------------------------------------------------- demo
monitor_app = typer.Typer(no_args_is_help=True, help="Drift monitoring (ADR-0021)")
app.add_typer(monitor_app, name="monitor")


@monitor_app.command("drift")
def monitor_drift(
    features: Annotated[Path, typer.Argument(exists=True, file_okay=False, help="Backfill")],
    days: Annotated[
        str, typer.Option(help="Days to read, a:b (end exclusive); never a burned test window")
    ],
    reference: Annotated[
        str | None, typer.Option(help="Fit the reference on these days, a:b")
    ] = None,
    bundle: Annotated[
        str | None, typer.Option(help="Use this bundle's stored reference profile instead")
    ] = None,
    registry: RegistryOpt = DEFAULT_REGISTRY,
    by: Annotated[int, typer.Option(help="Window length in days")] = 1,
    out: Annotated[Path | None, typer.Option(help="Write the full report (JSON)")] = None,
) -> None:
    """PSI and KS of every feature, per window, against a frozen reference."""
    from riskpulse.ml.registry import Registry
    from riskpulse.monitoring.drift import ReferenceProfile, offline_report

    if (reference is None) == (bundle is None):
        raise typer.BadParameter("give exactly one of --reference and --bundle")
    lo, hi = _days(days)
    windows = [(a, min(a + by, hi)) for a in range(lo, hi, by)]
    profile = None
    if bundle is not None:
        card = Registry(registry).get(bundle).card
        if "reference_profile" not in card:
            raise typer.BadParameter(f"bundle {bundle} has no reference profile (pre-ADR-0021)")
        profile = ReferenceProfile.from_dict(card["reference_profile"])
    report = offline_report(
        features, windows, reference_days=_days(reference) if reference else None, profile=profile
    )
    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=1) + "\n", "utf-8")
    summary = {k: v for k, v in report.items() if k != "rows"}
    typer.echo(json.dumps(summary, indent=2))


retrain_app = typer.Typer(no_args_is_help=True, help="Retraining controller (ADR-0026)")
app.add_typer(retrain_app, name="retrain")
experiment_app = typer.Typer(no_args_is_help=True, help="Pre-registered experiments")
app.add_typer(experiment_app, name="experiment")


@retrain_app.command("step")
def retrain_step(
    features: Annotated[Path, typer.Argument(exists=True, file_okay=False)],
    as_of_day: Annotated[int, typer.Option("--as-of-day", help="Decision day D")],
    strategy: Annotated[str, typer.Option(help="static | scheduled | triggered")] = "triggered",
    families: Annotated[str, typer.Option(help="Candidate families, comma-separated")] = (
        "logreg,hgb"
    ),
    force: Annotated[bool, typer.Option(help="Retrain even if no trigger fired")] = False,
    registry: RegistryOpt = DEFAULT_REGISTRY,
) -> None:
    """One controller decision at day D: triggers, train, policy v3, shadow, promote."""
    from riskpulse.retraining.controller import ControllerConfig, step

    cfg = ControllerConfig(families=tuple(f for f in families.split(",") if f))
    rec = step(features, registry, as_of_day, strategy=strategy, cfg=cfg, force=force)
    keys = ("as_of_day", "fired", "outcome", "champion_before", "champion_after", "seconds")
    typer.echo(json.dumps({k: rec.get(k) for k in keys}))


@models_app.command("guard")
def models_guard(
    registry: RegistryOpt = DEFAULT_REGISTRY,
    group: Annotated[str, typer.Option(help="Consumer group")] = "riskpulse-guard",
    offset_reset: Annotated[str, typer.Option(help="earliest | latest")] = "latest",
    idle_exit: IdleExitOpt = None,
    max_outcomes: Annotated[int | None, typer.Option(help="Stop after N bake outcomes")] = None,
    anchored: Annotated[
        bool, typer.Option(help="Guard v2: add the card-anchored ratio (ADR-0028, proposed)")
    ] = False,
) -> None:
    """Bake guard: roll back a new champion that breaches the paired canary (ADR-0026)."""
    from riskpulse.retraining.anchored import AnchoredConfig
    from riskpulse.retraining.guard import BakeGuard

    s = get_settings()
    _service_metrics("guard")
    guard = BakeGuard(
        bootstrap=s.kafka.bootstrap_servers, registry=registry, group=group,
        engine=s.scoring.engine, offset_reset=offset_reset, idle_exit_s=idle_exit,
        anchored=AnchoredConfig() if anchored else None,
    )  # fmt: skip
    guard.install_signal_handlers()
    typer.echo(json.dumps({"outcomes": guard.run(max_outcomes=max_outcomes)}, default=str))


@models_app.command("check")
def models_check(registry: RegistryOpt = DEFAULT_REGISTRY) -> None:
    """Can this code serve the registry? Champion, degraded and rollback target (exit 1 if not)."""
    from riskpulse.features.spec import FEATURE_SPEC_VERSION
    from riskpulse.ml.registry import Registry, RegistryError

    reg = Registry(registry)
    state = (
        json.loads((registry / "registry.json").read_text())
        if (registry / "registry.json").exists()
        else {}
    )
    report: dict[str, object] = {"registry": str(registry), "code_spec": FEATURE_SPEC_VERSION}
    ok = True
    for role, bid in (("champion", reg.champion()), ("degraded", reg.degraded())):
        if bid is None:
            report[role] = {"bundle": None, "ok": False, "error": "none registered"}
            ok = False
            continue
        try:
            reg.load(bid)
            report[role] = {"bundle": bid, "ok": True}
        except RegistryError as exc:
            report[role] = {"bundle": bid, "ok": False, "error": str(exc)}
            ok = False
    history = state.get("champion_history", [])
    if history:
        spec = reg.get(history[-1]).card.get("feature_spec_version")
        report["rollback_target"] = {
            "bundle": history[-1], "spec": spec, "ok": spec == FEATURE_SPEC_VERSION,
        }  # fmt: skip
    report["bake"] = reg.bake()
    report["ok"] = ok
    typer.echo(json.dumps(report, indent=2, default=str))
    if not ok:
        raise typer.Exit(1)


@experiment_app.command("drift")
def experiment_drift(
    data_root: Annotated[Path, typer.Option(help="Where the arms' datasets live")] = Path("data"),
    run_dir: Annotated[
        Path | None, typer.Option(help="Registries of this run (default: models/exp6b/<UTC>)")
    ] = None,
    out: Annotated[Path, typer.Option("--out", "-o", help="Report directory")] = Path(
        "reports/phase6b/drift-experiment"
    ),
) -> None:
    """The pre-registered drift experiment (ADR-0027), from data generation to report."""
    from datetime import UTC, datetime

    from riskpulse.retraining.drift_experiment import ExperimentPlan, run

    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    rd = run_dir or Path("models/exp6b") / stamp
    if rd.exists():
        raise typer.BadParameter(f"{rd} exists: every run gets fresh registries")
    r = run(ExperimentPlan(), data_root, rd, out)
    typer.echo(json.dumps({"report": str(out / "REPORT.md"), "wall_seconds": r["wall_seconds"]}))


@experiment_app.command("v4-validation")
def experiment_v4_validation(
    data_root: Annotated[Path, typer.Option(help="Where the arms' datasets live")] = Path("data"),
    run_dir: Annotated[
        Path | None, typer.Option(help="Registries of this run (default: models/exp8/<UTC>)")
    ] = None,
    out: Annotated[Path, typer.Option("--out", "-o", help="Report directory")] = Path(
        "reports/phase8/v4-validation"
    ),
    ledger: Annotated[Path, typer.Option(help="Evaluation ledger (append-only)")] = Path(
        "reports/evaluation_ledger.jsonl"
    ),
) -> None:
    """The pre-registered validation of policy v4 and guard v2 (ADR-0030)."""
    from datetime import UTC, datetime

    from riskpulse.retraining.v4_validation import ValidationPlan, run

    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    rd = run_dir or Path("models/exp8") / stamp
    if rd.exists():
        raise typer.BadParameter(f"{rd} exists: every run gets fresh registries")
    r = run(ValidationPlan(), data_root, rd, out, ledger)
    typer.echo(json.dumps({"report": str(out / "REPORT.md"), "decision": r["criteria"]["decision"],
                           "wall_seconds": r["wall_seconds"]}))  # fmt: skip


demo_app = typer.Typer(no_args_is_help=True, help="`make demo`: the running stack at a glance")
app.add_typer(demo_app, name="demo")


@demo_app.command("status")
def demo_status(
    wait: Annotated[
        float, typer.Option(help="Seconds to wait for scored transactions (0: report now)")
    ] = 0.0,
    min_scored: Annotated[int, typer.Option(help="Scored transactions to wait for")] = 1000,
    prometheus: Annotated[str, typer.Option(help="Prometheus base URL")] = "http://localhost:9090",
    grafana: Annotated[str, typer.Option(help="Grafana base URL")] = "http://localhost:3000",
    as_json: Annotated[bool, typer.Option("--json", help="Print JSON")] = False,
) -> None:
    """Scored transactions, decisions, engine, latency and persistence, from Prometheus."""
    import urllib.error

    from riskpulse.demo import render, snapshot, wait_for_scoring

    if wait > 0:
        s = wait_for_scoring(prometheus, timeout_s=wait, min_scored=min_scored)
        if s is None:
            typer.echo(
                f"no scored transactions after {wait:.0f}s; check `docker logs "
                "riskpulse-demo-scorer-1` and `docker logs riskpulse-demo-simulator-1`",
                err=True,
            )
            raise typer.Exit(1)
    else:
        try:
            s = snapshot(prometheus)
        except (urllib.error.URLError, OSError) as e:
            typer.echo(f"Prometheus is not reachable at {prometheus}: {e}", err=True)
            raise typer.Exit(1) from e
    typer.echo(json.dumps(s, indent=2, default=str) if as_json else render(s, prometheus, grafana))


# --------------------------------------------------------------------------- sagemaker
sagemaker_app = typer.Typer(
    no_args_is_help=True,
    help="SageMaker model tier (ADR-0029): package, serve locally, plan AWS calls",
)
app.add_typer(sagemaker_app, name="sagemaker")

ExecuteOpt = Annotated[
    bool, typer.Option(help="Send the planned calls to AWS (default: print the plan only)")
]
ChargesOpt = Annotated[
    bool,
    typer.Option(
        "--i-accept-aws-charges",
        help="Required with --execute: these calls start billable AWS resources",
    ),
]


def _aws_target(region: str, role_arn: str, image_uri: str, bucket: str):  # type: ignore[no-untyped-def]
    from riskpulse.serving.aws import AwsTarget

    return AwsTarget(region=region, role_arn=role_arn, image_uri=image_uri, bucket=bucket)


def _send(calls: list[Any], region: str, execute: bool, charges: bool, *, approved: bool) -> None:
    from riskpulse.serving.aws import execute as run_calls
    from riskpulse.serving.aws import plan_json

    typer.echo(plan_json(calls))
    if not execute:
        typer.echo("plan only: nothing was sent (add --execute --i-accept-aws-charges)", err=True)
        return
    if not charges:
        typer.echo("--execute needs --i-accept-aws-charges: these calls cost money", err=True)
        raise typer.Exit(2)
    import boto3

    out = run_calls(calls, boto3.client("sagemaker", region_name=region), approved_check=approved)
    typer.echo(json.dumps(out, indent=2, default=str))


@sagemaker_app.command("package")
def sagemaker_package(
    out: Annotated[Path, typer.Argument(help="model.tar.gz to write")],
    registry: RegistryOpt = DEFAULT_REGISTRY,
) -> None:
    """Write the SageMaker model artifact: registry pointer + champion and degraded bundles."""
    from riskpulse.serving.aws import package_registry

    typer.echo(json.dumps(package_registry(registry, out), indent=2))


@sagemaker_app.command("serve")
def sagemaker_serve(
    model_dir: Annotated[
        Path, typer.Argument(help="A registry directory (the extracted artifact)")
    ],
    port: Annotated[int, typer.Option(help="Port")] = 8080,
    host: Annotated[str, typer.Option(help="Bind address")] = "127.0.0.1",
) -> None:
    """Serve /ping and /invocations from a registry directory, as the container does."""
    import uvicorn

    from riskpulse.serving.app import create_app

    uvicorn.run(create_app(model_dir, get_settings().scoring.engine), host=host, port=port,
                workers=1, access_log=False)  # fmt: skip


@sagemaker_app.command("plan-train")
def sagemaker_plan_train(
    name: Annotated[str, typer.Option(help="Training job name")],
    features_s3: Annotated[str, typer.Option(help="s3:// prefix of a backfill directory")],
    as_of_day: Annotated[int, typer.Option(help="The controller's decision day")],
    region: Annotated[str, typer.Option(help="AWS region")],
    role_arn: Annotated[str, typer.Option(help="SageMaker execution role (Terraform output)")],
    image_uri: Annotated[str, typer.Option(help="ECR image URI with tag")],
    bucket: Annotated[str, typer.Option(help="Artifact bucket (Terraform output)")],
    policy_major: Annotated[int, typer.Option(help="Promotion policy major")] = 3,
    incumbent_s3: Annotated[str | None, typer.Option(help="s3:// registry to challenge")] = None,
    execute: ExecuteOpt = False,
    charges: ChargesOpt = False,
) -> None:
    """Plan (or with --execute, start) a training job running the controller's decision."""
    from riskpulse.serving.aws import training_job

    t = _aws_target(region, role_arn, image_uri, bucket)
    call = training_job(t, name, features_s3=features_s3, as_of_day=as_of_day,
                        policy_major=policy_major, incumbent_s3=incumbent_s3)  # fmt: skip
    _send([call], region, execute, charges, approved=False)


@sagemaker_app.command("plan-deploy")
def sagemaker_plan_deploy(
    endpoint: Annotated[str, typer.Option(help="Endpoint name")],
    champion_package: Annotated[str, typer.Option(help="Approved model package ARN")],
    region: Annotated[str, typer.Option(help="AWS region")],
    role_arn: Annotated[str, typer.Option(help="SageMaker execution role (Terraform output)")],
    image_uri: Annotated[str, typer.Option(help="ECR image URI with tag")],
    bucket: Annotated[str, typer.Option(help="Artifact bucket (Terraform output)")],
    challenger_package: Annotated[str | None, typer.Option(help="Optional canary package")] = None,
    challenger_weight: Annotated[float, typer.Option(help="Canary traffic weight")] = 0.05,
    execute: ExecuteOpt = False,
    charges: ChargesOpt = False,
) -> None:
    """Plan (or with --execute, create) an endpoint; refuses packages that are not Approved."""
    from riskpulse.serving.aws import Variant, deploy

    variants = [
        Variant(
            "champion", champion_package, 1.0 - (challenger_weight if challenger_package else 0.0)
        )
    ]
    if challenger_package:
        variants.append(Variant("challenger", challenger_package, challenger_weight))
    t = _aws_target(region, role_arn, image_uri, bucket)
    _send(deploy(t, endpoint, variants), region, execute, charges, approved=True)


@sagemaker_app.command("plan-teardown")
def sagemaker_plan_teardown(
    endpoint: Annotated[str, typer.Option(help="Endpoint name")],
    region: Annotated[str, typer.Option(help="AWS region")],
    challenger: Annotated[bool, typer.Option(help="The endpoint had a challenger")] = False,
    execute: ExecuteOpt = False,
) -> None:
    """Plan (or with --execute, run) the endpoint's deletion, in dependency order."""
    from riskpulse.serving.aws import teardown

    names = ["champion", "challenger"] if challenger else ["champion"]
    # Deleting stops charges rather than starting them: --execute alone is enough.
    _send(teardown(endpoint, names), region, execute, True, approved=False)
