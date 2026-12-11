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
    from riskpulse.simulator.config import SimulatorConfig  # noqa: PLC0415 - fast CLI startup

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
    from riskpulse.simulator.sinks.parquet import generate_dataset  # noqa: PLC0415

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
    from confluent_kafka import Producer  # noqa: PLC0415

    from riskpulse.observability.metrics import build_info, serve_metrics  # noqa: PLC0415
    from riskpulse.simulator.pacing import (  # noqa: PLC0415
        Pacer,
        RatePacer,
        SpeedupPacer,
        UnpacedPacer,
    )
    from riskpulse.simulator.sinks.kafka import KafkaStreamer, producer_config  # noqa: PLC0415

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
    import pyarrow.compute as pc  # noqa: PLC0415
    import pyarrow.dataset as ds  # noqa: PLC0415

    from riskpulse.simulator.sinks.parquet import load_manifest  # noqa: PLC0415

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
    from riskpulse.infra.bootstrap import bootstrap_cassandra, bootstrap_kafka  # noqa: PLC0415

    settings = get_settings()
    if kafka:
        typer.echo(json.dumps({"kafka_topics": bootstrap_kafka(settings)}))
    if cassandra:
        typer.echo(json.dumps({"cassandra_migrations_applied": bootstrap_cassandra(settings)}))


@infra_app.command("health")
def infra_health() -> None:
    """Check connectivity to Kafka, Redis and Cassandra. Exit code 1 if any is down."""
    from riskpulse.infra.bootstrap import check_health  # noqa: PLC0415

    results = check_health(get_settings())
    for r in results:
        typer.echo(f"{'OK ' if r.ok else 'FAIL'} {r.component:10s} {r.detail}")
    if not all(r.ok for r in results):
        sys.exit(1)
