# ADR-0002: Python 3.12, uv, and optional heavy extras

- **Status:** accepted
- **Date:** 2026-12-10

## Context
The stack combines TensorFlow, PySpark, scikit-learn, cassandra-driver and confluent-kafka.
Their Python support windows differ. On Python ≥ 3.12 cassandra-driver can't use `asyncore`
and needs an event-loop reactor.

## Decision
- **Python 3.12**, chosen after a full-stack smoke test on 2026-12-10 (Apple M3, macOS arm64).
  All of these imported together: TensorFlow 2.22.0, PySpark 4.3.0, scikit-learn 1.10.0,
  pandas 3.1.2, NumPy 2.5.5, pyarrow 26.0.1, cassandra-driver 3.30.1 (libev reactor),
  confluent-kafka 2.16.2 (librdkafka 2.16.0). `scripts/smoke_imports.py` repeats this check
  weekly in CI (`deps-smoke.yml`).
- **uv** with a committed `uv.lock`. CI installs `--frozen` and checks that the lockfile is
  current.
- TensorFlow and scikit-learn (`ml`) and PySpark (`spark`) are **optional extras**. Core CI
  jobs and the service image stay small and fast; the weekly smoke job covers the full set.

## Alternatives considered
- *Python 3.13:* TF 2.21+ supports it, but the gain is small and more risky native wheels
  would be involved. Revisit once the ML phases are stable.
- *Poetry or pip-tools:* slower resolution, and uv also manages the interpreter.

## Consequences
The service image (core dependencies) is about 375 MB of virtualenv, mostly pyarrow
(158 MB) and pandas (85 MB). The Phase 3 scoring image should use a slimmer dependency set
without pandas.
