"""Check that the full stack (including the ml and spark extras) imports together.

Run by .github/workflows/deps-smoke.yml. Phase 0 recorded the result for Python 3.12 in
docs/adr/0002-python-version.md.
"""

from __future__ import annotations

import importlib
import sys
import time

MODULES = (
    "numpy", "pandas", "pyarrow", "pydantic", "confluent_kafka", "redis", "cassandra",
    "sklearn", "tensorflow", "pyspark",
)  # fmt: skip


def main() -> int:
    failures = []
    for name in MODULES:
        t0 = time.perf_counter()
        try:
            mod = importlib.import_module(name)
        except Exception as exc:  # noqa: BLE001 - report every failure, not just the first
            failures.append(name)
            print(f"FAIL {name:16s} {exc!r}")
            continue
        version = getattr(mod, "__version__", "?")
        print(f"ok   {name:16s} {version:12s} {time.perf_counter() - t0:6.2f}s")

    # On Python >= 3.12, cassandra-driver needs an event-loop reactor (asyncore was removed).
    import cassandra.cluster  # noqa: PLC0415

    print(f"cassandra reactor: {cassandra.cluster.DefaultConnection.__name__}")
    print(sys.version)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
