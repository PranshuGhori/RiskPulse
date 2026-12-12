"""Native inference engine for RiskPulse bundles (ADR-0019).

Use it through :mod:`riskpulse.ml.native`, which exports bundles to the engine's blob format
and checks parity with the Python reference before serving.
"""

from riskpulse_native._engine import FORMAT_VERSION, Engine, FormatError

__all__ = ["FORMAT_VERSION", "Engine", "FormatError"]
