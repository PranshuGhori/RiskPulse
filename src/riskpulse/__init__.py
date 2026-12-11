"""RiskPulse: real-time financial fraud detection platform."""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("riskpulse")
except PackageNotFoundError:  # pragma: no cover - only when running from a raw checkout
    __version__ = "0.0.0+unknown"

__all__ = ["__version__"]
