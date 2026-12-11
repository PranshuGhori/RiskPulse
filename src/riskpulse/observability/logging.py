"""Structured logging.

Logs are JSON in deployed environments (for machine parsing and correlation by ``txn_id``)
and human-readable console output locally. Every record carries the service name and the
package version, so a log line can always be traced back to the code that produced it.
"""

from __future__ import annotations

import logging
import sys

import structlog

from riskpulse import __version__


class _StderrLogger:
    """Writes to whatever ``sys.stderr`` is *at write time*.

    ``PrintLoggerFactory(file=sys.stderr)`` captures the stream object at configuration time.
    Combined with logger caching, a stream that is later replaced and closed (test runners,
    daemonisation, embedding) makes every cached logger fail with "I/O operation on closed
    file".
    """

    def msg(self, message: str) -> None:
        stream = sys.stderr
        stream.write(message + "\n")
        stream.flush()

    log = debug = info = warn = warning = error = critical = exception = fatal = msg


def _stderr_logger_factory(*_args: object) -> _StderrLogger:
    return _StderrLogger()


def configure_logging(service: str, level: str = "INFO", json: bool = False) -> None:
    shared: list[structlog.types.Processor] = [
        structlog.contextvars.merge_contextvars,
        structlog.processors.add_log_level,
        structlog.processors.TimeStamper(fmt="iso", utc=True),
        structlog.processors.StackInfoRenderer(),
        structlog.processors.format_exc_info,
    ]
    renderer: structlog.types.Processor = (
        structlog.processors.JSONRenderer() if json else structlog.dev.ConsoleRenderer()
    )
    structlog.configure(
        processors=[*shared, renderer],
        wrapper_class=structlog.make_filtering_bound_logger(logging.getLevelName(level.upper())),
        logger_factory=_stderr_logger_factory,
        cache_logger_on_first_use=True,
    )
    structlog.contextvars.bind_contextvars(service=service, version=__version__)


def get_logger(name: str | None = None) -> structlog.stdlib.BoundLogger:
    return structlog.get_logger(name)  # type: ignore[no-any-return]
