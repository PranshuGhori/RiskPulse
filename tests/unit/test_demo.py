"""`make demo` status: snapshot and rendering against a fake Prometheus."""

from __future__ import annotations

import json
import threading
import urllib.parse
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from riskpulse import demo


def _vec(rows: list[tuple[dict[str, str], float]]) -> list[dict[str, object]]:
    return [{"metric": m, "value": [0, str(v)]} for m, v in rows]


ANSWERS = {
    "events": _vec([({"outcome": "scored"}, 9000), ({"outcome": "degraded"}, 1000)]),
    "decisions": _vec(
        [
            ({"decision": "APPROVE"}, 9800),
            ({"decision": "REVIEW"}, 150),
            ({"decision": "DECLINE"}, 50),
        ]
    ),
    "engine": _vec([({"role": "champion", "engine": "native", "model_id": "abc"}, 1)]),
    "parity": _vec([({"role": "champion"}, 3e-6)]),
    "rate": _vec([({}, 498.0)]),
    "batch_p99_s": _vec([({}, 0.004)]),
    "model_p99_s": _vec([({}, float("nan"))]),
    "persisted": _vec([({"table": "transactions"}, 10000)]),
    "t2_events": _vec([({}, 10000)]),
    "up": _vec([({"service": "scorer"}, 1), ({"service": "t2-aggregator"}, 1)]),
}
BY_QUERY = {q: ANSWERS[k] for k, q in demo._QUERIES.items()}


class _Handler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        q = urllib.parse.parse_qs(urllib.parse.urlparse(self.path).query)["query"][0]
        body = json.dumps({"status": "success", "data": {"result": BY_QUERY[q]}}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args: object) -> None:  # keep test output quiet
        pass


@pytest.fixture
def prometheus() -> Iterator[str]:
    server = HTTPServer(("127.0.0.1", 0), _Handler)
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    yield f"http://127.0.0.1:{server.server_port}"
    server.shutdown()
    server.server_close()


def test_snapshot_reads_every_metric(prometheus: str) -> None:
    s = demo.snapshot(prometheus)
    assert s["scored"] == 10_000
    assert s["decisions"]["DECLINE"] == 50
    assert s["engines"] == [{"role": "champion", "engine": "native", "model_id": "abc"}]
    assert s["batch_p99_ms_1m"] == pytest.approx(4.0)
    assert s["model_p99_ms_1m"] is None  # NaN: no data in the window
    text = demo.render(s)
    assert "champion=native (abc)" in text
    assert "DECLINE 50 (0.50%)" in text
    assert "scorer=1" in text


def test_wait_returns_once_enough_is_scored_and_none_on_timeout(prometheus: str) -> None:
    assert demo.wait_for_scoring(prometheus, timeout_s=5, min_scored=100) is not None
    assert demo.wait_for_scoring(prometheus, timeout_s=0.05, min_scored=10**9, poll_s=0.01) is None
    assert demo.wait_for_scoring("http://127.0.0.1:9", timeout_s=0.05, poll_s=0.01) is None
