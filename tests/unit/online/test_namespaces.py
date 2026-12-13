"""Namespace retirement guards (OI-23). The Redis side is integration-tested."""

from __future__ import annotations

import pytest

from riskpulse.features.spec import FEATURE_SPEC_VERSION
from riskpulse.online import keys
from riskpulse.online.namespaces import PurgeRefusedError, _glob, _namespace_of, purge


def test_namespace_of_reads_the_prefix_only() -> None:
    assert _namespace_of(keys.seen("C1", "t", "2-abc")) == "2-abc"
    assert _namespace_of(keys.card_state("C1", "3-x/it-9")) == "3-x/it-9"
    assert _namespace_of("other:2-abc:t1") is None
    assert _namespace_of("rp:only") is None


def test_glob_matches_exactly_one_namespace() -> None:
    assert _glob("2-abc") == "rp:2-abc:*"  # the colon ends the namespace: 2-abcd never matches
    assert _glob("a*[b]") == r"rp:a\*\[b\]:*"


@pytest.mark.parametrize("bad", ["", "rp:2-abc", "2-*", FEATURE_SPEC_VERSION])
def test_purge_refuses_the_serving_namespace_and_patterns(bad: str) -> None:
    with pytest.raises(PurgeRefusedError):
        purge(None, bad, execute=True)  # type: ignore[arg-type]  # refused before any I/O
