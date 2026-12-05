from __future__ import annotations

from datetime import UTC, datetime, timedelta
from decimal import Decimal

import pytest
from hypothesis import given
from hypothesis import strategies as st

from bond_pricing.market_data import (
    IngestOutcome,
    MarketDataStore,
    MissingMarketDataError,
    StaleMarketDataError,
)
from bond_pricing.models import MarketTick, TickKind

AS_OF = datetime(2026, 12, 4, 12, 0, tzinfo=UTC)
AGE = timedelta(hours=24)


def tick(kind: TickKind, key: str, value: str, minutes_ago: int, seq: int = 0) -> MarketTick:
    return MarketTick(
        kind=kind,
        key=key,
        value=Decimal(value),
        timestamp=AS_OF - timedelta(minutes=minutes_ago),
        seq=seq,
    )


def store() -> MarketDataStore:
    return MarketDataStore(AS_OF, AGE)


def test_out_of_order_tick_never_overwrites_newer_data() -> None:
    s = store()
    assert s.ingest(tick(TickKind.BOND_YIELD, "B", "0.07", 10)) is IngestOutcome.ACCEPTED
    assert s.ingest(tick(TickKind.BOND_YIELD, "B", "0.06", 30)) is IngestOutcome.OUT_OF_ORDER
    assert s.fresh(TickKind.BOND_YIELD, "B").value == Decimal("0.07")


def test_same_timestamp_resolved_by_sequence_number() -> None:
    s = store()
    s.ingest(tick(TickKind.BOND_YIELD, "B", "0.07", 10, seq=5))
    assert s.ingest(tick(TickKind.BOND_YIELD, "B", "0.071", 10, seq=4)) is IngestOutcome.OUT_OF_ORDER
    assert s.ingest(tick(TickKind.BOND_YIELD, "B", "0.072", 10, seq=6)) is IngestOutcome.ACCEPTED
    assert s.fresh(TickKind.BOND_YIELD, "B").value == Decimal("0.072")


def test_duplicate_is_idempotent() -> None:
    s = store()
    t = tick(TickKind.BOND_YIELD, "B", "0.07", 10)
    s.ingest(t)
    before = s.snapshot()
    assert s.ingest(t) is IngestOutcome.DUPLICATE
    assert s.snapshot() == before


def test_future_dated_tick_rejected_no_lookahead() -> None:
    s = store()
    assert s.ingest(tick(TickKind.BOND_YIELD, "B", "0.07", -5)) is IngestOutcome.FUTURE_DATED
    with pytest.raises(MissingMarketDataError):
        s.fresh(TickKind.BOND_YIELD, "B")


def test_stale_and_missing_are_distinct_errors() -> None:
    s = store()
    s.ingest(tick(TickKind.BOND_YIELD, "OLD", "0.07", 60 * 25))
    with pytest.raises(StaleMarketDataError):
        s.fresh(TickKind.BOND_YIELD, "OLD")
    with pytest.raises(MissingMarketDataError):
        s.fresh(TickKind.BOND_YIELD, "NOPE")
    assert s.fresh_or_none(TickKind.BOND_YIELD, "OLD") is None


def test_curve_drops_stale_points_and_fails_when_none_fresh() -> None:
    s = store()
    s.ingest(tick(TickKind.ZERO_RATE, "C:1Y", "0.05", 5))
    s.ingest(tick(TickKind.ZERO_RATE, "C:5Y", "0.06", 5))
    s.ingest(tick(TickKind.ZERO_RATE, "C:30Y", "0.07", 60 * 48))
    curve, warnings = s.curve("C")
    assert len(curve.times) == 2 and warnings == ["dropped stale curve point C:30Y"]
    s.ingest(tick(TickKind.ZERO_RATE, "D:1Y", "0.05", 60 * 48))
    with pytest.raises(MissingMarketDataError):
        s.curve("D")
    with pytest.raises(MissingMarketDataError):
        s.curve("C-PREFIX-ONLY")  # prefix match must be exact up to ':'


@pytest.mark.parametrize(
    ("record", "fragment"),
    [
        ({"kind": "BOND_YIELD", "key": "B", "value": "NaN", "timestamp": "2026-12-04T10:00:00Z"}, "value"),
        (
            {"kind": "BOND_YIELD", "key": "B", "value": "Infinity", "timestamp": "2026-12-04T10:00:00Z"},
            "value",
        ),
        ({"kind": "BOND_YIELD", "key": "B", "value": 0.07, "timestamp": "2026-12-04T10:00:00Z"}, "value"),
        (
            {"kind": "BOND_YIELD", "key": "B", "value": "0.07", "timestamp": "2026-12-04T10:00:00"},
            "timestamp",
        ),
        ({"kind": "BOND_YIELD", "key": "B", "value": "0.07", "timestamp": "yesterday"}, "timestamp"),
        ({"kind": "PRICE", "key": "B", "value": "0.07", "timestamp": "2026-12-04T10:00:00Z"}, "kind"),
        ({"kind": "ZERO_RATE", "key": "C5Y", "value": "0.07", "timestamp": "2026-12-04T10:00:00Z"}, "key"),
        (
            {"kind": "BOND_CLEAN_PRICE", "key": "B", "value": "-1", "timestamp": "2026-12-04T10:00:00Z"},
            "positive",
        ),
        ({"kind": "BOND_YIELD", "key": "B", "value": "7.5", "timestamp": "2026-12-04T10:00:00Z"}, "bounds"),
        ({"kind": "BOND_YIELD", "key": "B", "timestamp": "2026-12-04T10:00:00Z"}, "value"),
        (
            {"kind": "BOND_YIELD", "key": "B", "value": "0.07", "timestamp": "2026-12-04T10:00:00Z", "x": 1},
            "x",
        ),
    ],
)
def test_malformed_ticks_are_reported_not_fatal(record: dict[str, object], fragment: str) -> None:
    s = store()
    good = {"kind": "BOND_YIELD", "key": "G", "value": "0.05", "timestamp": "2026-12-04T10:00:00Z"}
    report = s.ingest_records([record, good])
    assert report.counts["malformed"] == 1 and report.counts["accepted"] == 1
    assert fragment in report.errors[0][1].lower()


TICK_POOL = [
    tick(k, key, v, m, seq)
    for k, key, v, m, seq in [
        (TickKind.BOND_YIELD, "A", "0.05", 50, 0),
        (TickKind.BOND_YIELD, "A", "0.051", 40, 0),
        (TickKind.BOND_YIELD, "A", "0.052", 40, 1),
        (TickKind.BOND_YIELD, "A", "0.0525", 40, 1),  # same (ts, seq), different value: tie-break
        (TickKind.BOND_YIELD, "B", "0.06", 5, 0),
        (TickKind.BOND_YIELD, "B", "0.06", 5, 0),  # exact duplicate
        (TickKind.ZERO_RATE, "C:1Y", "0.04", 30, 3),
        (TickKind.ZERO_RATE, "C:1Y", "0.041", 30, 2),
        (TickKind.ZERO_RATE, "C:2Y", "0.045", 60 * 30, 0),
        (TickKind.BOND_CLEAN_PRICE, "A", "99.5", 1, 9),
        (TickKind.BOND_CLEAN_PRICE, "A", "99.4", -1, 9),  # future-dated
    ]
]


@given(st.permutations(TICK_POOL))
def test_final_state_is_independent_of_arrival_order(order: list[MarketTick]) -> None:
    reference = store()
    for t in TICK_POOL:
        reference.ingest(t)
    shuffled = store()
    for t in order:
        shuffled.ingest(t)
    assert shuffled.snapshot() == reference.snapshot()
