"""Market-data ingestion: validation, ordering, staleness and missing-data policy.

Ordering invariant: for every (kind, key) the store keeps the tick that is MAXIMAL
under the total order (timestamp, seq, source, value). Because `max` is commutative
and associative, the final state is identical for ANY arrival order of the same
tick multiset (late/out-of-order ticks can never overwrite newer data, and exact
duplicates are idempotent). This is proven by a permutation property test.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from decimal import Decimal
from enum import StrEnum
from typing import Any

from pydantic import ValidationError

from .curve import ZeroCurve
from .models import MarketTick, TickKind


class MarketDataError(LookupError):
    pass


class MissingMarketDataError(MarketDataError):
    pass


class StaleMarketDataError(MarketDataError):
    pass


class IngestOutcome(StrEnum):
    ACCEPTED = "accepted"
    DUPLICATE = "duplicate"
    OUT_OF_ORDER = "out_of_order"  # older than the tick already held: ignored
    FUTURE_DATED = "future_dated"  # timestamp after as_of: look-ahead, rejected
    MALFORMED = "malformed"


@dataclass(slots=True)
class IngestReport:
    counts: Counter[str] = field(default_factory=Counter)
    errors: list[tuple[int, str]] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return {
            "counts": {o.value: self.counts.get(o.value, 0) for o in IngestOutcome},
            "malformed_examples": [{"record": i, "error": e} for i, e in self.errors[:10]],
        }


def _order_key(t: MarketTick) -> tuple[datetime, int, str, Decimal]:
    return (t.timestamp, t.seq, t.source, t.value)


class MarketDataStore:
    def __init__(self, as_of: datetime, max_age: timedelta) -> None:
        if as_of.tzinfo is None:
            raise ValueError("as_of must be timezone-aware")
        if max_age <= timedelta(0):
            raise ValueError("max_age must be positive")
        self.as_of = as_of
        self.max_age = max_age
        self._latest: dict[tuple[TickKind, str], MarketTick] = {}
        self.report = IngestReport()

    # ---- ingestion -------------------------------------------------------------------------

    def ingest(self, tick: MarketTick) -> IngestOutcome:
        outcome = self._ingest(tick)
        self.report.counts[outcome.value] += 1
        return outcome

    def _ingest(self, tick: MarketTick) -> IngestOutcome:
        if tick.timestamp > self.as_of:
            return IngestOutcome.FUTURE_DATED
        slot = (tick.kind, tick.key)
        current = self._latest.get(slot)
        if current is None:
            self._latest[slot] = tick
            return IngestOutcome.ACCEPTED
        new_key, cur_key = _order_key(tick), _order_key(current)
        if new_key == cur_key:
            return IngestOutcome.DUPLICATE
        if new_key > cur_key:
            self._latest[slot] = tick
            return IngestOutcome.ACCEPTED
        return IngestOutcome.OUT_OF_ORDER

    def ingest_records(self, records: Iterable[Mapping[str, Any]]) -> IngestReport:
        """Validate and ingest raw records; malformed ones are reported, never fatal."""
        for i, record in enumerate(records):
            try:
                tick = MarketTick.model_validate(dict(record))
            except ValidationError as exc:
                self.report.counts[IngestOutcome.MALFORMED.value] += 1
                first = exc.errors()[0]
                loc = ".".join(str(p) for p in first["loc"]) or "record"
                self.report.errors.append((i, f"{loc}: {first['msg']}"))
                continue
            self.ingest(tick)
        return self.report

    # ---- queries ---------------------------------------------------------------------------

    def is_stale(self, tick: MarketTick) -> bool:
        return self.as_of - tick.timestamp > self.max_age

    def latest(self, kind: TickKind, key: str) -> MarketTick | None:
        return self._latest.get((kind, key))

    def fresh(self, kind: TickKind, key: str) -> MarketTick:
        tick = self.latest(kind, key)
        if tick is None:
            raise MissingMarketDataError(f"no {kind.value} tick for {key!r}")
        if self.is_stale(tick):
            age = self.as_of - tick.timestamp
            raise StaleMarketDataError(f"{kind.value} {key!r} is stale (age {age} > {self.max_age})")
        return tick

    def fresh_or_none(self, kind: TickKind, key: str) -> MarketTick | None:
        try:
            return self.fresh(kind, key)
        except MarketDataError:
            return None

    def curve(self, curve_id: str) -> tuple[ZeroCurve, list[str]]:
        """Build a curve from FRESH points; stale points are dropped with a warning.

        Raises MissingMarketDataError if no fresh point remains.
        """
        prefix = f"{curve_id}:"
        points: dict[str, Decimal] = {}
        warnings: list[str] = []
        for (kind, key), tick in sorted(self._latest.items()):
            if kind is not TickKind.ZERO_RATE or not key.startswith(prefix):
                continue
            tenor = key[len(prefix) :]
            if self.is_stale(tick):
                warnings.append(f"dropped stale curve point {key}")
                continue
            points[tenor] = tick.value
        if not points:
            raise MissingMarketDataError(f"no fresh points for curve {curve_id!r}")
        return ZeroCurve.from_tenors(curve_id, self.as_of.date(), points), warnings

    def snapshot(self) -> dict[str, str]:
        """Deterministic, serialisable view of the held state (used by tests)."""
        return {
            f"{k.value}|{key}": f"{t.value}@{t.timestamp.isoformat()}#{t.seq}"
            for (k, key), t in sorted(self._latest.items())
        }
