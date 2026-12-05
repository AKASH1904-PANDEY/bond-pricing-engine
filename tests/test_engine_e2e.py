"""End-to-end batch behaviour on the shipped sample data + engine-level guarantees."""

from __future__ import annotations

import json
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal
from pathlib import Path

import pytest

from bond_pricing.analytics import YieldModel
from bond_pricing.cli import main
from bond_pricing.elasticity import (
    ElasticityError,
    arc_price_yield_elasticity,
    estimate_demand_elasticity,
)
from bond_pricing.engine import BondError, PricingJob, price_jobs, resolve, settlement_date
from bond_pricing.market_data import MarketDataStore
from bond_pricing.models import MarketTick, TickKind
from bond_pricing.precision import engine_context
from bond_pricing.pricing import BondPricer, PricingResult

from .conftest import make_ts

ROOT = Path(__file__).resolve().parents[1]
D = Decimal


@pytest.fixture(scope="module")
def sample_output(tmp_path_factory: pytest.TempPathFactory) -> dict[str, object]:
    out = tmp_path_factory.mktemp("out")
    rc = main(
        [
            "price",
            "--bonds",
            str(ROOT / "data/sample_bonds.json"),
            "--ticks",
            str(ROOT / "data/sample_ticks.csv"),
            "--trades",
            str(ROOT / "data/sample_trades.csv"),
            "--out",
            str(out),
        ]
    )
    assert rc == 0
    return json.loads((out / "results.json").read_text())


def test_sample_batch_sources_and_errors(sample_output: dict) -> None:  # type: ignore[type-arg]
    by_id = {r["bond_id"]: r for r in sample_output["results"]}
    assert by_id["GSEC-7.10-2034"]["source"] == "YIELD_QUOTE"
    assert by_id["NCD-8.75-2029"]["source"] == "PRICE_QUOTE"
    assert by_id["LONGSTUB-7.40-2031"]["source"] == "CURVE"  # stale yield -> curve fallback
    assert any("stale BOND_YIELD" in w for w in by_id["LONGSTUB-7.40-2031"]["warnings"])
    assert by_id["FRN-MIBOR-2030"]["source"] == "CURVE"
    assert D(by_id["EUR-0.10-2031"]["ytm"]) < 0
    errs = {e["bond_id"]: e["error_type"] for e in sample_output["errors"]}
    assert errs == {
        "BAD-DATES": "ValidationError",
        "BAD-FIELDS": "ValidationError",
        "ORPHAN-9.00-2028": "MissingMarketDataError",
    }
    counts = sample_output["market_data_ingest"]["counts"]
    assert counts["out_of_order"] >= 1 and counts["duplicate"] >= 1
    assert counts["future_dated"] >= 1 and counts["malformed"] >= 5


def test_sample_batch_parity_and_hand_checked_accrual(sample_output: dict) -> None:  # type: ignore[type-arg]
    for r in sample_output["results"]:
        assert D(r["clean_price"]) + D(r["accrued_interest"]) == D(r["dirty_price"])
    gsec = next(r for r in sample_output["results"] if r["bond_id"] == "GSEC-7.10-2034")
    # 30/360: 08-Oct-2026 -> 07-Dec-2026 = 59 days; 7.10/2 * 59/180
    assert D(gsec["accrued_interest"]) == D("1.1636111111")


def test_out_of_order_ticks_used_latest_quote(sample_output: dict) -> None:  # type: ignore[type-arg]
    gsec = next(r for r in sample_output["results"] if r["bond_id"] == "GSEC-7.10-2034")
    assert D(gsec["ytm"]) == D("0.0665")  # the 12:00 tick (0.0671) arrived later but is older


def test_settlement_skips_weekend_and_holidays() -> None:
    ts = make_ts(holidays=(date(2026, 12, 7),))
    assert settlement_date(ts, date(2026, 12, 4)) == date(2026, 12, 8)  # Fri -> (Mon hol) -> Tue


def test_floating_fixing_from_previous_period_is_ignored() -> None:
    as_of = datetime(2026, 12, 4, 12, tzinfo=UTC)
    store = MarketDataStore(as_of, timedelta(days=1))
    ts = make_ts(
        coupon_type="FLOATING",
        coupon_rate=D(0),
        index_curve_id="IDX",
        frequency=4,
        issue_date=date(2025, 1, 15),
        maturity_date=date(2030, 1, 15),
    )
    for tenor, r in (("3M", "0.05"), ("5Y", "0.06")):
        store.ingest(
            MarketTick(
                kind=TickKind.ZERO_RATE, key=f"IDX:{tenor}", value=D(r), timestamp=as_of - timedelta(hours=1)
            )
        )
    store.ingest(
        MarketTick(
            kind=TickKind.INDEX_FIXING,
            key="IDX",
            value=D("0.09"),
            timestamp=datetime(2026, 7, 14, tzinfo=UTC),
        )
    )
    store.ingest(
        MarketTick(kind=TickKind.BOND_YIELD, key="T1", value=D("0.06"), timestamp=as_of - timedelta(hours=1))
    )
    job = resolve(ts, store)
    assert isinstance(job, PricingJob)
    assert job.fixing is None and any("predates current period" in w for w in job.warnings)


def test_parallel_batch_is_identical_to_serial() -> None:
    settle = date(2026, 12, 7)
    jobs = [
        PricingJob(make_ts(bond_id=f"B{i}", coupon_rate=D(i + 1) / 100), settle, "CLEAN_PRICE", D(95 + i))
        for i in range(12)
    ]
    jobs.append(PricingJob(make_ts(bond_id="NEG"), settle, "CLEAN_PRICE", D("-1")))
    serial, parallel = price_jobs(jobs, 1), price_jobs(jobs, 2)
    assert serial == parallel
    assert isinstance(serial[-1], BondError)  # failure isolated, rest priced
    assert all(isinstance(r, PricingResult) for r in serial[:-1])


class TestElasticity:
    def test_arc_converges_to_point_elasticity(self) -> None:
        ts, settle, y = make_ts(), date(2026, 12, 7), D("0.065")
        r = BondPricer(ts).from_yield(settle, y)
        with engine_context():
            m = YieldModel(BondPricer(ts).project(settle))
            errs = [
                abs(arc_price_yield_elasticity(m, y, D(s)) - r.price_yield_elasticity)
                for s in ("0.01", "0.001", "0.0001")
            ]
        assert errs[0] > errs[1] > errs[2] and errs[2] < D("1e-6")

    def test_arc_undefined_at_zero_yield(self) -> None:
        with engine_context():
            m = YieldModel(BondPricer(make_ts()).project(date(2026, 12, 7)))
            with pytest.raises(ElasticityError):
                arc_price_yield_elasticity(m, D(0), D("0.001"))

    @pytest.mark.parametrize("true_e", ["-0.5", "-3.25", "-27", "1.5"])
    def test_demand_estimator_recovers_constant_elasticity(self, true_e: str) -> None:
        e = D(true_e)
        with engine_context():
            obs = [(p, D(5000) * p**e) for p in (D("95.5"), D("99"), D("101.25"), D("104"))]
            est = estimate_demand_elasticity(obs)
            scaled = estimate_demand_elasticity([(p, q * 7) for p, q in obs])
        assert abs(est.elasticity - e) < D("1e-25")
        assert abs(scaled.elasticity - est.elasticity) < D("1e-25")  # scale invariance
        assert abs(est.r_squared - 1) < D("1e-25")

    def test_demand_estimator_rejects_unidentifiable_input(self) -> None:
        with engine_context():
            with pytest.raises(ElasticityError):
                estimate_demand_elasticity([(D(100), D(5)), (D(100), D(6))])
            with pytest.raises(ElasticityError):
                estimate_demand_elasticity([(D(100), D(5))])
            with pytest.raises(ElasticityError):
                estimate_demand_elasticity([(D(100), D(0)), (D(101), D(6))])


@pytest.mark.benchmark
def test_benchmark_smoke() -> None:
    from bond_pricing.benchmark import run_benchmark

    res = run_benchmark(n=40, seed=1, workers=2)
    for k in ("price_from_yield", "ytm_round_trip"):
        assert res[k]["p50_us"] <= res[k]["p95_us"] <= res[k]["p99_us"] <= res[k]["max_us"]
        assert res[k]["throughput_bonds_per_s"] > 0
    assert res["batch_cold_parallel"]["results_identical_to_serial"] is True
