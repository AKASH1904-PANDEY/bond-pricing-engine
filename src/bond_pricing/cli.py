"""Command-line interface.

    python -m bond_pricing price --bonds data/sample_bonds.json --ticks data/sample_ticks.csv \
        --trades data/sample_trades.csv --out out/
    python -m bond_pricing bench --n 2000 --out out/

Exit code 0 when the batch ran (per-bond errors are reported, not fatal);
2 on unusable input files.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from datetime import timedelta
from pathlib import Path
from typing import Any

from .benchmark import run_benchmark
from .elasticity import ElasticityError, estimate_demand_elasticity
from .engine import BondError, price_portfolio
from .io import InputFileError, load_bonds, load_tick_records, load_trades
from .market_data import MarketDataStore
from .precision import RISK_QUANTUM, engine_context, quantize
from .pricing import PricingResult

COLUMNS = (
    "bond_id",
    "source",
    "clean_price",
    "accrued_interest",
    "dirty_price",
    "ytm",
    "modified_duration",
    "convexity",
    "price_yield_elasticity",
)


def _demand(result: PricingResult, trades: dict[str, Any]) -> dict[str, str] | None:
    obs = trades.get(result.bond_id)
    if not obs:
        return None
    with engine_context():
        try:
            est = estimate_demand_elasticity(obs)
        except ElasticityError as exc:
            return {"error": str(exc)}
        return {
            "demand_price_elasticity": format(quantize(est.elasticity, RISK_QUANTUM), "f"),
            "r_squared": format(quantize(est.r_squared, RISK_QUANTUM), "f"),
            "observations": str(est.observations),
            "demand_yield_elasticity": format(
                quantize(est.elasticity * result.price_yield_elasticity, RISK_QUANTUM), "f"
            ),
        }


def _print_table(rows: list[dict[str, Any]], errors: list[dict[str, Any]]) -> None:
    widths = {c: max(len(c), *(len(str(r.get(c, ""))) for r in rows)) if rows else len(c) for c in COLUMNS}
    print("  ".join(c.ljust(widths[c]) for c in COLUMNS))
    for r in rows:
        print("  ".join(str(r.get(c, "")).ljust(widths[c]) for c in COLUMNS))
    for e in errors:
        print(f"ERROR {e['bond_id']} [{e['stage']}] {e['error_type']}: {e['message']}")


def cmd_price(args: argparse.Namespace) -> int:
    try:
        as_of, bonds, validation_errors = load_bonds(Path(args.bonds))
        records = load_tick_records(Path(args.ticks))
    except (InputFileError, OSError) as exc:
        print(f"fatal: {exc}", file=sys.stderr)
        return 2
    store = MarketDataStore(as_of, timedelta(hours=args.max_age_hours))
    report = store.ingest_records(records)
    trades = load_trades(Path(args.trades)) if args.trades else {}

    outcomes = price_portfolio(bonds, store, workers=args.workers)
    rows: list[dict[str, Any]] = []
    errors = [e.to_dict() for e in validation_errors]
    for o in outcomes:
        if isinstance(o, BondError):
            errors.append(o.to_dict())
            continue
        row = o.to_dict()
        demand = _demand(o, trades)
        if demand:
            row["demand"] = demand
        rows.append(row)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    doc = {
        "as_of": as_of.isoformat(),
        "market_data_ingest": report.as_dict(),
        "results": rows,
        "errors": errors,
    }
    (out / "results.json").write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    with (out / "results.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(
            fh, fieldnames=[k for k in rows[0] if k != "demand"] if rows else COLUMNS, extrasaction="ignore"
        )
        w.writeheader()
        for r in rows:
            w.writerow({k: (";".join(v) if isinstance(v, list) else v) for k, v in r.items()})

    print(f"as_of {as_of.isoformat()} | ingest {report.as_dict()['counts']}")
    _print_table(rows, errors)
    for r in rows:
        if "demand" in r:
            print(f"DEMAND {r['bond_id']}: {r['demand']}")
    print(f"priced {len(rows)} | errors {len(errors)} | written to {out}/results.json")
    return 0


def cmd_bench(args: argparse.Namespace) -> int:
    result = run_benchmark(n=args.n, seed=args.seed, workers=args.workers or None)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "benchmark.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="bond-pricing", description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    pr = sub.add_parser("price", help="price a portfolio against a market-data tick file")
    pr.add_argument("--bonds", required=True)
    pr.add_argument("--ticks", required=True)
    pr.add_argument("--trades")
    pr.add_argument("--out", default="out")
    pr.add_argument("--workers", type=int, default=1)
    pr.add_argument("--max-age-hours", type=float, default=24.0)
    pr.set_defaults(func=cmd_price)
    b = sub.add_parser("bench", help="run the throughput/latency benchmark")
    b.add_argument("--n", type=int, default=2000)
    b.add_argument("--seed", type=int, default=20261205)
    b.add_argument("--workers", type=int, default=0)
    b.add_argument("--out", default="out")
    b.set_defaults(func=cmd_bench)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
