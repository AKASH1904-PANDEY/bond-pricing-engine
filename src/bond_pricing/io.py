"""File I/O. JSON is parsed with parse_float=Decimal so no value ever passes through
a binary float (pydantic's own `model_validate_json` parses JSON numbers as float
for Decimal fields and silently drops digits beyond ~17 significant figures)."""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from datetime import datetime
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from .engine import BondError
from .models import TermSheet


class InputFileError(ValueError):
    pass


def load_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"), parse_float=Decimal)
    except json.JSONDecodeError as exc:
        raise InputFileError(f"{path}: invalid JSON ({exc})") from exc


def load_bonds(path: Path) -> tuple[datetime, list[TermSheet], list[BondError]]:
    """Validate each term sheet independently: one malformed bond never sinks the batch."""
    doc = load_json(path)
    if not isinstance(doc, dict) or "as_of" not in doc or not isinstance(doc.get("bonds"), list):
        raise InputFileError(f"{path}: expected an object with 'as_of' and a 'bonds' list")
    try:
        as_of = datetime.fromisoformat(str(doc["as_of"]))
    except ValueError as exc:
        raise InputFileError(f"{path}: bad as_of ({exc})") from exc
    if as_of.tzinfo is None:
        raise InputFileError(f"{path}: as_of must include a UTC offset")

    bonds: list[TermSheet] = []
    errors: list[BondError] = []
    seen: set[str] = set()
    for i, raw in enumerate(doc["bonds"]):
        bond_id = str(raw.get("bond_id", f"<index {i}>")) if isinstance(raw, dict) else f"<index {i}>"
        try:
            ts = TermSheet.model_validate(raw)
        except ValidationError as exc:
            msgs = "; ".join(
                f"{'.'.join(str(p) for p in e['loc']) or 'term_sheet'}: {e['msg']}" for e in exc.errors()
            )
            errors.append(BondError(bond_id, "validate", "ValidationError", msgs))
            continue
        if ts.bond_id in seen:
            errors.append(BondError(ts.bond_id, "validate", "DuplicateBond", "duplicate bond_id"))
            continue
        seen.add(ts.bond_id)
        bonds.append(ts)
    return as_of, bonds, errors


def load_tick_records(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        return [{k: v for k, v in row.items() if k is not None and v not in (None, "")} for row in reader]


def load_trades(path: Path) -> dict[str, list[tuple[Decimal, Decimal]]]:
    """bond_id,price,quantity rows -> observations per bond (bad rows skipped)."""
    out: dict[str, list[tuple[Decimal, Decimal]]] = defaultdict(list)
    with path.open(newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            try:
                out[row["bond_id"]].append((Decimal(row["price"]), Decimal(row["quantity"])))
            except (KeyError, InvalidOperation, TypeError):
                continue
    return dict(out)
