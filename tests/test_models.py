"""Malformed term sheets must fail loudly at the boundary with a precise message."""

from __future__ import annotations

from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from bond_pricing.io import load_bonds, load_json
from bond_pricing.models import TermSheet

VALID: dict[str, Any] = {
    "bond_id": "OK",
    "coupon_type": "FIXED",
    "issue_date": "2024-01-15",
    "maturity_date": "2034-01-15",
    "coupon_rate": "0.05",
}


def test_valid_term_sheet() -> None:
    ts = TermSheet.model_validate(VALID)
    assert ts.coupon_rate == Decimal("0.05") and ts.frequency == 2


@pytest.mark.parametrize(
    ("patch", "fragment"),
    [
        ({"maturity_date": "2020-01-01"}, "after issue_date"),
        ({"maturity_date": "2024-01-15"}, "after issue_date"),
        ({"frequency": 3}, "frequency"),
        ({"frequency": 0}, "frequency"),
        ({"coupon_rate": "-0.01"}, "greater than or equal"),
        ({"coupon_rate": "1.5"}, "less than 1"),
        ({"coupon_rate": "NaN"}, "finite"),
        ({"coupon_rate": 0.05}, "binary float"),
        ({"coupon_rate": True}, "boolean"),
        ({"coupon_rate": "0"}, "coupon_rate > 0"),
        ({"face_value": "0"}, "greater than 0"),
        ({"day_count": "ACT/999"}, "day_count"),
        ({"business_day_convention": "NEAREST"}, "business_day_convention"),
        ({"bond_id": ""}, "bond_id"),
        ({"bond_id": "has space"}, "bond_id"),
        ({"first_coupon_date": "2035-01-01"}, "first_coupon_date"),
        ({"issue_date": "2024-02-30"}, "issue_date"),
        ({"unknown_field": 1}, "extra"),
        ({"coupon_type": "ZERO"}, "coupon_rate == 0"),
        ({"coupon_type": "FLOATING"}, "index_curve_id"),
        ({"index_curve_id": "X"}, "only valid for floating"),
    ],
)
def test_malformed_term_sheets_rejected(patch: dict[str, Any], fragment: str) -> None:
    with pytest.raises(ValidationError) as exc:
        TermSheet.model_validate({**VALID, **patch})
    assert fragment.lower() in str(exc.value).lower()


def test_term_sheet_is_immutable() -> None:
    ts = TermSheet.model_validate(VALID)
    with pytest.raises(ValidationError):
        ts.coupon_rate = Decimal("0.06")  # type: ignore[misc]


def test_json_numbers_never_pass_through_binary_float(tmp_path: Path) -> None:
    p = tmp_path / "x.json"
    p.write_text('{"v": 0.1000000000000000000000001}')
    assert load_json(p)["v"] == Decimal("0.1000000000000000000000001")


def test_batch_loader_isolates_bad_term_sheets(tmp_path: Path) -> None:
    p = tmp_path / "b.json"
    p.write_text(
        '{"as_of": "2026-12-04T17:00:00+05:30", "bonds": ['
        '{"bond_id": "A", "coupon_type": "FIXED", "issue_date": "2024-01-15",'
        ' "maturity_date": "2034-01-15", "coupon_rate": 0.05},'
        '{"bond_id": "B", "coupon_type": "FIXED", "issue_date": "2024-01-15",'
        ' "maturity_date": "2014-01-15", "coupon_rate": 0.05},'
        '{"bond_id": "A", "coupon_type": "FIXED", "issue_date": "2024-01-15",'
        ' "maturity_date": "2034-01-15", "coupon_rate": 0.05},'
        '"not-an-object"]}'
    )
    _as_of, bonds, errors = load_bonds(p)
    assert [b.bond_id for b in bonds] == ["A"]
    assert [(e.bond_id, e.error_type) for e in errors] == [
        ("B", "ValidationError"),
        ("A", "DuplicateBond"),
        ("<index 3>", "ValidationError"),
    ]
