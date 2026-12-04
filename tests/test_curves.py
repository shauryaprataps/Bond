"""Tests for DiscountCurve validation, log-linear interpolation, and flat-forward extrapolation."""

from __future__ import annotations

import math
from datetime import date
from decimal import Decimal
from pathlib import Path

import pytest

from bond_engine.conventions import DayCount
from bond_engine.curves import DiscountCurve, load_curve
from bond_engine.errors import CurveError


@pytest.mark.smoke
def test_log_linear_interpolation_and_flat_forward_extrapolation() -> None:
    as_of = date(2025, 1, 1)
    d1 = date(2026, 1, 1)  # 365 days
    d2 = date(2027, 1, 1)  # 730 days
    df1 = Decimal("0.96")
    df2 = Decimal("0.91")
    curve = DiscountCurve(as_of_date=as_of, nodes=((as_of, Decimal("1")), (d1, df1), (d2, df2)))

    assert curve.df(as_of) == Decimal("1")
    assert curve.df(d1) == df1
    assert curve.df(d2) == df2

    # Midpoint between d1 and d2: geometric mean of df1 and df2 under log-linear DF
    d_mid = date(2026, 7, 2)  # 182 days into 365
    w = 182.0 / 365.0
    expected_mid = math.exp(math.log(0.96) + w * (math.log(0.91) - math.log(0.96)))
    assert abs(float(curve.df(d_mid)) - expected_mid) < 1e-12

    # Flat-forward extrapolation beyond d2 preserves slope of [d1, d2]
    d3 = date(2028, 1, 1)  # +365 days
    slope = (math.log(0.91) - math.log(0.96)) / 365.0
    expected_d3 = math.exp(math.log(0.91) + slope * 365.0)
    assert abs(float(curve.df(d3)) - expected_d3) < 1e-12

    # Z-spread multiplication: DF(d) * exp(-s * t_ACT365F)
    s = Decimal("0.01")
    t1 = Decimal("1")
    expected_spread_df = float(df1) * math.exp(-0.01 * float(t1))
    assert abs(float(curve.df_with_spread(d1, s)) - expected_spread_df) < 1e-12


def test_curve_from_zero_rates_and_file_loading(tmp_path: Path) -> None:
    as_of = date(2025, 1, 15)
    d1 = date(2026, 1, 15)
    curve = DiscountCurve.from_zero_rates(as_of, [(d1, Decimal("0.05"))])
    assert abs(float(curve.zero_rate(d1)) - 0.05) < 1e-12

    csv_path = tmp_path / "curve.csv"
    csv_path.write_text(
        "as_of_date,date,zero_rate\n2025-01-15,2026-01-15,0.045\n2025-01-15,2027-01-15,0.050\n",
        encoding="utf-8",
    )
    loaded_csv = load_curve(csv_path)
    assert abs(float(loaded_csv.zero_rate(date(2027, 1, 15))) - 0.05) < 1e-12

    json_path = tmp_path / "curve.json"
    json_path.write_text(
        '{"as_of_date":"2025-01-15","nodes":[{"date":"2026-01-15","df":"0.95"}]}',
        encoding="utf-8",
    )
    loaded_json = load_curve(json_path)
    assert loaded_json.df(date(2025, 1, 15)) == Decimal("1")
    assert loaded_json.df(date(2026, 1, 15)) == Decimal("0.95")


def test_curve_validation_errors() -> None:
    as_of = date(2025, 1, 1)
    with pytest.raises(CurveError):
        DiscountCurve(as_of, ())
    with pytest.raises(CurveError):
        DiscountCurve(as_of, ((as_of, Decimal("0.99")), (date(2026, 1, 1), Decimal("0.95"))))
    with pytest.raises(CurveError):
        DiscountCurve(as_of, ((date(2024, 12, 31), Decimal("1.0")),))
    with pytest.raises(CurveError):
        DiscountCurve(as_of, ((date(2026, 1, 1), Decimal("0.95")), (date(2026, 1, 1), Decimal("0.90"))))
    with pytest.raises(CurveError):
        DiscountCurve(as_of, ((date(2026, 1, 1), Decimal("1.05")),))
    with pytest.raises(CurveError):
        DiscountCurve(as_of, ((date(2026, 1, 1), Decimal("0")),))

    curve = DiscountCurve(as_of, ((date(2026, 1, 1), Decimal("0.95")),))
    with pytest.raises(CurveError):
        curve.df(date(2024, 12, 1))
    with pytest.raises(CurveError):
        curve.zero_rate(as_of)
    with pytest.raises(CurveError):
        curve.zero_rate(date(2026, 1, 1), day_count=DayCount.ACT_ACT_ICMA)
