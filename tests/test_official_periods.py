import numpy as np
import pandas as pd
import pytest

from city_share.official_periods import (
    add_provincial_affine_capacity_b_period,
    compute_calibrated_period,
    fit_affine_kb_periods,
    reported_period_table,
)


def test_reported_period_table_uses_cumulative_february_not_current_february():
    cur = pd.DataFrame({
        "prov": ["p"] * 12,
        "year": [2014] * 12,
        "month": list(range(1, 13)),
        "value_MWh": [0.0, 100.0] + [200.0] * 10,
    })
    cum = pd.DataFrame({"prov": ["p"], "year": [2014], "value_MWh": [160.0]})
    out = reported_period_table(cur, cum)
    assert len(out) == 11 and "JanFeb" in set(out.period)
    assert float(out.loc[out.period.eq("JanFeb"), "official_MWh"].iloc[0]) == 160.0
    assert "1" not in set(out.period) and "2" not in set(out.period)


def test_fit_affine_kb_periods_recovers_parameters_and_uses_jan_plus_feb():
    rows = []
    for m, x in [(1, 10.0), (2, 15.0), (3, 20.0), (4, 25.0)]:
        rows.append(dict(city_id="c", prov="p", year=2020, month=m, gen_MWh=x))
    pre = pd.DataFrame(rows)
    official = pd.DataFrame({
        "prov": ["p"] * 3, "year": [2020] * 3, "period": ["JanFeb", "3", "4"],
        "official_MWh": [2.0 * 25.0 + 5.0, 2.0 * 20.0 + 5.0, 2.0 * 25.0 + 5.0],
    })
    kb = fit_affine_kb_periods(pre, official)
    assert kb.K.iloc[0] == pytest.approx(2.0)
    assert kb.B.iloc[0] == pytest.approx(5.0)
    assert kb.n.iloc[0] == 3


def test_capacity_b_allocated_over_whole_jan_feb_period_with_varying_hours():
    # 2023 is not a leap year: January 744 h, February 672 h.
    pre = pd.DataFrame({
        "city_id": ["a", "a", "b", "b", "a", "b"],
        "prov": ["p"] * 6,
        "year": [2023] * 6,
        "month": [1, 2, 1, 2, 3, 3],
        "gen_MWh": [10.0, 20.0, 30.0, 40.0, 50.0, 60.0],
    })
    cap = pd.DataFrame({
        "city_id": ["a", "a", "b", "b", "a", "b"],
        "year": [2023] * 6, "month": [1, 2, 1, 2, 3, 3],
        "cap_MW": [10.0, 10.0, 30.0, 30.0, 10.0, 30.0],
    })
    kb = pd.DataFrame({"prov": ["p"], "K": [2.0], "B": [100.0]})
    out = add_provincial_affine_capacity_b_period(pre, kb, cap)
    # For JanFeb the denominator is (10+30)*744 + (10+30)*672 = 40*1416.
    b_jan_total = 100.0 * 40.0 * 744.0 / (40.0 * 1416.0)
    b_feb_total = 100.0 * 40.0 * 672.0 / (40.0 * 1416.0)
    assert b_jan_total + b_feb_total == pytest.approx(100.0)
    g = out[out.month.le(2)]
    assert g.Pbase_MWh.sum() == pytest.approx(2.0 * (10 + 20 + 30 + 40) + 100.0)
    assert g.Pbase_MWh.iloc[0] - 2 * 10.0 == pytest.approx(0.25 * b_jan_total)
    march = out[out.month.eq(3)]
    assert march.Pbase_MWh.sum() == pytest.approx(2.0 * (50 + 60) + 100.0)


def test_normalization_uses_jan_feb_as_one_period_and_preserves_total():
    pre = pd.DataFrame({
        "city_id": ["a", "a", "b", "b", "a", "b"],
        "prov": ["p"] * 6, "year": [2023] * 6,
        "month": [1, 2, 1, 2, 3, 3],
        "gen_MWh": [10.0, 20.0, 30.0, 40.0, 50.0, 60.0],
    })
    cap = pre[["city_id", "year", "month"]].assign(cap_MW=[10.0, 10.0, 30.0, 30.0, 10.0, 30.0])
    base = add_provincial_affine_capacity_b_period(pre, pd.DataFrame({"prov": ["p"], "K": [2.0], "B": [100.0]}), cap)
    out = compute_calibrated_period(base, {"a": 2.0, "b": 1.0})
    g = out[out.period.eq("JanFeb")]
    assert g.a_bar.nunique() == 1
    # a_bar is Pbase-weighted across both months, not separately per month.
    expected = (g.Pbase_MWh * g.a_c).sum() / g.Pbase_MWh.sum()
    assert g.a_bar.iloc[0] == pytest.approx(expected)
    assert out.generation_calibrated_MWh.sum() == pytest.approx(base.Pbase_MWh.sum())
    assert g.generation_calibrated_MWh.sum() == pytest.approx(g.Pbase_MWh.sum())
