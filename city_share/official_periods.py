"""Official-reporting-period generation calibration (v2, 2026-12-28).

This module replaces the earlier calendar-month convention of the 2026-12-27
capacity-B helper.  The Chinese official provincial tables report January and
February jointly: the January--February total is the *cumulative-value* table
entry for February.  March--December use current-month values.  A complete
unit-year therefore has eleven reporting periods, not twelve.

For province p and reporting period r

    x[p,r] = sum_{c in p} sum_{t in r} Gpre(c,t)
    K[p], B[p] = non-negative-intercept least squares of y[p,r] on x[p,r]

with B in MWh per reported province-period.  The intercept is allocated over
the whole period and every calibrated city:

    Pbase(c,t) = K[p] Gpre(c,t)
                 + B[p] C(c,m(t)) / sum_{m in r} sum_{j in p} C(j,m) Nm

    abar(p,r)  = sum_{c in p,t in r} Pbase(c,t) a[c]
                 / sum_{c in p,t in r} Pbase(c,t)
    Gcal(c,t)  = Pbase(c,t) a[c] / abar(p,r)

The onshore and offshore components use the same multiplier.  a_c values must
be released parameter inputs, not refitted inside these application helpers.
"""

from __future__ import annotations

import calendar
from collections.abc import Mapping

import numpy as np
import pandas as pd

from .calibration import _as_weight_series


def _period_key(month: pd.Series) -> pd.Series:
    return np.where(month.astype(int).le(2), "JanFeb", month.astype(int).astype(str))


def reported_period_table(
    current_monthly: pd.DataFrame,
    cumulative_february: pd.DataFrame,
) -> pd.DataFrame:
    """Build official provincial reporting-period totals from both source tables.

    Parameters
    ----------
    current_monthly:
        Current-month values with ``prov, year, month, value_MWh``.  January
        may be absent or zero; February current-month values are not used for
        the January--February period.
    cumulative_february:
        Cumulative-table February values with ``prov, year, value_MWh``.
        These are the January--February official totals.

    Returns a table with ``prov, year, period, official_MWh``.  Period is
    ``JanFeb`` or the calendar-month string.  Zero/missing official entries
    are retained; downstream calibration should use positive observations.
    """
    for frame, cols, name in [
        (current_monthly, {"prov", "year", "month", "value_MWh"}, "current_monthly"),
        (cumulative_february, {"prov", "year", "value_MWh"}, "cumulative_february"),
    ]:
        missing = cols.difference(frame.columns)
        if missing:
            raise ValueError(f"{name} is missing columns: {sorted(missing)}")
    cur = current_monthly[current_monthly["month"].ge(3)].copy()
    cur["period"] = cur["month"].astype(int).astype(str)
    cum = cumulative_february.copy()
    cum["period"] = "JanFeb"
    cum = cum.rename(columns={"value_MWh": "value_MWh"})
    out = pd.concat(
        [cum[["prov", "year", "period", "value_MWh"]], cur[["prov", "year", "period", "value_MWh"]]],
        ignore_index=True,
    ).rename(columns={"value_MWh": "official_MWh"})
    if out.duplicated(["prov", "year", "period"]).any():
        raise ValueError("duplicate province-year-period in official tables")
    order = {"JanFeb": 0, **{str(i): i for i in range(3, 13)}}
    out["_o"] = out["period"].map(order)
    return out.sort_values(["prov", "year", "_o"]).drop(columns="_o").reset_index(drop=True)


def fit_affine_kb_periods(
    pre_city_month: pd.DataFrame,
    official_periods: pd.DataFrame,
    *,
    min_obs: int = 3,
) -> pd.DataFrame:
    """Fit K, B per province on positive reported-period totals (2013--2023).

    pre_city_month needs ``prov, year, month, gen_MWh``.  official_periods
    needs ``prov, year, period, official_MWh``.  Month 1 and month 2 are
    summed to x(p,JanFeb).  If the unconstrained intercept is negative it is
    set to zero and the slope is re-estimated through the origin.
    """
    req = {"prov", "year", "month", "gen_MWh"}
    if not req.issubset(pre_city_month.columns):
        raise ValueError(f"pre_city_month is missing columns: {sorted(req.difference(pre_city_month.columns))}")
    reqo = {"prov", "year", "period", "official_MWh"}
    if not reqo.issubset(official_periods.columns):
        raise ValueError(f"official_periods is missing columns: {sorted(reqo.difference(official_periods.columns))}")
    x = pre_city_month.copy()
    x["period"] = _period_key(x["month"])
    x = x.groupby(["prov", "year", "period"], as_index=False)["gen_MWh"].sum().rename(columns={"gen_MWh": "x"})
    z = x.merge(official_periods[["prov", "year", "period", "official_MWh"]], on=["prov", "year", "period"], how="inner")
    z = z[z["official_MWh"].gt(0)].copy()
    rows = []
    for prov, g in z.groupby("prov", sort=True):
        a = g["x"].to_numpy(float)
        y = g["official_MWh"].to_numpy(float)
        if len(a) < min_obs:
            raise ValueError(f"Fewer than {min_obs} official periods for {prov!r}")
        K = float(np.cov(a, y, ddof=1)[0, 1] / np.var(a, ddof=1))
        B = float(y.mean() - K * a.mean())
        constrained = bool(B < 0)
        if constrained:
            K = float((a * y).sum() / (a * a).sum())
            B = 0.0
        pred = K * a + B
        r2 = float(np.corrcoef(a, y)[0, 1] ** 2)
        rows.append(dict(prov=prov, K=K, B=B, n=len(a), r2=r2, sum_x=float(a.sum()), sum_y=float(y.sum()), constrained=constrained))
    return pd.DataFrame(rows)


def add_provincial_affine_capacity_b_period(
    monthly_pre: pd.DataFrame,
    kb: pd.DataFrame,
    capacity: pd.DataFrame,
) -> pd.DataFrame:
    """Apply K, B with B allocated by capacity-hours over each reported period.

    monthly_pre: ``city_id, prov, year, month, gen_MWh`` (city total; on/offshore
    components may be supplied separately using the same function).  capacity:
    ``city_id, year, month, cap_MW``.  K is dimensionless; B is MWh per reported
    province-period.  All positive-capacity city-months must be present.
    """
    required = {"city_id", "prov", "year", "month", "gen_MWh"}
    if not required.issubset(monthly_pre.columns):
        raise ValueError(f"monthly_pre is missing columns: {sorted(required.difference(monthly_pre.columns))}")
    req_cap = {"city_id", "year", "month", "cap_MW"}
    if not req_cap.issubset(capacity.columns):
        raise ValueError(f"capacity is missing columns: {sorted(req_cap.difference(capacity.columns))}")
    d = monthly_pre.copy()
    c = capacity[["city_id", "year", "month", "cap_MW"]].copy()
    if c.duplicated(["city_id", "year", "month"]).any():
        raise ValueError("capacity has duplicate city-month keys")
    d = d.merge(c, on=["city_id", "year", "month"], how="left", validate="many_to_one")
    if d["cap_MW"].isna().any() or d["cap_MW"].lt(0).any():
        raise ValueError("missing or negative installed capacity")
    d["_days"] = [calendar.monthrange(int(y), int(m))[1] for y, m in zip(d["year"], d["month"])]
    d["_hours"] = d["_days"] * 24
    d["period"] = _period_key(d["month"])
    d["_cap_hours"] = d["cap_MW"] * d["_hours"]
    d["D_ph"] = d.groupby(["prov", "year", "period"], sort=False)["_cap_hours"].transform("sum")
    if d["D_ph"].le(0).any():
        raise ValueError("a province-period has zero capacity-hours denominator")
    d["Xp_MWh"] = d.groupby(["prov", "year", "period"], sort=False)["gen_MWh"].transform("sum")
    kb2 = kb.drop_duplicates("prov").set_index("prov")
    d["K"] = d["prov"].map(kb2["K"])
    d["B"] = d["prov"].map(kb2["B"])
    if d[["K", "B"]].isna().any().any():
        raise ValueError("No K,B found for at least one province")
    d["B_MWh"] = d["B"] * d["_cap_hours"] / d["D_ph"]
    d["Pbase_MWh"] = d["K"] * d["gen_MWh"] + d["B_MWh"]
    d["Yhat_total_MWh"] = d["K"] * d["Xp_MWh"] + d["B"]
    lhs = d.groupby(["prov", "year", "period"], sort=False)["Pbase_MWh"].sum()
    rhs = d.groupby(["prov", "year", "period"], sort=False)["Yhat_total_MWh"].first()
    if not np.allclose(lhs, rhs, rtol=1e-11, atol=1e-7):
        raise ValueError("period Pbase sum does not equal K*x+B")
    return d.drop(columns=["_days", "_cap_hours"])


def compute_calibrated_period(
    monthly: pd.DataFrame,
    weights: pd.DataFrame | pd.Series | Mapping[str, float],
) -> pd.DataFrame:
    """Apply fixed a_c with Pbase-weighted normalization over reported periods.

    monthly needs ``city_id, prov, year, period`` (or ``month``) and
    ``Pbase_MWh``.  Missing city_ids in weights have a_c=1.  The returned
    a_bar is shared by both months of JanFeb; the sum of Gcal over all cities
    and hours in each province-period equals the sum of Pbase.
    """
    required = {"city_id", "prov", "year", "Pbase_MWh"}
    if not required.issubset(monthly.columns):
        raise ValueError(f"monthly is missing columns: {sorted(required.difference(monthly.columns))}")
    d = monthly.copy()
    if "period" not in d.columns:
        if "month" not in d.columns:
            raise ValueError("monthly needs period or month")
        d["period"] = _period_key(d["month"])
    w = _as_weight_series(weights)
    d["a_c"] = d["city_id"].map(w).fillna(1.0).astype(float)
    if not np.isfinite(d["a_c"]).all() or d["a_c"].le(0).any():
        raise ValueError("weights must be finite and strictly positive")
    group = [d["prov"], d["year"], d["period"]]
    sp = d.groupby(group, sort=False)["Pbase_MWh"].transform("sum")
    sa = (d["a_c"] * d["Pbase_MWh"]).groupby(group, sort=False).transform("sum")
    if sp.le(0).any() or sa.le(0).any():
        raise ValueError("non-positive Pbase sum in a province-period")
    d["a_bar"] = sa / sp
    d["generation_calibrated_MWh"] = d["Pbase_MWh"] * d["a_c"] / d["a_bar"]
    return d
