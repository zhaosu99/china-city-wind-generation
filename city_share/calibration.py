"""City-share generation calibration for 2013-2023.

The provincial affine parameters (K, B) are held fixed at their previously
published values.  The new parameters are non-negative relative city weights
a_c.  For a province-month p,m with pre-generation city totals x_c,m,

    a_bar(p,m) = sum_j x_j,m a_j / sum_j x_j,m
    G_cal(c,t) = G_old(c,t) a_c / a_bar(p,m)

where G_old is the old affine-calibrated series.  The factor divides out
a_bar, so the sum over cities is unchanged within every province-month.
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pandas as pd
from scipy.optimize import minimize


def _as_weight_series(weights: pd.DataFrame | pd.Series | Mapping[str, float]) -> pd.Series:
    if isinstance(weights, pd.DataFrame):
        if {"city_id", "a_c"}.issubset(weights.columns):
            return weights.set_index("city_id")["a_c"].astype(float)
        raise ValueError("weights DataFrame needs city_id and a_c columns")
    if isinstance(weights, pd.Series):
        return weights.astype(float)
    return pd.Series(weights, dtype=float)


def add_provincial_affine(monthly_pre: pd.DataFrame, kb: pd.DataFrame) -> pd.DataFrame:
    """Apply the fixed provincial K,B relation to pre-generation monthly totals.

    Parameters
    ----------
    monthly_pre:
        Columns ``city_id, prov, year, month, gen_MWh``.  ``gen_MWh`` is the
        wind-speed-calibrated (pre-generation-calibration) monthly series.
    kb:
        Provincial affine parameters with columns ``prov, K, B``.  B is in
        MWh per month and K is dimensionless.

    Returns
    -------
    DataFrame with ``Pbase_MWh = K*X_pm + B`` distributed back to cities in
    proportion to their pre-generation values.  This is algebraically the same
    as multiplying each city by ``F = K + B / X_pm``.
    """
    required = {"city_id", "prov", "year", "month", "gen_MWh"}
    missing = required.difference(monthly_pre.columns)
    if missing:
        raise ValueError(f"monthly_pre is missing columns: {sorted(missing)}")
    d = monthly_pre.copy()
    kb = kb.drop_duplicates("prov").set_index("prov")
    d["Xp_MWh"] = d.groupby(["prov", "year", "month"], sort=False)["gen_MWh"].transform("sum")
    d["K"] = d["prov"].map(kb["K"])
    d["B"] = d["prov"].map(kb["B"])
    if d[["K", "B"]].isna().any().any():
        raise ValueError("No K,B found for at least one province")
    if (d["Xp_MWh"] <= 0).any():
        raise ValueError("Non-positive province-month pre-generation total")
    if (d["K"] + d["B"] / d["Xp_MWh"] < 0).any():
        raise ValueError("Provincial affine factor is negative")
    d["Yhat_MWh"] = d["K"] * d["Xp_MWh"] + d["B"]
    d["F_pm"] = d["K"] + d["B"] / d["Xp_MWh"]
    d["Pbase_MWh"] = d["gen_MWh"] * d["F_pm"]
    return d


def add_provincial_affine_capacity_b(
    monthly_pre: pd.DataFrame,
    kb: pd.DataFrame,
    capacity: pd.DataFrame,
) -> pd.DataFrame:
    """Apply K,B with the intercept B allocated by installed capacity.

    This is the generation calibration branch frozen for the 2026-12-27
    ``Bcap_lambda0.3`` release.  The slope acts on each city's wind-calibrated
    generation while B (MWh per province-month) is split by same-month
    installed capacity:

        Ctot(p,m)    = sum_j capacity(j,m)
        Pbase(c,m)   = K_p * gen(c,m) + B_p * capacity(c,m) / Ctot(p,m)

    ``monthly_pre`` must contain every city-month in the calibration universe,
    including capacity-only city-months with ``gen_MWh=0``; the caller must add
    those rows so the denominator includes all installed capacity.  Capacity
    rows without a matching ``monthly_pre`` row do not enter the denominator.

    Parameters
    ----------
    monthly_pre:
        Columns ``city_id, prov, year, month, gen_MWh``.
    kb:
        Columns ``prov, K, B``; B is MWh per province-month.
    capacity:
        Columns ``city_id, year, month, cap_MW``.

    Returns
    -------
    DataFrame with ``cap_MW``, ``Ctot_MW``, ``Yhat_total_MWh`` and
    ``Pbase_MWh``.  ``Pbase_MWh`` sums to ``K*X_total + B`` per
    province-month.
    """
    required = {"city_id", "prov", "year", "month", "gen_MWh"}
    missing = required.difference(monthly_pre.columns)
    if missing:
        raise ValueError(f"monthly_pre is missing columns: {sorted(missing)}")
    req_cap = {"city_id", "year", "month", "cap_MW"}
    missing_cap = req_cap.difference(capacity.columns)
    if missing_cap:
        raise ValueError(f"capacity is missing columns: {sorted(missing_cap)}")
    d = monthly_pre.copy()
    c = capacity[["city_id", "year", "month", "cap_MW"]].copy()
    if c.duplicated(["city_id", "year", "month"]).any():
        raise ValueError("capacity has duplicate city-month keys")
    d = d.merge(c, on=["city_id", "year", "month"], how="left", validate="many_to_one")
    if d["cap_MW"].isna().any():
        raise ValueError("missing installed capacity for at least one city-month")
    if (d["cap_MW"] < 0).any():
        raise ValueError("installed capacity must be non-negative")
    d["Ctot_MW"] = d.groupby(["prov", "year", "month"], sort=False)["cap_MW"].transform("sum")
    if (d["Ctot_MW"] <= 0).any():
        raise ValueError("a province-month has zero total installed capacity")
    d["Xp_MWh"] = d.groupby(["prov", "year", "month"], sort=False)["gen_MWh"].transform("sum")
    kb = kb.drop_duplicates("prov").set_index("prov")
    d["K"] = d["prov"].map(kb["K"])
    d["B"] = d["prov"].map(kb["B"])
    if d[["K", "B"]].isna().any().any():
        raise ValueError("No K,B found for at least one province")
    d["Yhat_total_MWh"] = d["K"] * d["Xp_MWh"] + d["B"]
    d["Pbase_MWh"] = d["K"] * d["gen_MWh"] + d["B"] * d["cap_MW"] / d["Ctot_MW"]
    if not np.allclose(d.groupby(["prov", "year", "month"], sort=False)["Pbase_MWh"].sum(),
                        d.groupby(["prov", "year", "month"], sort=False)["Yhat_total_MWh"].first(),
                        rtol=1e-12, atol=1e-8):
        raise ValueError("capacity-B baseline does not conserve K*X+B")
    return d


def compute_calibrated_monthly(
    monthly: pd.DataFrame,
    weights: pd.DataFrame | pd.Series | Mapping[str, float],
) -> pd.DataFrame:
    """Apply city-share weights to a monthly baseline.

    ``monthly`` needs ``city_id, prov, year, month, Pbase_MWh``.  Missing
    ``city_id`` entries in ``weights`` are interpreted as a_c = 1.  The
    returned frame has the original rows, the weight used, the weighted
    province-month mean ``a_bar``, and ``generation_calibrated_MWh``.
    """
    required = {"city_id", "prov", "year", "month", "Pbase_MWh"}
    missing = required.difference(monthly.columns)
    if missing:
        raise ValueError(f"monthly is missing columns: {sorted(missing)}")
    w = _as_weight_series(weights)
    d = monthly.copy()
    if not np.isfinite(d["Pbase_MWh"]).all() or (d["Pbase_MWh"] < 0).any():
        raise ValueError("Pbase_MWh must be finite and non-negative")
    d["a_c"] = d["city_id"].map(w).fillna(1.0).astype(float)
    if not np.isfinite(d["a_c"]).all() or (d["a_c"] <= 0).any():
        raise ValueError("City-share weights must be finite and strictly positive")
    group = [d["prov"], d["year"], d["month"]]
    d["sum_Pbase_MWh"] = d.groupby(group, sort=False)["Pbase_MWh"].transform("sum")
    d["sum_aP_MWh"] = (d["a_c"] * d["Pbase_MWh"]).groupby(group, sort=False).transform("sum")
    if (d["sum_Pbase_MWh"] <= 0).any() or (d["sum_aP_MWh"] <= 0).any():
        raise ValueError("A province-month has a non-positive total")
    d["a_bar"] = d["sum_aP_MWh"] / d["sum_Pbase_MWh"]
    d["generation_calibrated_MWh"] = (
        d["Pbase_MWh"] * d["a_c"] * d["sum_Pbase_MWh"] / d["sum_aP_MWh"]
    )
    return d


def fit_city_share_weights(
    monthly: pd.DataFrame,
    observations: pd.DataFrame,
    *,
    lam: float,
    bounds: tuple[float, float] = (-3.0, 3.0),
    maxiter: int = 3000,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fit relative city weights against official city-year wind generation.

    The loss is the sum of squared log residuals of annual city totals plus
    ``lam * sum(log(a_c)^2)``.  Only cities listed in ``observations`` are
    optimised; every other city in the province has a_c fixed at one.
    The caller must pass only the intended training rows (i.e. 2013-2023
    for the production fit).

    Parameters
    ----------
    monthly:
        Monthly baseline for the relevant province-years, with columns
        ``city_id, prov, year, month, Pbase_MWh`` and all cities needed to
        compute the within-province-month weighted mean.
    observations:
        Columns ``city_id, year, official_MWh``.  A ``prov`` column is
        optional; if absent it is attached from ``monthly``.  If only
        ``official_yikWh`` is present it is converted (1e5 MWh per yi kWh).
    lam:
        Ridge penalty on squared log weights.

    Returns
    -------
    weights:
        Columns ``city_id, prov, a_c, n_obs``.
    diagnostics:
        One row per fitted province with convergence information.
    """
    if lam < 0:
        raise ValueError("lam must be non-negative")
    obs = observations.copy()
    if "official_MWh" not in obs.columns:
        if "official_yikWh" not in obs.columns:
            raise ValueError("observations needs official_MWh or official_yikWh")
        obs["official_MWh"] = obs["official_yikWh"].astype(float) * 1e5
    if "prov" not in obs.columns:
        cmap = monthly[["city_id", "prov"]].drop_duplicates()
        if cmap["city_id"].duplicated().any():
            raise ValueError("A city_id maps to multiple provinces in monthly")
        obs = obs.merge(cmap, on="city_id", how="left", validate="many_to_one")
    required = {"city_id", "prov", "year", "official_MWh"}
    if not required.issubset(obs.columns):
        raise ValueError(f"observations is missing columns: {sorted(required.difference(obs.columns))}")
    if obs["prov"].isna().any():
        raise ValueError("observations contains cities absent from monthly")
    if not (obs["official_MWh"] > 0).all():
        raise ValueError("official_MWh must be strictly positive")

    all_weights: list[pd.DataFrame] = []
    diagnostics: list[dict] = []
    for prov, pobs in obs.groupby("prov", sort=True):
        obs_cities = sorted(pobs["city_id"].unique())
        mon = monthly[monthly["prov"] == prov]
        mon = mon[mon["year"].isin(sorted(pobs["year"].unique()))]
        if mon.empty:
            raise ValueError(f"No monthly rows for fitted province {prov!r}")
        allc = sorted(mon["city_id"].unique())
        ally = sorted(mon["year"].unique())
        allm = sorted(mon["month"].unique())
        ai = {c: i for i, c in enumerate(allc)}
        yi = {y: i for i, y in enumerate(ally)}
        mi = {m: i for i, m in enumerate(allm)}
        arr = np.zeros((len(allc), len(ally), len(allm)), dtype=float)
        for row in mon.itertuples(index=False):
            arr[ai[row.city_id], yi[int(row.year)], mi[int(row.month)]] += float(row.Pbase_MWh)
        if np.any(arr.sum(axis=0) <= 0):
            raise ValueError(f"Zero province-month baseline for fitted province {prov!r}")
        untouched = np.array([c not in set(obs_cities) for c in allc], dtype=bool)
        obs_idx = np.array([ai[c] for c in obs_cities], dtype=int)
        obs_rows = [(ai[r.city_id], yi[int(r.year)], float(r.official_MWh))
                    for r in pobs.itertuples(index=False)]
        # Every observed city-year must have a baseline value.
        if any(arr[i, y].sum() <= 0 for i, y, _ in obs_rows):
            raise ValueError(f"Observed city has zero annual baseline in {prov!r}")

        def objective(u: np.ndarray) -> float:
            a = np.ones(len(allc))
            a[obs_idx] = np.exp(u)
            aP = arr * a[:, None, None]
            den = aP.sum(axis=0)
            ann = (aP * (arr.sum(axis=0) / den)[None, :, :]).sum(axis=2)
            residual = np.array([np.log(ann[i, y]) - np.log(v) for i, y, v in obs_rows])
            return float(np.dot(residual, residual) + lam * np.dot(u, u))

        res = minimize(
            objective,
            np.zeros(len(obs_cities)),
            method="L-BFGS-B",
            bounds=[bounds] * len(obs_cities),
            options={"maxiter": maxiter, "ftol": 1e-13},
        )
        if not res.success:
            raise RuntimeError(f"Weight fit did not converge for {prov!r}: {res.message}")
        all_weights.append(pd.DataFrame({
            "city_id": obs_cities,
            "prov": prov,
            "a_c": np.exp(res.x),
            "n_obs": [int((pobs["city_id"] == c).sum()) for c in obs_cities],
        }))
        diagnostics.append({
            "prov": prov, "n_cities": len(obs_cities), "n_obs": len(obs_rows),
            "lam": lam, "success": bool(res.success), "objective": float(res.fun),
            "nit": int(res.nit), "max_abs_log_a": float(np.abs(res.x).max()),
        })
    weights = pd.concat(all_weights, ignore_index=True)
    return weights, pd.DataFrame(diagnostics)
