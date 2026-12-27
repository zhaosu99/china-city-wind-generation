# City-share calibration and official alignment

This directory documents the city-share stage of the frozen release
`Bcap_lambda0.3_2026-12-27`.

## Generation-calibrated baseline

Provincial `K,B` are held fixed at the Taizhou-repaired values. For
2013–2023, the affine intercept `B` is allocated across cities by same-month
installed wind capacity and uniformly over the hours of each month:

```text
Pbase(c,t) = K_p * Gwind(c,t) + B_p * C(c,m) / [sum_j C(j,m) * N_m]

a_bar(p,m) = sum_{c,t in m} Pbase(c,t) a_c
             / sum_{c,t in m} Pbase(c,t)

G_cal(c,t) = Pbase(c,t) a_c / a_bar(p,m)
```

`C(c,m)` is monthly cumulative installed wind capacity (onshore + offshore)
from `city_monthly_wind_capacity.csv`; `N_m` is the number of hours in the
month. The same B increment per MW is added at every hour, including low-wind
hours. This allocation rule is a method assumption with large city-level
effects; alternative within-month allocation changes results materially.

Within every province-month the sum over cities is exactly
`K_p * X(p,m) + B_p`, independent of `a_c`. The weights do not force city or
province totals to equal official values.

## Fitting fixed city weights

`fit_city_share_weights` fits one fixed relative weight per city by minimising

```text
sum_{c,y in training} [log(G_cal(c,y)) - log(Official(c,y))]^2
  + lambda * sum_c [log(a_c)]^2
```

with `log(a_c)` in [-3,3]. Only cities with official observations are
optimised; all others have `a_c=1`. The production fit uses 102 city-year
rows covering 22 cities in 2013–2023 and `lambda=0.3`. Lambda was selected on
the old wind-proportional base, then checked on the new base by the same
expanding-window forward validation: for each of 2018–2023, train only on
earlier years and predict the test year (91 city-years). On the new base the
mean absolute log error is 0.193914 at lambda=0.3 versus 0.203159 at lambda=0
and 0.195740 at lambda=0.1. The new estimated weights are in
`parameters/city_share/city_share_weights.csv`; they range from 0.426 to 2.652
(the previous release ranged 0.381 to 2.972).

No annual city coefficients are used. `a_c` is a relative weight, not a direct
multiplier; the effective scale is `a_c / a_bar(p,m)`, which varies by
province-month. Only 22 of 304 cities have estimated non-unit weights; 282
are fixed at one. Those 282 must not be described as city-calibrated.

Training mean absolute log error is 0.1592 for the new base + new weights,
compared with 0.1684 for the previous release and 0.1603 for the new base
with old weights. These are modest improvements. Training and forward results
are in `parameters/city_share/city_share_training_metrics.csv` and
`city_share_ridge_forwardCV.csv`.

`calibration.py` now provides `add_provincial_affine_capacity_b` for the new
branch and retains the old `add_provincial_affine` helper for the earlier
wind-proportional B branch only. The new production base is the frozen
`monthly_scaling_factors.csv` (`old_aligned_MWh` is a legacy column name for
`Pbase_MWh`). `compute_calibrated_monthly`, `fit_city_share_weights`
and all alignment functions operate on any supplied non-negative `Pbase_MWh`.

## Two capacity-only months

Gansu Zhangye has positive capacity in 2020-11/12 (100/99 MW) while its
wind-calibrated series starts in 2021. Those two months are included in the B
denominator and in the new calibrated series with zero wind component and the
capacity share of B (1,464 hours). Omitting them would assign about 8.36 GWh
of Gansu's B to other cities.

## Official alignment

`official_aligned_generation` starts from the new `generation_calibrated` and
applies two constraints:

1. the 102 anchored city-year observations in 67 province-years equal their
   official annual values;
2. official province-month reporting periods equal published values for 319
   of 330 calibrated province-years.

For anchored province-years, the city × period matrix is balanced with
non-negative iterative proportional fitting (raking): scaled city-year rows,
then scaled province-period columns, repeated until both margins converge.
This is not a single linear scaling: scaling columns once would break the
city-year totals. For complete province-years without anchors, official
period totals are allocated in proportion to calibrated city-month shares.
January–February is one period only when jointly reported. `alignment.py`
contains the raking and upward-target fallback implementation.

All 67 anchored province-years converged on the new base (max 6,029
iterations; row and column errors below 1e-11). The maximum relative error
on the 102 anchored annual totals is about 1e-11. The new aligned total is
3976.948 TWh over 2013–2023 (previous release 3977.018 TWh).

The 11 incomplete/non-positive official province-years remain at
`generation_calibrated`: Beijing 2019–2023; Sichuan 2013–2014; Guangxi 2013;
Jiangxi 2013; Henan 2015; Qinghai 2013.

Three province-years have anchored annual totals exceeding the official
monthly-table annual total. The target is raised to anchors plus the new
calibrated non-anchor annual total:

| Province-year | Official monthly sum (MWh) | Anchors (MWh) | New non-anchor calibrated (MWh) | Adjusted target (MWh) | Scale |
|---|---:|---:|---:|---:|---:|
| Sichuan 2015 | 750000 | 934000 | 162277.59 | 1096277.59 | 1.461703 |
| Qinghai 2020 | 6100000 | 6177000 | 15626.01 | 6192626.01 | 1.015185 |
| Qinghai 2021 | 9540000 | 9676000 | 81638.72 | 9757638.72 | 1.022813 |

These three are not exact matches to the original official totals.
`official_aligned_generation` is a constrained accounting product and must not
be used as independent validation.

## Evaluation after the new calibration

The city-year evidence is sparse: 102 observations, 22 of 304 cities, many
with one or two years. Relative to the previous release 270 of 302 calibrated
cities changed total 2013–2023 generation by more than 1e-6 MWh; this is a
method revision affecting city shares, not a minor re-fit. For cities without
official annual observations there is no independent validation.

Hourly capacity screen (same-month cumulative capacity, all 304 cities,
2013–2023; counts conditional on the constant per-MW-hour B allocation):

| Series | Cities over capacity | Hours over capacity | Max ratio |
|---|---:|---:|---:|
| wind_calibrated_generation | 0 | 0 | 0.96 |
| generation_calibrated (new) | 237 | 166,129 | 3.69 |
| official_aligned_generation (new) | 253 | 170,347 | 6.61 |
| previous generation_calibrated | 285 | 304,298 | 14.48 |

Against end-2023 capacity the new generation-calibrated count is 195 cities /
51,360 hours (max 2.82x) and aligned is 201 / 69,786 (max 6.61x). See
`parameters/city_share/capacity_screen_summary.json`. These screens are
descriptive, not operating-history validation. The old inventory-capacity
screen is withdrawn.

The Taizhou repair (all 13 records onshore; flags corrected for IDs 2519 and
3457; factors recomputed; Jiangsu K,B refitted) is included. The new candidate
drops the stale Taizhou offshore variables that the earlier repair had left in
generation/aligned NetCDFs. Old 2024–2025 city diagnostics used the old
wind-proportional baseline and are archived as `superseded_*`; they are not
validation of this release.

## Frozen production inputs

`parameters/city_share/` contains the authoritative tables for the new
release. Key files are `city_share_weights.csv`, `monthly_scaling_factors.csv`,
`city_share_ridge_forwardCV.csv`, `city_share_training_metrics.csv`,
`city_year_anchor_factors.csv`, `province_year_target_adjustments.csv`,
`official_alignment_convergence.csv`, `capacity_screen_*.csv/json`,
`release_summary.json`, and `Bcap_method_change_record.json`.
`monthly_scaling_factors.csv` has 33,842 rows; `old_aligned_MWh` is the
legacy column name for the new capacity-weighted pre-`a_c` baseline.


## Official-reporting-period v2 (current, 2026-12-28)

The earlier calendar-month formulas above describe the superseded 2026-12-27
intermediate release. The current API is in `official_periods.py`:

- `reported_period_table(current_monthly, cumulative_february)` builds official
  targets: January–February = the cumulative-table February value; March–December =
  current-month values. A complete unit-year has 11 periods.
- `fit_affine_kb_periods(pre_city_month, official_periods)` refits K,B per
  province on positive reported periods. B is MWh per reported province-period;
  negative intercepts are constrained to zero and K is then refitted through origin.
- `add_provincial_affine_capacity_b_period(monthly_pre, kb, capacity)` allocates B
  uniformly per installed MW-hour over the whole reporting period. For Jan–Feb,
  the denominator is `sum_{m in JanFeb} sum_j C(j,m) N_m`.
- `compute_calibrated_period(monthly, weights)` normalizes fixed a_c by the
  Pbase-weighted mean over each reporting period, not separately by calendar month.

The released v2 parameters are in `../parameters/`: 30 refitted K,B pairs
(Shanghai, Jiangxi and Henan have B=0), 22 non-unit city weights in
[0.363,2.615] and 282 unit weights. The 102 training city-years give MAE-log
0.154 versus 0.244 for the unweighted capacity-allocated baseline. The final
held-out city-year check, after excluding the 11 farms retired in 2024, gives
0.1587 versus 0.1697 for the earlier calibrated release. Historical
`wind_calibrated_generation` (1989–2023) is unchanged because the earliest
commissioning year is 1999; only the 2024 validation prediction required an
upstream retirement-window correction.
