# City-share calibration and official alignment

This package is the new stage of the reconstruction. It is intentionally not
named with a version suffix. The three cumulative output series are:

```text
wind_calibrated_generation
generation_calibrated
official_aligned_generation
```

## Calculation

`add_provincial_affine` applies the old fixed provincial relation

```text
F(p,m) = K_p + B_p / X(p,m)
G_old(c,t) = G_wind(c,t) * F(p,m)
```

`compute_calibrated_monthly` then computes

```text
a_bar(p,m) = sum_j x_j,m a_j / sum_j x_j,m
G_cal(c,t) = G_old(c,t) * a_c / a_bar(p,m)
```

The normalisation is within the same province-month as the target factor.
Consequently, the sum over cities is unchanged within every province-month;
`generation_calibrated` does not by itself match official city or province
totals exactly.

`fit_city_share_weights` fits the relative city weights by minimising

```text
sum_{c,y in training} [log(G_cal(c,y)) - log(Official(c,y))]^2
  + lambda * sum_c [log(a_c)]^2
```

with log(a_c) constrained to [-3, 3]. Only cities with official observations
are optimised; all other cities have `a_c=1`. The production fit uses
102 city-year rows covering 22 cities in 2013–2023 and `lambda=0.3`.
The separate 38 city-year 2024–2025 rows are a diagnostic and are not used in
the fit. They were inspected during method development and are not a
pristine blind test.

## Alignment

`rake_nonnegative_matrix` performs non-negative iterative proportional
fitting. Starting from the calibrated city × period matrix, it alternately
matches anchored city-year row totals and official province-period column
totals. It returns convergence diagnostics and raises if the margins are
infeasible.

`align_province_year` applies the documented fallback. If the anchored city
annual totals exceed the official period total, it raises the province-year
target to anchors + calibrated non-anchor annual total and rescales the
official period profile. This happened for Sichuan 2015, Qinghai 2020, and
Qinghai 2021 only. Do not describe those province-years as exact official
matches.

`months_from_period` converts official labels such as `2021年3月` and
`2021年1-2月` to the calendar months they cover. January–February is a
single period only when it is reported jointly.

## Frozen production inputs

`parameters/city_share/` contains the tables that define the actual release:

- `city_share_weights.csv` — a_c for all 304 cities; 22 estimated and 282
  fixed at one.
- `city_annual_official_observations.csv` — 102 training rows, 38
  diagnostic rows, one `excluded_pre2013` row.
- `city_year_anchor_factors.csv` — the anchored annual totals and their
  annual ratio to `generation_calibrated`.
- `official_monthly_completeness.csv` — 330 calibrated province-years;
  319 complete-positive, 11 incomplete.
- `province_year_target_adjustments.csv` — three raised targets.
- `official_alignment_convergence.csv` — raking convergence audit.
- `city_share_ridge_forwardCV.csv` — 2013-only forward validation used to
  select lambda.
- `city_share_diagnostic_2024_2025.csv` — the 38 withheld-city rows with
  official, baseline and generation-calibrated values.

`a_c` is a relative weight. The effective annual/monthly multiplier is not
`a_c`; it is `a_c / a_bar(p,m)` and varies by province-month.

## Scope and limitations

- The city weights are evidence-sparse: 22 of 304 cities, many with only
  one or two training years. Fixed weights of one for the other cities are
  not a claim that their shares are perfectly accurate.
- The 30-province calibration universe excludes Xizang. The two Xizang
  cities are retained in the three NetCDF series but have no K,B or
  city-share parameters, and remain equal to their old aligned values in
  `generation_calibrated` and `official_aligned_generation`.
- Capacity exceedances already exist after the provincial affine correction
  and are not created by the city-share layer. Using the capacity series
  actually used in the reconstruction and excluding Jiangsu Taizhou,
  `wind_calibrated_generation` has no exceedance. Taizhou is an upstream
  inventory flag conflict: all 13 Jiangsu Taizhou records are onshore by
  `陆海1-2=1`, but its 2013 (20 MW) and 2015 (80 MW) records are the only two
  rows among 11,073 with `onshore_flag=0`. For 2013–2016 its offshore_gen
  therefore equals total_gen while onshore_gen is NaN; from 2017
  total = onshore + offshore. Its capacity table also disagrees with the
  inventory. Over 2013–2023 on the remaining 303 cities, `generation_calibrated`
  exceeds same-month capacity in 284 cities (304,196 hours, max 14.48x);
  `official_aligned_generation` in 285 cities (287,065 hours, max 15.89x), and
  the old aligned series in 284 cities (316,709 hours, max 33.62x). Against a
  generous end-2023 capacity ceiling, the generation-calibrated count is 222
  cities / 69,594 hours (max 6.22x), slightly less extensive than the old
  aligned series (228 / 73,817, max 14.58x), but not eliminated. This is not an
  implication that hourly output is physically
  validated. See `parameters/city_share/capacity_screen_summary.json` for the
  corrected screen; an earlier inventory-based screen was invalid.
- The official-aligned series is a constrained accounting product and must
  not be used as independent validation against the official values it was
  built to match.
