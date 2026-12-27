# China city-level hourly wind power generation reconstruction (1989–2023)

Code accompanying the manuscript **“Hourly Reconstruction of Historical Wind
Power Generation for China's Cities”**.

The reconstruction produces hourly, city-level wind generation for mainland
China (1989–2023). This repository contains the earlier wind-speed and
provincial generation calibration code and the final city-share calibration
and official-statistics alignment code.

## Three release series

The current dataset has three cumulative series. The old series names
`calibration_generation` and `aligned_generation` are retired.

| Series directory | Wind-speed + operational adjustments | Generation-level calibration | Official-statistics alignment |
|---|---:|---:|---:|
| `wind_calibrated_generation` | yes | no | no |
| `generation_calibrated` | yes | yes | no |
| `official_aligned_generation` | yes | yes | yes, where applicable |

- `wind_calibrated_generation` is the old `calibration_generation` renamed:
  the direct model output after wind-speed calibration and operational
  adjustments, before any generation-level calibration.
- `generation_calibrated` adds the new city-share correction to the old
  provincial affine calibration. It is the series for independent
  evaluation.
- `official_aligned_generation` adds the official city-year and
  province-month constraints. It is a constrained accounting product, not
  independent validation data.

## City-share calibration

The fixed provincial affine relation is the earlier `G_corr = K G + B`.
For 2013–2023 the city-share correction is applied as

```text
F(p,m)      = K_p + B_p / X(p,m)
a_bar(p,m)  = sum_j [ X(j,m) / X(p,m) ] * a_j
G_cal(c,t)  = G_old(c,t) * a_c / a_bar(p,m)
```

`X(j,m)` is the wind-calibrated monthly generation of city `j`; `G_old` is
the old provincial-affine aligned series; and `G_cal` is
`generation_calibrated`. Within each province-month, the weighted mean
`a_bar` enforces conservation of the old provincial total exactly.

The relative weights `a_c` were fitted on **102 city-year observations in 22
cities over 2013–2023** (the single 2012 Zhongwei observation is excluded
because the provincial affine calibration starts in 2013). The objective is
the sum of squared log annual residual plus `lambda * sum(log(a_c)^2)`.
Forward-year cross-validation using 2013–2023 selected `lambda = 0.3`.
All other 282 cities have a fixed weight of one and must not be described as
city-calibrated. The coefficient `a_c` is a relative weight, not a direct
annual multiplier; its effective multiplier is `a_c / a_bar(p,m)`.
The calibrated-province universe excludes Xizang: its two cities are
retained in the release but have no K,B or city-share parameters and remain
equal to their old aligned values in both later series.

## Official alignment

`official_aligned_generation` starts from `generation_calibrated` and applies
two sets of constraints for 2013–2023:

1. city-year annual totals equal official values for the 102 anchored
   city-year observations in 67 province-years;
2. every official province-month period equals its published value for 319
   of 330 calibrated province-years.

For province-years that contain anchored city-years, the city × period
matrix is found by non-negative iterative proportional fitting (raking).
For the remaining complete province-years without anchors, the official
province-period totals are distributed in proportion to calibrated city
monthly shares. When January and February are jointly reported, they are
one official period.

The following limitations are part of the method definition:

- 11 province-years have incomplete or non-positive official monthly
  values and remain at `generation_calibrated`: Beijing 2019–2023, Sichuan
  2013–2014, Guangxi 2013, Jiangxi 2013, Henan 2015, Qinghai 2013.
- In three province-years the anchored city annual values alone exceed the
  official monthly-table annual total, so the province target is raised to
  anchored city totals plus the calibrated annual total of other cities:
  Sichuan 2015, Qinghai 2020, and Qinghai 2021. The precise values are in
  `parameters/city_share/province_year_target_adjustments.csv`.
- After the Taizhou onshore-flag repair (2026-12-27), the capacity screen uses
  the monthly cumulative capacity series actually used in the reconstruction,
  for all 304 cities and 24,838,512 city-hours in 2013–2023.
  `wind_calibrated_generation` has no exceedance (max ratios 0.96 to same-month
  capacity and 0.98 to end-2023 capacity). The provincial affine correction
  introduces exceedances: `generation_calibrated` exceeds same-month capacity
  in 285 cities / 304,298 hours (max 14.48x); against end-2023 capacity the
  count is 223 cities / 69,625 hours (max 6.22x). `official_aligned_generation`
  exceeds in 286 cities / 287,128 hours (max 15.89x) or 245 / 93,278 (max
  7.41x) against end-2023 capacity. The old released affine series exceeds in
  285 cities / 360,536 hours. The city-share layer does not create these
  exceedances and slightly reduces them, but does not eliminate them.
- Jiangsu Taizhou repair: all 13 Jiangsu Taizhou farms are onshore by
  陆海1-2=1; among 11,073 inventory rows only farm IDs 2519 (2013, 20 MW) and
  3457 (2015, 80 MW) had onshore_flag=0. Those flags and the Taizhou onshore
  capacity-adjustment factors (actual / corrected theoretical capacity) were
  fixed. Taizhou wind-calibrated output changed from 0.810212 to 0.316152 TWh
  over 2013–2023, offshore variables were removed, and wind-calibrated Taizhou
  now has zero capacity exceedance. Jiangsu K,B were refitted on the corrected
  series: K=1.358000888, B=66,470.583 MWh/month, n=112, R2=0.9270. All Jiangsu
  outputs and affected parameter tables were rebuilt. See
  `parameters/city_share/capacity_screen_summary.json` and
  `city_share/README.md`.

## New code

```text
city_share/calibration.py   province affine helper, city-share calculation,
                            ridge fitting and forward diagnostics helpers
city_share/alignment.py     period parsing, non-negative raking and the
                            documented upward-target fallback
city_share/README.md         mathematical and data contract details
tests/test_city_share.py     unit tests for conservation, margins, bounds,
                            feasibility, fallback and weight fitting
parameters/city_share/       frozen parameters and audit tables
```

The actual production release uses the frozen tables in
`parameters/city_share/`; the code here lets one reproduce and test the
calculations. The release is arranged as
`city_generation/{wind_calibrated_generation,generation_calibrated,official_aligned_generation}/`.
The per-city `a_c` table is
`parameters/city_share/city_share_weights.csv`.

## Existing wind-speed and provincial calibration pipeline

The following parts remain the valid upstream stages and are documented in
`workflows/README.md` and `docs/provenance.md`:

### Wind-speed calibration (M4, wind-only)

For each province and season, a smooth wind-speed SMAPE surface `W(k,b)` is
built against the CDMet-constrained benchmark. The one-dimensional valley
`b*(k) = argmin_b W(k,b)` is followed and the point with the minimum
**wind-speed** SMAPE is selected. Generation data are not used to select
`(k,b)`. Implementation: `pipeline/m4_selection.py`; final table:
`parameters/optimal_kb_M4.csv`.

### Provincial generation-level calibration

For each province, the old `G_corr = K G + B` was fitted to official
province-month generation over 2013–2023 with `B >= 0`. This provincial
stage remains the first generation-level layer. Implementation:
`drivers/fit_generation_calibration.py`; parameter table:
`parameters/gen_correction_M4prod_final.csv`.

The earlier release builder `drivers/build_final_city.py` produced the old
provincial-affine `aligned_generation`; it is retained for audit but its
output is **not** the new `official_aligned_generation`. The current
city-share layer supersedes it for 2013–2023.

### Cross-validation (earlier provincial stage)

The K,B CV uses the final 143-period grid (2013–2025; January–February
merged) and 50 seasonally stratified 80/20 splits. The M4 selection is fixed
before each split; `(K,B)` is re-fitted on each training fold. See
`drivers/cv_m4.py`, `drivers/cv_base.py`.

## Repository layout

```text
pipeline/       core reconstruction modules and M4 selection
drivers/        CV, provincial generation fit and old production drivers
city_share/     city-share calibration, raking and alignment core
validation/     provincial out-of-sample validation and earlier figures
figures/        earlier figure-rendering scripts
workflows/      calibration, validation and production entry points
parameters/     wind-speed/K,B tables and city-share parameters
tests/          unit tests for all stages
legacy/         old M2 scripts, kept only for audit
docs/           provenance, code map and city-share method notes
```

## Checks

Run the new tests with:

```bash
python -m pytest -q tests/test_city_share.py
```

The full suite also covers the earlier wind-only selection, non-negative
intercept, CV grid and production fit:

```bash
python -m pytest -q tests
```

## Data and code availability

The three reconstructed series and their parameters are archived separately;
this repository does not redistribute ERA5, CDMet, the wind-farm inventory
or official statistics. Input paths for the upstream pipeline are configured
through `WINDPAPER_*` environment variables (`config.example.env`).

## License and citation

Code: MIT (`LICENSE`). Dataset: CC BY 4.0. Citation metadata: `CITATION.cff`.
