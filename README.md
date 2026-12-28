# China city-level hourly wind power generation reconstruction (1989–2023)

Code accompanying the manuscript **“Hourly Reconstruction of Historical Wind
Power Generation for China's Cities”**.

> **Current code and parameters: official-reporting-period v2 (2026-12-28).**
> The provincial affine calibration is fitted on official reporting periods
> taken from both source tables: January–February is the **cumulative-table
> February value** (one period), and March–December use current-month values.
> A complete unit-year has 11 periods. K and B were refitted for all 30
> provinces, the intercept B is allocated over the whole reported period by
> capacity-hours, and fixed city weights were re-estimated (lambda=0.3,
> 22 cities, range 0.363–2.615). `city_share/official_periods.py` implements
> the corrected pipeline. The old calendar-month capacity-B helper is kept
> only for reproducing the superseded 2026-12-27 intermediate release.
> Updated parameter tables and validation diagnostics are bundled under
> `parameters/`.

## Released layout (v5.8 package)

The current release has one NetCDF4 file and one same-city CSV companion for each
city in each of the three series:

```text
china_wind_generation_v58/
├── README.md
└── city/
    ├── wind_calibrated_generation/<city_id>.nc + <city_id>.csv
    ├── generation_calibrated/<city_id>.nc + <city_id>.csv
    ├── official_aligned_generation/<city_id>.nc + <city_id>.csv
    ├── calibration_parameters/
    ├── MANIFEST_SHA256.csv
    └── README.md
```

Here `city_id` is the lowercase-pinyin city identifier with a double
underscore, e.g. `city/generation_calibrated/anhui__anqing.nc`; it is also the
filename stem. There is no per-city subdirectory or `full_year/gen.nc` suffix.
The figures use `figures/release_layout.py`, which reads this flat layout and
retains a read-only fallback for the older nested archive. The packaged data
README and checksum manifest travel with the archive and should be preferred
over any path mentioned in older working notes.

Each CSV is a long-format hourly mirror of its paired NetCDF with columns, in
order, `technology,year,month,day,hour,generation`. `technology` is `total`,
`onshore` or `offshore`; rows are grouped in that order. `hour` is the UTC hour
1–24 and `generation` is hourly MWh. `total` rows are always present even for
single-technology cities. Hours where the corresponding NetCDF value is NaN are
omitted rather than written as empty rows or zeros; this affects only early
`offshore` hours in the 27 offshore-capable cities. NetCDF remains the
authoritative full array; the CSV carries the three hourly generation
technologies but not monthly aggregates or coefficients.

The umbrella also has a separate `county/` exploratory annex. It contains 1,428
county NetCDF files (counties with at least one mapped wind farm among all 304
cities) plus lookup, farm-to-county crosswalk and QC tables. County values are a
model-derived constrained disaggregation of the city-level
`generation_calibrated` series; they are **not independently calibrated or
validated against county observations** and must be used with that caveat.
Summing counties reproduces the city series by construction, which is not an
accuracy validation. The county annex is NetCDF-only: no per-county CSV mirrors
are supplied because they would be impractically large. The separate city
archive remains city-only and unchanged; county data are delivered in their own
archive.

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
- `generation_calibrated` applies the capacity-weighted allocation of the
  affine intercept B and a fixed relative city weight a_c to the fixed
  provincial K,B. It is the series for independent evaluation.
- `official_aligned_generation` adds the official city-year and
  province-month constraints. It is a constrained accounting product, not
  independent validation data.

## City-share calibration

The fixed provincial affine relation is `G_corr = K G + B`. For 2013–2023,
the production release allocates the affine intercept `B` by same-month
installed capacity and then applies one fixed relative city weight `a_c` per
city:

```text
Pbase(c,t) = K_p * Gwind(c,t) + B_p * C(c,m) / [sum_j C(j,m) * N_m]

a_bar(p,m) = sum_{c,t in m} Pbase(c,t) * a_c
             / sum_{c,t in m} Pbase(c,t)

G_cal(c,t) = Pbase(c,t) * a_c / a_bar(p,m)
```

`C(c,m)` is total monthly installed wind capacity (onshore + offshore), and
`N_m` is the number of hours in the month. The same `B` increment per MW is
added at **every hour** of the month, not only in high-wind hours. Within each
province-month, the weighted mean `a_bar` enforces conservation of `KX+B`
exactly. `G_cal` is `generation_calibrated`.

The fixed weights `a_c` were re-estimated on this new base using the same
**102 city-year observations in 22 cities over 2013–2023** (the single 2012
Zhongwei observation is excluded because the provincial affine calibration
starts in 2013). The objective is the sum of squared log annual residuals plus
`lambda * sum(log(a_c)^2)`. Expanding-window forward validation (train on
years before each test year; evaluate 2018–2023; 91 city-years) selects
`lambda = 0.3` on the new base as well. All other 282 cities have a fixed
weight of one and must not be described as city-calibrated. The coefficient
`a_c` is a relative weight, not a direct annual multiplier; its effective
multiplier is `a_c / a_bar(p,m)` and varies by province-month. There is one
fixed `a_c` per city, not annual coefficients. The new range is 0.426–2.652
(previous release 0.381–2.972). Training mean absolute log error is 0.1592
(previous release 0.1684; new base with old weights 0.1603); forward-validation
mean absolute log error is 0.1939 (previous 0.2080).

The calibrated-province universe excludes Xizang: its two cities are retained
in the release but have no K,B or city-share parameters and remain equal to
their old aligned values in both later series. Two capacity-only months
(Zhangye 2020-11/12) are included in the new calibrated series because capacity
is recorded there even though the wind-calibrated series starts in 2021.

The production release was frozen as `Bcap_lambda0.3_2026-12-27`. The original
wind-proportional affine helper (`add_provincial_affine`) remains in
`city_share/calibration.py` for reproducing the earlier branch only; the new
capacity-B branch and full audit are documented in
`parameters/city_share/Bcap_method_change_record.json` and the dataset README.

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
- After the B-by-capacity recalibration and Taizhou repair (2026-12-27), the
  capacity screen uses monthly cumulative installed capacity for all 304
  cities (2013–2023). `wind_calibrated_generation` has no exceedance (max
  ratio 0.96 to same-month capacity; 0.98 to end-2023 capacity). The new
  `generation_calibrated` exceeds same-month capacity in 237 cities /
  166,129 hours (max 3.69x); against end-2023 capacity the count is 195 /
  51,360 (max 2.82x). The new `official_aligned_generation` exceeds in 253 /
  170,347 hours (max 6.61x; 201 / 69,786 max 6.61x against end-2023 capacity).
  The historical old affine series exceeds in 285 cities / 360,536 hours.
  These screens are descriptive and conditional on the stated uniform
  B-per-MW-hour allocation; they are not operating-history validation.
- The capacity-weighted allocation of `B` materially changes city shares: 270
  of 302 calibrated cities changed total 2013–2023 generation by more than
  1e-6 MWh relative to the previous release. Only 22 cities have official
  annual observations used for fitting; the city-level accuracy of the others
  is not independently validated. This is a method revision, not a small
  refit. See `parameters/city_share/capacity_screen_summary.json`,
  `parameters/city_share/release_summary.json`, and `city_share/README.md`.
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
city_share/calibration.py   old wind-proportional affine helper, new
                            add_provincial_affine_capacity_b, city-share
                            calculation and ridge/forward-diagnostic helpers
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

## 2024–2025 validation (separate from the release archive)

The 2024–25 predictions were produced with the frozen 2013–2023 parameters:
fixed provincial K,B, new fixed lambda=0.3 city weights, and capacity-shared B.
They are stored separately under `m4prod/validation_2425_Bcap/` (not in the
1989–2023 dataset or its manifest). No official year or province-month
constraints are imposed on validation predictions.

On the 38 official held-out city-year observations (22 cities), the new
calibrated mean absolute log error is 0.1716 versus 0.1697 for the previous
release calibrated series (essentially tied, slightly worse), while both are
better than their no-city-weight baselines. The new method therefore does not
improve 2024–25 validation; do not claim otherwise. Full diagnostics are in
`validation_metrics_2024_2025_new_method.csv` and the separate directory's
README. The old 2024–25 diagnostic belongs to the old baseline and is archived
as `superseded_city_share_diagnostic_2024_2025.csv` in the parameter mirror.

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
