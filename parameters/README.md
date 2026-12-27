# Parameter tables — official-reporting-period v2 (2026-12-28)

| File | Content |
|---|---|
| `optimal_kb_M4.csv` | wind-only province×season k,b; 120 rows; unchanged |
| `gen_correction_M4prod_final.csv` / `gen_correction_M4prod.csv` | current 30-province K,B refitted on corrected official reporting periods; 47BDC887A73F4E27… (LF-normalised SHA256) |
| `city_share_weights.csv` | 304 fixed a_c values; 22 estimated in [0.3633,2.6149], 282 at one; with n and training years |
| `city_share_training_metrics.csv` | old release, v2 capacity-allocated baseline, and v2 weighted metrics |
| `city_share_ridge_forwardCV.csv` | 8-value lambda grid; n=91; lambda=0.3 selected; MAE-log range 0.191–0.214 |
| `release_summary.json` | v2 totals, ranges and alignment counts |
| `official_monthly_completeness.csv` | corrected 11-period coverage for 330 province-years |
| `province_year_target_adjustments.csv`, `city_year_anchor_factors.csv` | v2 alignment audit |
| `official_period_v2_method_record.json` | authoritative change record |
| `v2_official_period_validation.json` | validation metrics after upstream retirement repair |
| `upstream_lifetime_repair_record.json` | 11 retired farms removed from 2024 validation |
| `pre2012_official.csv` | national annual targets 2005–2012 |

K is dimensionless. B is MWh per **reported province-period** (not per calendar
month); manuscript Table A1 displays B/1000 in GWh per reported province-period.
The January–February period comes from the cumulative-table February entry;
March–December use current-month values.

The earlier `03D2DF6BE426711A…` K,B table and the calendar-month B helper describe
the superseded 2026-12-27 intermediate release. They are not the current released
parameters. Use `city_share.official_periods` for the current reconstruction.
