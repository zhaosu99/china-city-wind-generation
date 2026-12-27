"""City-share generation calibration and official-statistics alignment."""

from .calibration import (
    add_provincial_affine,
    add_provincial_affine_capacity_b,
    compute_calibrated_monthly,
    fit_city_share_weights,
)
from .alignment import (
    adjusted_targets,
    align_province_year,
    months_from_period,
    rake_nonnegative_matrix,
)
from .official_periods import (
    add_provincial_affine_capacity_b_period,
    compute_calibrated_period,
    fit_affine_kb_periods,
    reported_period_table,
)

__all__ = [
    "add_provincial_affine",
    "add_provincial_affine_capacity_b",
    "adjusted_targets",
    "align_province_year",
    "compute_calibrated_monthly",
    "fit_city_share_weights",
    "months_from_period",
    "rake_nonnegative_matrix",
    "add_provincial_affine_capacity_b_period",
    "compute_calibrated_period",
    "fit_affine_kb_periods",
    "reported_period_table",
]
