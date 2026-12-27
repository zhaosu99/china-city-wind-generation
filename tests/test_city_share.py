import numpy as np
import pandas as pd
import pytest

from city_share.alignment import (
    adjusted_targets,
    align_province_year,
    months_from_period,
    rake_nonnegative_matrix,
)
from city_share.calibration import (
    add_provincial_affine,
    add_provincial_affine_capacity_b,
    compute_calibrated_monthly,
    fit_city_share_weights,
)


def test_city_share_preserves_every_province_month():
    monthly = pd.DataFrame({
        "city_id": ["a", "b", "a", "b"],
        "prov": ["p"] * 4,
        "year": [2023] * 4,
        "month": [1, 1, 2, 2],
        "Pbase_MWh": [100.0, 300.0, 200.0, 100.0],
    })
    out = compute_calibrated_monthly(monthly, {"a": 2.0, "b": 1.0})
    expected = monthly["Pbase_MWh"].to_numpy()
    assert np.allclose(out["generation_calibrated_MWh"].groupby(
        [out["year"], out["month"]]).sum().to_numpy(), [400.0, 300.0])
    # Month 1 a_bar = (100*2 + 300*1) / 400 = 1.25.
    assert np.allclose(out["a_bar"].to_numpy(), [1.25, 1.25, (200*2+100)/300, (200*2+100)/300])
    assert np.allclose(out["generation_calibrated_MWh"].to_numpy(),
                       expected * np.array([2/1.25, 1/1.25, 2/(500/300), 1/(500/300)]))
    assert out["generation_calibrated_MWh"].groupby(
        [out["year"], out["month"]]).sum().to_numpy().sum() == pytest.approx(expected.sum())


def test_provincial_affine_preserves_kx_plus_b():
    monthly = pd.DataFrame({
        "city_id": ["a", "b"], "prov": ["p", "p"],
        "year": [2023, 2023], "month": [1, 1], "gen_MWh": [80.0, 20.0],
    })
    out = add_provincial_affine(monthly, pd.DataFrame({"prov": ["p"], "K": [2.0], "B": [100.0]}))
    assert out["Pbase_MWh"].sum() == pytest.approx(300.0)  # 2*100 + 100
    assert out["Pbase_MWh"].iloc[0] / out["Pbase_MWh"].iloc[1] == pytest.approx(4.0)
    assert out["F_pm"].nunique() == 1


def test_capacity_b_baseline_uses_capacity_weights_and_conserves_total():
    monthly = pd.DataFrame({
        "city_id": ["a", "b"], "prov": ["p", "p"],
        "year": [2023, 2023], "month": [1, 1], "gen_MWh": [80.0, 20.0],
    })
    capacity = pd.DataFrame({
        "city_id": ["a", "b"], "year": [2023, 2023], "month": [1, 1],
        "cap_MW": [10.0, 30.0],
    })
    out = add_provincial_affine_capacity_b(monthly, pd.DataFrame({"prov": ["p"], "K": [2.0], "B": [100.0]}), capacity)
    # K*X = 200; B split 25/75 by capacity.
    assert np.allclose(out["Pbase_MWh"], [185.0, 115.0])
    assert out["Pbase_MWh"].sum() == pytest.approx(300.0)  # K*X_total + B
    assert out["Yhat_total_MWh"].iloc[0] == pytest.approx(300.0)


def test_raking_satisfies_anchored_rows_and_all_columns():
    base = np.array([[1., 2.], [3., 4.], [5., 6.]])
    anchors = np.array([0, 2])
    rows = np.array([2.0, 8.0])
    cols = np.array([12.0, 12.0])
    out, info = rake_nonnegative_matrix(base, anchors, rows, cols)
    assert info["converged"]
    assert np.all(out >= 0)
    assert np.allclose(out[anchors].sum(axis=1), rows)
    assert np.allclose(out.sum(axis=0), cols)


def test_raking_rejects_infeasible_anchor_sum():
    base = np.ones((2, 2))
    with pytest.raises(ValueError, match="exceeds"):
        rake_nonnegative_matrix(base, [0, 1], [4.0, 4.0], [3.0, 3.0])


def test_raking_without_anchors_is_pure_column_scaling():
    base = np.array([[1., 1.], [3., 1.]])
    out, info = rake_nonnegative_matrix(base, [], [], [8.0, 4.0])
    assert info["converged"] and np.allclose(out.sum(axis=0), [8.0, 4.0])
    assert np.allclose(out[0], [2.0, 2.0])


def test_adjust_targets_only_when_anchors_exceed_official():
    unchanged, info = adjusted_targets(np.array([10.0, 20.0]), 25.0, 5.0)
    assert not info["adjusted"] and np.allclose(unchanged, [10.0, 20.0])
    raised, info = adjusted_targets(np.array([10.0, 20.0]), 40.0, 5.0)
    assert info["adjusted"] and raised.sum() == pytest.approx(45.0)
    assert np.allclose(raised, [15.0, 30.0])


def test_align_province_year_exact_and_nonnegative():
    base = np.array([[1., 2.], [3., 4.], [5., 6.]])
    out, info = align_province_year(base, [0, 2], [2.0, 8.0], [12.0, 12.0])
    assert info["converged"] and not info["adjusted"]
    assert np.all(out >= 0)
    assert np.allclose(out.sum(axis=0), [12.0, 12.0])
    assert np.allclose(out[[0, 2]].sum(axis=1), [2.0, 8.0])


def test_period_labels():
    assert months_from_period("2021年1-2月") == (1, 2)
    assert months_from_period("2021年3月") == (3,)
    assert months_from_period("2014年2月") == (2,)
    with pytest.raises(ValueError):
        months_from_period("2021 annual")


def test_city_weight_fit_recovers_a_simple_relative_share():
    monthly = pd.DataFrame({
        "city_id": ["a", "b"], "prov": ["p", "p"],
        "year": [2023, 2023], "month": [1, 1],
        "Pbase_MWh": [60.0, 40.0],
    })
    obs = pd.DataFrame({"city_id": ["a", "b"], "prov": ["p", "p"],
                        "year": [2023, 2023], "official_MWh": [75.0, 25.0]})
    weights, diag = fit_city_share_weights(monthly, obs, lam=0.0)
    assert diag.iloc[0]["success"]
    w = weights.set_index("city_id")["a_c"]
    assert w["a"] / w["b"] == pytest.approx(2.0, rel=1e-4)
