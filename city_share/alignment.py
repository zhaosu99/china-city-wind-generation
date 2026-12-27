"""Non-negative alignment to official province-period and city-year totals."""

from __future__ import annotations

import re
from typing import Any

import numpy as np


def months_from_period(label: str) -> tuple[int, ...]:
    """Return calendar months covered by an official period label.

    Handles labels such as ``2021年3月`` and the jointly reported
    ``2021年1-2月``.  January and February can also be separate periods.
    """
    if "1-2月" in label:
        return (1, 2)
    m = re.search(r"(\d+)月$", str(label).strip())
    if not m:
        raise ValueError(f"Unrecognised official period label: {label!r}")
    month = int(m.group(1))
    if not 1 <= month <= 12:
        raise ValueError(f"Month out of range in period label: {label!r}")
    return (month,)


def adjusted_targets(
    official_period_totals: np.ndarray,
    anchor_annual_sum: float,
    non_anchor_annual_total: float,
    *,
    tol: float = 1e-8,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Raise a province-year target only when anchors exceed its official total.

    The fallback target is the sum of anchored official city annual values and
    the calibrated annual total of the other cities.  Its period shares are
    the official period shares.  When the official total is already sufficient
    the official period totals are returned unchanged.
    """
    y = np.asarray(official_period_totals, dtype=float)
    if y.ndim != 1 or len(y) == 0 or not np.isfinite(y).all() or (y < 0).any():
        raise ValueError("official_period_totals must be a finite non-negative vector")
    total = float(y.sum())
    anchor = float(anchor_annual_sum)
    other = float(non_anchor_annual_total)
    if anchor < 0 or other < 0:
        raise ValueError("Annual totals must be non-negative")
    if anchor <= total + tol * max(1.0, total):
        return y.copy(), {"adjusted": False, "official_total": total,
                          "adjusted_total": total, "factor": 1.0}
    if total <= 0:
        raise ValueError("Cannot rescale an all-zero official period vector")
    adjusted_total = max(anchor + other, total)
    factor = adjusted_total / total
    return y * factor, {"adjusted": True, "official_total": total,
                        "adjusted_total": adjusted_total, "factor": factor}


def rake_nonnegative_matrix(
    base: np.ndarray,
    anchor_idx: np.ndarray | list[int],
    anchor_totals: np.ndarray | list[float],
    column_totals: np.ndarray | list[float],
    *,
    max_iter: int = 20000,
    tol: float = 1e-11,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Rake a non-negative city x period matrix to row and column margins.

    Only rows listed in ``anchor_idx`` have specified totals.  Other rows are
    free to absorb the remaining column totals.  The algorithm scales anchored
    rows and then all columns repeatedly (iterative proportional fitting).
    It raises ``ValueError`` if the margins are infeasible and ``RuntimeError``
    if it does not converge.
    """
    T = np.array(base, dtype=float, copy=True)
    if T.ndim != 2 or not np.isfinite(T).all() or (T < 0).any():
        raise ValueError("base must be a finite non-negative matrix")
    cols = np.asarray(column_totals, dtype=float)
    anchors = np.asarray(anchor_idx, dtype=int)
    rows = np.asarray(anchor_totals, dtype=float)
    if T.shape[1] != len(cols) or len(anchors) != len(rows):
        raise ValueError("Margin dimensions do not match base")
    if cols.ndim != 1 or (cols < 0).any() or not np.isfinite(cols).all():
        raise ValueError("column_totals must be finite and non-negative")
    if (rows <= 0).any():
        raise ValueError("Anchor totals must be strictly positive")
    if len(set(anchors.tolist())) != len(anchors) or (anchors < 0).any() or (anchors >= T.shape[0]).any():
        raise ValueError("anchor_idx contains invalid or duplicate row indices")
    if (T.sum(axis=0) <= 0).any():
        raise ValueError("Every base column must have a positive total")
    if rows.sum() > cols.sum() + tol * max(1.0, cols.sum()):
        raise ValueError("Sum of anchor annual totals exceeds column totals")
    if len(anchors) == 0 and (cols.sum() <= 0 or not np.isfinite(cols).all()):
        raise ValueError("column totals must be positive")

    for it in range(1, max_iter + 1):
        if len(anchors):
            rs = T[anchors].sum(axis=1)
            if np.any(rs <= 0):
                raise RuntimeError("Anchor row became zero during raking")
            T[anchors] *= (rows / rs)[:, None]
        cs = T.sum(axis=0)
        if np.any((cs <= 0) & (cols > 0)):
            raise RuntimeError("Free column became zero during raking")
        nz = cs > 0
        T[:, nz] *= (cols[nz] / cs[nz])[None, :]
        row_err = float(np.max(np.abs(T[anchors].sum(axis=1) / rows - 1.0))) if len(anchors) else 0.0
        normaliser = np.where(cols > 0, cols, 1.0)
        col_err = float(np.max(np.abs(T.sum(axis=0) - cols) / normaliser))
        if max(row_err, col_err) < tol:
            return T, {"converged": True, "iterations": it,
                       "max_row_rel_error": row_err, "max_col_rel_error": col_err}
    raise RuntimeError(
        f"Raking did not converge after {max_iter} iterations "
        f"(row error {row_err:.3g}, column error {col_err:.3g})"
    )


def align_province_year(
    base: np.ndarray,
    anchor_idx: np.ndarray | list[int],
    anchor_totals: np.ndarray | list[float],
    official_period_totals: np.ndarray | list[float],
    *,
    max_iter: int = 20000,
    tol: float = 1e-11,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Align one province-year matrix, applying the documented upward fallback.

    ``base`` has rows = cities and columns = official reporting periods.  The
    non-anchor annual total is the sum of all unconstrained base rows.  When
    anchors exceed the official total the target is raised to anchors plus
    that calibrated non-anchor total before raking.
    """
    B = np.asarray(base, dtype=float)
    anchors = np.asarray(anchor_idx, dtype=int)
    rows = np.asarray(anchor_totals, dtype=float)
    y = np.asarray(official_period_totals, dtype=float)
    anchor_sum = float(rows.sum())
    other_total = float(B.sum() - B[anchors].sum()) if len(anchors) else float(B.sum())
    target, info = adjusted_targets(y, anchor_sum, other_total, tol=tol)
    T, rake_info = rake_nonnegative_matrix(
        B, anchors, rows, target, max_iter=max_iter, tol=tol
    )
    info.update(rake_info)
    return T, info
