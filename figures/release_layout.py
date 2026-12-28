"""Locate city NetCDF files in the current flat release (and legacy trees).

The v5.8 release stores one file per city directly inside each series:

    <series>/<city_id>.nc

Older working archives used ``<series>/<city_id>/full_year/gen.nc``.  Current
readers prefer the flat layout, but retain the legacy fallback so previously
downloaded archives remain readable.
"""
from __future__ import annotations

from pathlib import Path


def city_nc_files(city_root: str | Path) -> list[Path]:
    """Return sorted city NetCDF paths, preferring the flat release layout."""
    root = Path(city_root)
    if not root.exists():
        raise FileNotFoundError(f"city_root does not exist: {root}")
    flat = sorted(p for p in root.glob("*.nc") if p.is_file() and "__" in p.stem)
    if flat:
        return flat
    legacy = sorted(root.glob("*__*/full_year/gen.nc"))
    if legacy:
        return legacy
    raise FileNotFoundError(f"No city-level NetCDF files found under: {root}")


def city_id_from_nc(nc_path: str | Path) -> str:
    """Recover ``province__city`` from flat or legacy city-file path."""
    p = Path(nc_path)
    return p.stem if p.name != "gen.nc" else p.parents[1].name
