from pathlib import Path

from figures.release_layout import city_id_from_nc, city_nc_files


def test_flat_layout_is_preferred(tmp_path):
    series = tmp_path / "generation_calibrated"
    series.mkdir()
    for cid in ["hebei__chengde", "anhui__anqing"]:
        (series / f"{cid}.nc").write_bytes(b"x")
    # A stale nested copy must not duplicate rows when flat files exist.
    nested = series / "legacy__city" / "full_year" / "gen.nc"
    nested.parent.mkdir(parents=True)
    nested.write_bytes(b"x")
    paths = city_nc_files(series)
    assert [p.name for p in paths] == ["anhui__anqing.nc", "hebei__chengde.nc"]
    assert [city_id_from_nc(p) for p in paths] == ["anhui__anqing", "hebei__chengde"]


def test_legacy_nested_layout_still_supported(tmp_path):
    nested = tmp_path / "hebei__chengde" / "full_year" / "gen.nc"
    nested.parent.mkdir(parents=True)
    nested.write_bytes(b"x")
    assert city_nc_files(tmp_path) == [nested]
    assert city_id_from_nc(nested) == "hebei__chengde"
