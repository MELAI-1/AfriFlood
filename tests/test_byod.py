"""Bring-your-own-data: user file -> raw layout -> cube -> served basin."""

import numpy as np
import pytest

from afriflood.cli import main
from afriflood.datasets.byod import (
    ImportFormatError,
    build_basin,
    import_user_data,
    read_user_file,
    write_example,
)
from afriflood.service.store import BasinStore, Settings


@pytest.fixture(scope="module")
def example(tmp_path_factory):
    return write_example(tmp_path_factory.mktemp("ex") / "ex.npz", n_days=120, size=16)


def test_import_round_trip_keeps_labels_and_orientation(example, tmp_path) -> None:
    data = read_user_file(example)
    # south-up input must come out north-up
    flipped = dict(
        data,
        lat=data["lat"][::-1],
        rain=data["rain"][:, ::-1],
        elevation=data["elevation"][::-1],
        built_up=data["built_up"][::-1],
        water_s1=data["water_s1"][:, ::-1],
        observed_s1=data["observed_s1"][:, ::-1],
    )
    a = import_user_data(data, "a", tmp_path / "raw")
    b = import_user_data(flipped, "b", tmp_path / "raw")
    for y in ("2023",):
        za, zb = np.load(a / f"{y}.npz"), np.load(b / f"{y}.npz")
        assert np.array_equal(za["rain"], zb["rain"], equal_nan=True)
        assert np.array_equal(za["s1_water"], zb["s1_water"])
    assert build_basin(a, tmp_path / "cubes", "a") == ["s1"]
    s = Settings(
        data_dir=tmp_path / "cubes",
        cache_dir=tmp_path / "cache",
        model_dir=tmp_path / "m",
        summary_path=tmp_path / "none.json",
    )
    d = BasinStore(s).describe("a", load=True)
    assert d["tier"] == "user" and d["sensors"] == ["s1"]
    assert d["grid"]["north"] > d["grid"]["south"]


def test_unobserved_is_never_dry(example, tmp_path) -> None:
    data = read_user_file(example)
    data["observed_s1"] = np.zeros_like(data["observed_s1"])
    data["water_s1"] = np.ones_like(data["water_s1"])  # water where nothing was seen
    raw = import_user_data(data, "c", tmp_path / "raw")
    z = np.load(raw / "2023.npz")
    assert z["s1_water"].max() == 0 and z["s1_obs"].max() == 0


@pytest.mark.parametrize(
    "change, msg",
    [
        (lambda d: d.pop("elevation"), "missing variables"),
        (lambda d: d.pop("water_s1"), "label source"),
        (lambda d: d.update(lon=d["lon"][::-1]), "lon must increase"),
        (lambda d: d.update(time=d["time"][:-1]), "lengths differ"),
    ],
)
def test_bad_inputs_get_clear_errors(example, tmp_path, change, msg) -> None:
    data = read_user_file(example)
    change(data)
    with pytest.raises(ImportFormatError, match=msg):
        import_user_data(data, "bad", tmp_path / "raw")


def test_cli_import(example, tmp_path, capsys) -> None:
    common = [
        "--data",
        str(tmp_path / "d"),
        "--cache",
        str(tmp_path / "c"),
        "--models",
        str(tmp_path / "m"),
    ]
    assert (
        main(
            [
                "import",
                "--basin",
                "mine",
                "--file",
                str(example),
                "--raw",
                str(tmp_path / "raw"),
                *common,
            ]
        )
        == 0
    )
    assert "ready in the web app" in capsys.readouterr().out
    assert (tmp_path / "c" / "mine" / "meta.json").exists()
