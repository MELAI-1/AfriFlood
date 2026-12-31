"""Freeze -> new year -> one-shot blind test, end to end on synthetic data."""

import json
import shutil

import numpy as np
import pytest

from afriflood.datasets.byod import (
    build_basin,
    import_user_data,
    read_user_file,
    write_example,
)
from afriflood.service.blind import blind_test, freeze
from afriflood.service.model import train_basin
from afriflood.service.store import BasinStore, Settings

ID = "blindy"


@pytest.fixture(scope="module")
def frozen(tmp_path_factory):
    root = tmp_path_factory.mktemp("blind")
    ex = write_example(root / "ex.npz", n_days=3 * 365 + 1, size=20)  # 2023-2025
    raw = import_user_data(read_user_file(ex), ID, root / "raw")
    new = root / "new" / ID
    new.mkdir(parents=True)
    shutil.move(raw / "2025.npz", new / "2025.npz")  # the year nobody has seen
    s = Settings(
        data_dir=root / "data",
        cache_dir=root / "cache",
        model_dir=root / "models",
        summary_path=root / "none.json",
    )
    build_basin(raw, s.data_dir, ID)
    store = BasinStore(s)
    train_basin(store.get(ID), s.model_dir / ID, epochs=1, stride=8, log=lambda m: None)
    manifest = freeze(store, [ID], 2025)
    return root, store, manifest


def test_blind_test_scores_only_the_new_year_once(frozen) -> None:
    root, store, manifest = frozen
    m = manifest["basins"][ID]
    assert len(m["model_sha256"]) == 64 and m["data_end"].startswith("2024")
    out = root / "runs"
    args = (store, manifest, ID, root / "raw", root / "new", out)
    r = blind_test(*args, n_boot=20, log=lambda m: None)
    assert r["period"][0].startswith("2025") and r["period"][1].startswith("2025")
    assert r["future_blindness"]["passed"]
    assert json.loads((out / f"{ID}.json").read_text())["issue_days"] == r["issue_days"]
    with pytest.raises(FileExistsError):
        blind_test(*args, n_boot=20, log=lambda m: None)


def test_blind_test_refuses_a_changed_model(frozen, tmp_path) -> None:
    root, store, manifest = frozen
    bad = json.loads(json.dumps(manifest))
    bad["basins"][ID]["model_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="changed since the freeze"):
        blind_test(store, bad, ID, root / "raw", root / "new", tmp_path, n_boot=5)


def test_freeze_refuses_data_already_in_the_year(frozen) -> None:
    _, store, _ = frozen
    with pytest.raises(ValueError, match="already reach"):
        freeze(store, [ID], 2024)


def test_history_mismatch_is_caught(frozen, tmp_path) -> None:
    root, store, manifest = frozen
    other = tmp_path / "raw" / ID
    shutil.copytree(root / "raw" / ID, other)
    z = dict(np.load(other / "2024.npz"))
    z["rain"] = z["rain"] + 1.0  # a different extraction of the same years
    np.savez_compressed(other / "2024.npz", **z)
    with pytest.raises(ValueError, match="differs from the frozen data"):
        blind_test(store, manifest, ID, tmp_path / "raw", root / "new", tmp_path / "o")


def test_frozen_gradient_boosting_is_scored_beside_the_net(frozen, tmp_path) -> None:
    from afriflood.service.ablation import Tabular, TabularForecaster

    root, store, _ = frozen
    mdir = store.settings.model_dir / ID
    clim = np.zeros((12, 3, 20, 20), np.float32)
    k = 3
    tab = Tabular("gbdt", True).fit(
        np.zeros((10, 2)), np.zeros((10, k), bool), np.ones((10, k), bool)
    )
    TabularForecaster(tab, clim).save(mdir / "gbdt.joblib")
    manifest = freeze(store, [ID], 2025)
    assert len(manifest["basins"][ID]["gbdt_sha256"]) == 64
    args = (store, manifest, ID, root / "raw", root / "new")
    r = blind_test(*args, tmp_path / "a", n_boot=10, log=lambda m: None)
    assert r["gbdt"]["future_blindness"]["passed"]
    assert r["gbdt"]["issue_days"] == r["issue_days"]
    assert isinstance(r["net_vs_gbdt"], dict)
    bad = json.loads(json.dumps(manifest))
    bad["basins"][ID]["gbdt_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="gbdt.joblib changed"):
        blind_test(store, bad, ID, root / "raw", root / "new", tmp_path / "b")
    (mdir / "gbdt.joblib").unlink()
