import sys
from pathlib import Path

import numpy as np
import pytest
import rasterio

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def write(path, a):
    path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(path, "w", driver="GTiff", height=a.shape[1], width=a.shape[2], count=a.shape[0], dtype=a.dtype) as f:
        f.write(a)


@pytest.fixture(scope="session")
def root(tmp_path_factory):
    """Синтетический набор в формате Sen1Floods11: вода тёмная на Sentinel-1."""
    base, rng = tmp_path_factory.mktemp("s1f11"), np.random.default_rng(0)
    plan = {"train": ["Ghana_1", "India_2", "USA_3", "Spain_4"], "valid": ["Ghana_5", "India_6"],
            "test": ["Ghana_7", "Sri-Lanka_8"], "bolivia": ["Bolivia_9"]}
    (base / "splits").mkdir()
    for split, ids in plan.items():
        (base / "splits" / f"flood_{split}_data.csv").write_text("".join(f"{i}_S1Hand.tif,{i}_LabelHand.tif\n" for i in ids))
        for i in ids:
            water = np.zeros((64, 64), bool)
            r = int(rng.integers(5, 35))
            water[r:r + 20] = True
            s1 = np.where(water, -22.0, -9.0) + rng.normal(0, 1, (2, 64, 64))
            s1[:, 0, 0] = np.nan
            s2 = np.where(water, 300, 2500) + rng.integers(0, 100, (13, 64, 64))
            label = water.astype(np.int16)
            label[-4:] = -1
            write(base / "S1Hand" / f"{i}_S1Hand.tif", s1.astype(np.float32))
            write(base / "S2Hand" / f"{i}_S2Hand.tif", s2.astype(np.int16))
            write(base / "LabelHand" / f"{i}_LabelHand.tif", label[None])
    return base
