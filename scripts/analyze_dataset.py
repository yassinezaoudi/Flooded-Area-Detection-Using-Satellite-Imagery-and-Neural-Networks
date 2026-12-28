"""Анализ набора: число фрагментов, доля воды, пропуски, пересечение выборок."""
import argparse
from pathlib import Path

import _path  # noqa: F401
import pandas as pd

from floodseg.data import IGNORE_INDEX, SPLITS, country, load_mask, split_ids


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", default="data/sen1floods11")
    ap.add_argument("--out", default="results/dataset_summary.csv")
    a = ap.parse_args()
    rows = []
    for split in SPLITS:
        for chip_id in split_ids(a.root, split):
            m = load_mask(a.root, chip_id)
            rows.append(dict(split=split, country=country(chip_id), id=chip_id,
                             water=int((m == 1).sum()), valid=int((m != IGNORE_INDEX).sum()), total=m.size))
    df = pd.DataFrame(rows)
    dup = df[df.id.duplicated()].id.tolist()
    print("Фрагменты, попавшие в несколько выборок:", dup or "нет")

    def table(key):
        g = df.groupby(key, sort=False).agg(chips=("id", "size"), water=("water", "sum"), valid=("valid", "sum"), total=("total", "sum"))
        g["water_pct"] = (100 * g.water / g.valid.clip(lower=1)).round(2)
        g["nodata_pct"] = (100 * (1 - g.valid / g.total)).round(2)
        return g[["chips", "water_pct", "nodata_pct"]]

    print("\nПо выборкам\n", table("split"), "\n\nПо странам\n", table("country"), sep="")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(a.out, index=False)
    print("\nСохранено:", a.out)


if __name__ == "__main__":
    main()
