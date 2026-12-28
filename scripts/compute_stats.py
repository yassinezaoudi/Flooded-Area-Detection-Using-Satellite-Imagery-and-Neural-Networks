"""Среднее и стандартное отклонение каналов по обучающей выборке."""
import argparse
import json
from pathlib import Path

import _path  # noqa: F401

from floodseg.data import CHANNELS, compute_stats


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", default="data/sen1floods11")
    ap.add_argument("--sensor", choices=CHANNELS, default="s1")
    a = ap.parse_args()
    stats = compute_stats(a.root, a.sensor)
    path = Path(a.root) / f"stats_{a.sensor}.json"
    path.write_text(json.dumps(stats, indent=2))
    for c, m, s in zip(stats["channels"], stats["mean"], stats["std"]):
        print(f"{c:>4}: среднее {m:9.4f}, отклонение {s:8.4f}")
    print("Сохранено:", path)


if __name__ == "__main__":
    main()
