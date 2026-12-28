"""Сводная таблица моделей: среднее ± отклонение по запускам с разными seed."""
import argparse
import json
from pathlib import Path

import pandas as pd


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results", default="results")
    a = ap.parse_args()
    rows = []
    for path in sorted(Path(a.results).glob("*.json")):
        r = json.loads(path.read_text(encoding="utf-8"))
        rows += [dict(model=r["model"], sensor=r["sensor"], norm=r["norm"], split=s, **v["overall"]) for s, v in r["splits"].items()]
    if not rows:
        raise SystemExit("Нет файлов с результатами. Сначала выполните scripts/evaluate.py")
    df = pd.DataFrame(rows)
    metrics = ["iou", "f1", "precision", "recall"]
    df[metrics] = df[metrics].astype(float)
    print("| Выборка | Каналы | Нормализация | Модель | Запусков | IoU | F1 | Precision | Recall |")
    print("|---|---|---|---|---|---|---|---|---|")
    for (split, sensor, norm, model), g in df.groupby(["split", "sensor", "norm", "model"]):
        cells = [f"{g[m].mean():.3f}" + (f" ± {g[m].std():.3f}" if len(g) > 1 else "") for m in metrics]
        print("|", " | ".join([split, sensor, norm, model, str(len(g)), *cells]), "|")


if __name__ == "__main__":
    main()
