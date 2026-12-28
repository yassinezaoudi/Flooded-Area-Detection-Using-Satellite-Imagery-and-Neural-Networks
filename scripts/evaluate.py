"""Оценка обученной модели на тестовой выборке и на данных Боливии."""
import argparse
import json
import math
from pathlib import Path

import _path  # noqa: F401
from torch.utils.data import DataLoader

from floodseg.data import SPLITS, FloodDataset
from floodseg.engine import evaluate, load_checkpoint, pick_device


def clean(x):
    """NaN -> null, чтобы файл оставался корректным JSON."""
    if isinstance(x, dict):
        return {k: clean(v) for k, v in x.items()}
    return None if isinstance(x, float) and math.isnan(x) else x


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--splits", nargs="+", choices=SPLITS, default=["test", "bolivia"])
    ap.add_argument("--root", help="папка с данными, если отличается от указанной при обучении")
    ap.add_argument("--out", help="по умолчанию results/<имя запуска>.json")
    a = ap.parse_args()
    device = pick_device()
    model, ckpt = load_checkpoint(a.checkpoint, device)
    cfg, d = ckpt["config"], ckpt["config"]["data"]
    result = {"model": cfg["model"]["name"], "sensor": d["sensor"], "norm": d["norm"], "seed": ckpt["seed"], "splits": {}}
    for split in a.splits:
        ds = FloodDataset(a.root or d["root"], split, d["sensor"], d["norm"], stats=ckpt["stats"])
        r = evaluate(model, DataLoader(ds, batch_size=cfg["train"]["batch_size"]), device)
        result["splits"][split] = r
        print(split, {k: round(v, 4) for k, v in r["overall"].items()})
    out = Path(a.out or f"results/{Path(a.checkpoint).parent.name}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(clean(result), indent=2, ensure_ascii=False), encoding="utf-8")
    print("Сохранено:", out)


if __name__ == "__main__":
    main()
