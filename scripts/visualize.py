"""Рисунки: снимок, истинная маска, предсказание и карта ошибок."""
import argparse
from pathlib import Path

import _path  # noqa: F401
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

from floodseg.data import IGNORE_INDEX, SPLITS, load_image, load_mask, normalize, split_ids
from floodseg.engine import load_checkpoint, pick_device

COLORS = ["#EDEDED", "#2B6CB0", "#E07B00", "#C53030", "#8A8A8A"]
NAMES = ["не вода", "вода (верно)", "ложное срабатывание", "пропуск", "нет данных"]


def preview(root, chip_id, sensor):
    if sensor == "s1":
        x = load_image(root, chip_id, "s1")[0]  # VV
        kw = {"cmap": "gray"}
    else:
        x = load_image(root, chip_id, "s2")[[3, 2, 1]].transpose(1, 2, 0)  # B4, B3, B2
        kw = {}
    lo, hi = np.nanpercentile(x, (2, 98)) if np.isfinite(x).any() else (0, 1)
    return np.clip(np.nan_to_num((x - lo) / max(hi - lo, 1e-6)), 0, 1), kw


def error_map(pred, mask):
    e = np.zeros(mask.shape, int)
    e[pred & (mask == 1)] = 1
    e[pred & (mask == 0)] = 2
    e[~pred & (mask == 1)] = 3
    e[mask == IGNORE_INDEX] = 4
    return e


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--split", choices=SPLITS, default="test")
    ap.add_argument("--root")
    ap.add_argument("--count", type=int, default=8)
    ap.add_argument("--out", default="results/figures")
    a = ap.parse_args()
    device = pick_device()
    model, ckpt = load_checkpoint(a.checkpoint, device)
    d = ckpt["config"]["data"]
    root, out = a.root or d["root"], Path(a.out) / Path(a.checkpoint).parent.name
    out.mkdir(parents=True, exist_ok=True)
    cmap = ListedColormap(COLORS)
    for chip_id in split_ids(root, a.split)[: a.count]:
        x = normalize(load_image(root, chip_id, d["sensor"]), d["norm"], ckpt["stats"])
        with torch.no_grad():
            pred = (torch.sigmoid(model(torch.from_numpy(x)[None].to(device)))[0, 0] > 0.5).cpu().numpy()
        mask = load_mask(root, chip_id)
        img, kw = preview(root, chip_id, d["sensor"])
        truth = np.where(mask == IGNORE_INDEX, 4, mask)
        fig, ax = plt.subplots(1, 4, figsize=(16, 4.6))
        ax[0].imshow(img, **kw)
        for axis, data in zip(ax[1:], (truth, pred.astype(int), error_map(pred, mask))):
            axis.imshow(data, cmap=cmap, vmin=0, vmax=4, interpolation="nearest")
        for axis, title in zip(ax, (chip_id, "Разметка", "Предсказание", "Ошибки")):
            axis.set_title(title)
            axis.axis("off")
        fig.legend(handles=[Patch(color=c, label=n) for c, n in zip(COLORS, NAMES)], loc="lower center", ncol=5, frameon=False)
        fig.savefig(out / f"{chip_id}.png", dpi=130, bbox_inches="tight")
        plt.close(fig)
    print("Рисунки:", out)


if __name__ == "__main__":
    main()
