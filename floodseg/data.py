"""Чтение, нормализация и аугментация данных Sen1Floods11."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import rasterio
import torch
from torch.utils.data import Dataset

IGNORE_INDEX = 255  # пиксели без достоверной разметки (в исходной маске -1)
SPLITS = ("train", "valid", "test", "bolivia")
S1_CHANNELS = ("VV", "VH")
S2_CHANNELS = ("B1", "B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B9", "B10", "B11", "B12")
CHANNELS = {"s1": S1_CHANNELS, "s2": S2_CHANNELS, "s1s2": S1_CHANNELS + S2_CHANNELS}


def read_tif(path: Path) -> np.ndarray:
    with rasterio.open(path) as src:
        return src.read()


def split_ids(root: Path, split: str) -> list[str]:
    """Идентификаторы фрагментов выборки, например ``Spain_7370579``."""
    if split not in SPLITS:
        raise ValueError(f"Неизвестная выборка {split!r}, допустимы: {SPLITS}")
    path = Path(root) / "splits" / f"flood_{split}_data.csv"
    if not path.exists():
        raise FileNotFoundError(f"Нет файла {path}. Сначала выполните scripts/download_data.sh")
    with open(path, newline="") as f:
        return [Path(row[0]).name.rsplit("_", 1)[0] for row in csv.reader(f) if row]


def country(chip_id: str) -> str:
    return chip_id.rsplit("_", 1)[0]


def load_image(root: Path, chip_id: str, sensor: str) -> np.ndarray:
    """Снимок (C, H, W). Отсутствующие значения остаются NaN."""
    parts = []
    if sensor in ("s1", "s1s2"):
        s1 = read_tif(Path(root) / "S1Hand" / f"{chip_id}_S1Hand.tif").astype(np.float32)
        s1[~np.isfinite(s1)] = np.nan
        parts.append(np.clip(s1, -50.0, 1.0))  # диапазон в дБ, как в примере авторов набора
    if sensor in ("s2", "s1s2"):
        parts.append(read_tif(Path(root) / "S2Hand" / f"{chip_id}_S2Hand.tif").astype(np.float32) / 10_000.0)
    if not parts:
        raise ValueError(f"Неизвестный набор каналов {sensor!r}, допустимы: {tuple(CHANNELS)}")
    return np.concatenate(parts)


def load_mask(root: Path, chip_id: str) -> np.ndarray:
    """Маска (H, W): 0 – не вода, 1 – вода, 255 – нет данных."""
    raw = read_tif(Path(root) / "LabelHand" / f"{chip_id}_LabelHand.tif")[0]
    mask = np.full(raw.shape, IGNORE_INDEX, dtype=np.int64)
    mask[raw == 0] = 0
    mask[raw == 1] = 1
    return mask


def compute_stats(root: Path, sensor: str, ids: list[str] | None = None) -> dict:
    """Среднее и отклонение каналов. По умолчанию – только по обучающей выборке."""
    ids = split_ids(root, "train") if ids is None else ids
    n = total = total_sq = 0.0
    for chip_id in ids:
        x = load_image(root, chip_id, sensor).reshape(len(CHANNELS[sensor]), -1).astype(np.float64)
        n = n + np.isfinite(x).sum(1)
        total = total + np.nansum(x, 1)
        total_sq = total_sq + np.nansum(x**2, 1)
    mean = total / n
    std = np.sqrt(np.maximum(total_sq / n - mean**2, 1e-12))
    return {"sensor": sensor, "channels": list(CHANNELS[sensor]), "mean": mean.tolist(), "std": std.tolist(), "chips": len(ids)}


def cached_stats(root: Path, sensor: str) -> dict:
    path = Path(root) / f"stats_{sensor}.json"
    if path.exists():
        return json.loads(path.read_text())
    stats = compute_stats(root, sensor)
    path.write_text(json.dumps(stats, indent=2))
    return stats


def normalize(image: np.ndarray, mode: str, stats: dict | None = None) -> np.ndarray:
    """Стандартизация каналов: ``global`` – по обучающей выборке, ``per_chip`` – по самому снимку."""
    if mode == "global":
        mean = np.asarray(stats["mean"], np.float32)[:, None, None]
        std = np.asarray(stats["std"], np.float32)[:, None, None]
    elif mode == "per_chip":
        filled = np.where(np.isfinite(image).any((1, 2), keepdims=True), image, 0.0)
        mean = np.nanmean(filled, (1, 2), keepdims=True)
        std = np.nanstd(filled, (1, 2), keepdims=True)
    else:
        raise ValueError(f"Неизвестный способ нормализации {mode!r}")
    # NaN заменяется нулём, то есть средним значением канала
    return np.nan_to_num((image - mean) / np.maximum(std, 1e-6), nan=0.0).astype(np.float32)


class FloodDataset(Dataset):
    def __init__(self, root, split, sensor="s1", norm="global", stats=None, augment=False):
        self.root, self.sensor, self.norm, self.augment = Path(root), sensor, norm, augment
        self.ids = split_ids(self.root, split)
        self.stats = stats if stats is not None or norm != "global" else cached_stats(self.root, sensor)

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        chip_id = self.ids[i]
        x = torch.from_numpy(normalize(load_image(self.root, chip_id, self.sensor), self.norm, self.stats))
        y = torch.from_numpy(load_mask(self.root, chip_id))
        if self.augment:  # отражения и повороты на 90° применяются одинаково к снимку и маске
            if torch.rand(1) < 0.5:
                x, y = x.flip(-1), y.flip(-1)
            k = int(torch.randint(4, (1,)))
            x, y = torch.rot90(x, k, (-2, -1)), torch.rot90(y, k, (-2, -1))
        return {"image": x.contiguous(), "mask": y.contiguous(), "id": chip_id}
