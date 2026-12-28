"""Общие функции обучения и оценки."""
from __future__ import annotations

import random
from collections import defaultdict

import numpy as np
import torch

from .data import CHANNELS, country
from .metrics import confusion, scores
from .models import build_model


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def pick_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


@torch.no_grad()
def evaluate(model, loader, device, threshold: float = 0.5) -> dict:
    model.eval()
    by_country = defaultdict(lambda: torch.zeros(4, dtype=torch.long))
    for batch in loader:
        with torch.autocast(device.type, enabled=device.type == "cuda"):
            logits = model(batch["image"].to(device))
        pred = (torch.sigmoid(logits.float()) > threshold).squeeze(1).cpu()
        for p, m, chip_id in zip(pred, batch["mask"], batch["id"]):
            by_country[country(chip_id)] += confusion(p, m)
    return {"overall": scores(sum(by_country.values())), "by_country": {k: scores(v) for k, v in sorted(by_country.items())}}


def load_checkpoint(path, device):
    ckpt = torch.load(path, map_location=device, weights_only=True)
    cfg = ckpt["config"]
    model = build_model(cfg["model"], len(CHANNELS[cfg["data"]["sensor"]]), load_pretrained=False)
    model.load_state_dict(ckpt["model"])
    return model.to(device).eval(), ckpt
