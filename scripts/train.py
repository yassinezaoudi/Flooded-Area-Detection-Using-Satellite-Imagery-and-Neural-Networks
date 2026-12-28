"""Обучение модели. Лучшая эпоха выбирается по IoU на валидационной выборке."""
import argparse
import csv
import math
import time
from pathlib import Path

import _path  # noqa: F401
import torch
import yaml
from torch.utils.data import DataLoader
from tqdm import tqdm

from floodseg.data import CHANNELS, FloodDataset
from floodseg.engine import evaluate, pick_device, seed_everything
from floodseg.losses import segmentation_loss
from floodseg.models import build_model


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", help="папка запуска, по умолчанию runs/<модель>_<каналы>_seed<seed>")
    a = ap.parse_args()
    cfg = yaml.safe_load(Path(a.config).read_text(encoding="utf-8"))
    d, t = cfg["data"], cfg["train"]
    out = Path(a.out or f"runs/{cfg['model']['name']}_{d['sensor']}_seed{a.seed}")
    out.mkdir(parents=True, exist_ok=True)
    seed_everything(a.seed)
    device = pick_device()
    amp = device.type == "cuda"

    train_ds = FloodDataset(d["root"], "train", d["sensor"], d["norm"], augment=True)
    valid_ds = FloodDataset(d["root"], "valid", d["sensor"], d["norm"], stats=train_ds.stats)
    kw = dict(batch_size=t["batch_size"], num_workers=t["workers"], pin_memory=amp)
    # drop_last: BatchNorm не должен получать пакет из одного снимка
    train_dl = DataLoader(train_ds, shuffle=True, drop_last=len(train_ds) > t["batch_size"], **kw)
    valid_dl = DataLoader(valid_ds, **kw)

    model = build_model(cfg["model"], len(CHANNELS[d["sensor"]])).to(device)
    print(f"{cfg['model']['name']}: {sum(p.numel() for p in model.parameters()) / 1e6:.1f} млн параметров, {device}")
    opt = torch.optim.AdamW(model.parameters(), lr=t["lr"], weight_decay=t["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, t["epochs"])
    scaler = torch.amp.GradScaler("cuda", enabled=amp)

    best, best_epoch = -1.0, 0
    with open(out / "history.csv", "w", newline="") as f:
        log = csv.writer(f)
        log.writerow(["epoch", "train_loss", "iou", "f1", "precision", "recall", "seconds"])
        for epoch in range(1, t["epochs"] + 1):
            model.train()
            start, total = time.time(), 0.0
            for batch in tqdm(train_dl, desc=f"эпоха {epoch}", leave=False):
                with torch.autocast(device.type, enabled=amp):
                    logits = model(batch["image"].to(device, non_blocking=True))
                loss = segmentation_loss(logits, batch["mask"].to(device, non_blocking=True))
                opt.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
                total += loss.item()
            sched.step()
            m = evaluate(model, valid_dl, device)["overall"]
            loss = total / len(train_dl)
            log.writerow([epoch, f"{loss:.4f}", *(f"{m[k]:.4f}" for k in ("iou", "f1", "precision", "recall")), f"{time.time() - start:.1f}"])
            f.flush()
            print(f"эпоха {epoch}: loss {loss:.4f}, IoU {m['iou']:.4f}, F1 {m['f1']:.4f}")
            iou = -1.0 if math.isnan(m["iou"]) else m["iou"]
            if iou > best or epoch == 1:
                best, best_epoch = iou, epoch
                torch.save({"model": model.state_dict(), "config": cfg, "stats": train_ds.stats,
                            "epoch": epoch, "valid_iou": iou, "seed": a.seed}, out / "best.pt")
            elif epoch - best_epoch >= t["patience"]:
                print("Ранняя остановка")
                break
    print(f"Лучшая эпоха {best_epoch}, IoU {best:.4f}. Веса: {out / 'best.pt'}")


if __name__ == "__main__":
    main()
