"""Метрики класса воды по накопленным TP, FP, FN, TN."""
import torch

from .data import IGNORE_INDEX


def confusion(pred: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """pred – булева маска воды. Возвращает [TP, FP, FN, TN]."""
    valid = mask != IGNORE_INDEX
    p, t = pred[valid].bool(), mask[valid] == 1
    return torch.stack([(p & t).sum(), (p & ~t).sum(), (~p & t).sum(), (~p & ~t).sum()]).cpu()


def scores(cm: torch.Tensor) -> dict:
    """NaN означает, что метрика не определена (например, на снимке нет воды)."""
    tp, fp, fn, _ = (float(v) for v in cm)

    def ratio(a, b):
        return a / b if b else float("nan")

    return {"iou": ratio(tp, tp + fp + fn), "f1": ratio(2 * tp, 2 * tp + fp + fn),
            "precision": ratio(tp, tp + fp), "recall": ratio(tp, tp + fn)}
