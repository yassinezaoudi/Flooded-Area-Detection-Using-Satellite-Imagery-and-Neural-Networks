"""Перекрёстная энтропия + Dice с исключением пикселей без разметки."""
import torch
import torch.nn.functional as F

from .data import IGNORE_INDEX


def segmentation_loss(logits: torch.Tensor, mask: torch.Tensor, eps: float = 1.0) -> torch.Tensor:
    logits = logits.squeeze(1).float()
    valid = (mask != IGNORE_INDEX).float()
    target = (mask == 1).float()
    bce = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
    bce = (bce * valid).sum() / valid.sum().clamp(min=1)
    p = torch.sigmoid(logits) * valid
    dice = 1 - (2 * (p * target).sum() + eps) / (p.sum() + target.sum() + eps)
    return bce + dice
