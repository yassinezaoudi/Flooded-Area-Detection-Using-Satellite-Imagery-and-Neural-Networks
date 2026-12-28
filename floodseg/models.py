"""U-Net и Vision Transformer для бинарной сегментации воды. Выход: логиты (B, 1, H, W)."""
from __future__ import annotations

import torch
from torch import nn
from torchvision.models import ViT_B_16_Weights
from torchvision.models.vision_transformer import VisionTransformer, interpolate_embeddings


def conv_block(c_in: int, c_out: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True),
        nn.Conv2d(c_out, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True),
    )


class UNet(nn.Module):
    """U-Net с четырьмя уровнями уменьшения разрешения (дополнены BatchNorm и паддинг)."""

    def __init__(self, in_channels: int, base: int = 64):
        super().__init__()
        w = [base * 2**i for i in range(5)]
        self.down = nn.ModuleList(conv_block(a, b) for a, b in zip([in_channels] + w[:-1], w))
        self.pool = nn.MaxPool2d(2)
        self.up = nn.ModuleList(nn.ConvTranspose2d(w[i], w[i - 1], 2, stride=2) for i in range(4, 0, -1))
        self.dec = nn.ModuleList(conv_block(w[i], w[i - 1]) for i in range(4, 0, -1))
        self.head = nn.Conv2d(base, 1, 1)

    def forward(self, x):
        skips = []
        for i, block in enumerate(self.down):
            x = block(x if i == 0 else self.pool(x))
            skips.append(x)
        skips.pop()
        for up, dec in zip(self.up, self.dec):
            x = dec(torch.cat([up(x), skips.pop()], 1))
        return self.head(x)


class ViTSegmenter(nn.Module):
    """Кодировщик ViT и свёрточный декодер, восстанавливающий исходное разрешение."""

    SIZES = {
        "base": dict(patch_size=16, num_layers=12, num_heads=12, hidden_dim=768, mlp_dim=3072),  # ViT-B/16
        "tiny": dict(patch_size=16, num_layers=2, num_heads=2, hidden_dim=64, mlp_dim=128),  # для тестов
    }

    def __init__(self, in_channels: int, image_size: int = 512, size: str = "base", pretrained: bool = True, dropout: float = 0.0):
        super().__init__()
        cfg = self.SIZES[size]
        self.grid = image_size // cfg["patch_size"]
        self.vit = VisionTransformer(image_size=image_size, dropout=dropout, **cfg)
        dim = cfg["hidden_dim"]
        if pretrained:
            if size != "base":
                raise ValueError("Предобученные веса доступны только для size: base")
            state = ViT_B_16_Weights.IMAGENET1K_V1.get_state_dict(progress=True, check_hash=True)
            self.vit.load_state_dict(interpolate_embeddings(image_size, cfg["patch_size"], state))
        self.vit.heads = nn.Identity()
        if in_channels != 3:
            self._replace_input(in_channels, pretrained)
        widths = [dim, 256, 128, 64, 32] if size == "base" else [dim, 32, 32, 16, 16]
        self.decoder = nn.Sequential(*(
            nn.Sequential(nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False), conv_block(a, b))
            for a, b in zip(widths[:-1], widths[1:])
        ))
        self.head = nn.Conv2d(widths[-1], 1, 1)

    def _replace_input(self, in_channels: int, pretrained: bool):
        old = self.vit.conv_proj
        new = nn.Conv2d(in_channels, old.out_channels, old.kernel_size, old.stride)
        if pretrained:  # средние веса RGB, масштаб сохраняет амплитуду активаций
            with torch.no_grad():
                new.weight.copy_(old.weight.mean(1, keepdim=True).repeat(1, in_channels, 1, 1) * 3 / in_channels)
                new.bias.copy_(old.bias)
        self.vit.conv_proj = new

    def forward(self, x):
        tokens = self.vit._process_input(x)
        cls = self.vit.class_token.expand(len(x), -1, -1)
        tokens = self.vit.encoder(torch.cat([cls, tokens], 1))[:, 1:]
        return self.head(self.decoder(tokens.transpose(1, 2).reshape(len(x), -1, self.grid, self.grid)))


def build_model(cfg: dict, in_channels: int, load_pretrained: bool = True) -> nn.Module:
    cfg = dict(cfg)
    name = cfg.pop("name")
    if name == "unet":
        return UNet(in_channels, **cfg)
    if name == "vit":
        cfg["pretrained"] = cfg.get("pretrained", True) and load_pretrained
        return ViTSegmenter(in_channels, **cfg)
    raise ValueError(f"Неизвестная модель {name!r}")
