import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from floodseg.data import CHANNELS, IGNORE_INDEX, FloodDataset, compute_stats, country, load_mask
from floodseg.losses import segmentation_loss
from floodseg.metrics import confusion, scores
from floodseg.models import UNet, ViTSegmenter

REPO = Path(__file__).resolve().parents[1]


def test_country():
    assert country("Sri-Lanka_8") == "Sri-Lanka"


def test_mask_values(root):
    m = load_mask(root, "Ghana_1")
    assert set(np.unique(m)) == {0, 1, IGNORE_INDEX}
    assert (m[-4:] == IGNORE_INDEX).all()


@pytest.mark.parametrize("sensor", list(CHANNELS))
@pytest.mark.parametrize("norm", ["global", "per_chip"])
def test_dataset(root, sensor, norm):
    item = FloodDataset(root, "train", sensor, norm, augment=True)[0]
    assert item["image"].shape == (len(CHANNELS[sensor]), 64, 64)
    assert item["mask"].shape == (64, 64)
    assert torch.isfinite(item["image"]).all()


def test_stats_use_train_only(root):
    ds = FloodDataset(root, "train", "s1")
    x = torch.cat([ds[i]["image"].flatten(1) for i in range(len(ds))], 1)
    assert torch.allclose(x.mean(1), torch.zeros(2), atol=1e-2)
    assert torch.allclose(x.std(1), torch.ones(2), atol=1e-2)
    assert compute_stats(root, "s1")["chips"] == 4


def test_metrics_ignore_nodata():
    mask = torch.tensor([[1, 1, 0, 0, IGNORE_INDEX]])
    pred = torch.tensor([[True, False, True, False, True]])
    cm = confusion(pred, mask)
    assert cm.tolist() == [1, 1, 1, 1]
    s = scores(cm)
    assert s["iou"] == pytest.approx(1 / 3) and s["f1"] == pytest.approx(0.5)


def test_loss_ignores_nodata():
    mask = torch.tensor([[[1, 0, IGNORE_INDEX]]])
    a = segmentation_loss(torch.tensor([[[[2.0, -2.0, 9.0]]]]), mask)
    b = segmentation_loss(torch.tensor([[[[2.0, -2.0, -9.0]]]]), mask)
    assert torch.isclose(a, b)
    assert a < segmentation_loss(torch.tensor([[[[-2.0, 2.0, 0.0]]]]), mask)


@pytest.mark.parametrize("model", [UNet(2, base=8), ViTSegmenter(2, 64, "tiny", pretrained=False)])
def test_model_shape(model):
    out = model(torch.randn(2, 2, 64, 64))
    assert out.shape == (2, 1, 64, 64)
    out.mean().backward()
    assert all(p.grad is not None for p in model.parameters() if p.requires_grad)


@pytest.mark.parametrize("model", [dict(name="unet", base=8), dict(name="vit", size="tiny", image_size=64, pretrained=False)])
def test_full_pipeline(root, tmp_path, model):
    cfg = dict(model=model, data=dict(root=str(root), sensor="s1", norm="global"),
               train=dict(epochs=2, batch_size=2, lr=1e-3, weight_decay=0.01, patience=5, workers=0))
    (tmp_path / "c.yaml").write_text(yaml.safe_dump(cfg))

    def run(script, *args):
        subprocess.run([sys.executable, REPO / "scripts" / script, *map(str, args)], check=True, cwd=tmp_path)

    ckpt = tmp_path / "runs" / "x" / "best.pt"
    run("analyze_dataset.py", "--root", root)
    run("train.py", "--config", tmp_path / "c.yaml", "--out", ckpt.parent)
    run("evaluate.py", "--checkpoint", ckpt)
    run("compare.py")
    run("visualize.py", "--checkpoint", ckpt, "--count", 1)
    r = json.loads((tmp_path / "results" / "x.json").read_text())
    assert set(r["splits"]) == {"test", "bolivia"}
    assert list((tmp_path / "results" / "figures" / "x").glob("*.png"))
