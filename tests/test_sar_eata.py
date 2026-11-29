"""Unit tests for SAR and EATA baseline adapters."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch
import torch.nn as nn
from torchvision import models

from kernel.eata import EATAAdapter
from kernel.sar import SARAdapter
from models.feature_extractor import ResNetFeatureExtractor


def _make_model():
    torch.manual_seed(0)
    backbone = models.resnet18(weights=None)
    backbone.fc = nn.Linear(backbone.fc.in_features, 9)
    return ResNetFeatureExtractor(backbone)


def test_sar_only_updates_bn_affine():
    model = _make_model()
    bn_ids = {id(p) for m in model.modules() if isinstance(m, nn.BatchNorm2d) for p in (m.weight, m.bias)}
    before = {n: p.detach().clone() for n, p in model.named_parameters()}
    adapter = SARAdapter(model, lr=1e-3, entropy_margin=0.99)
    x = torch.randn(8, 3, 28, 28)
    adapter.adapt(x)
    assert adapter.predict(x).shape == (8, 9)
    for n, p in model.named_parameters():
        if id(p) not in bn_ids:
            assert torch.equal(before[n], p.detach()), f"{n} changed"


def test_eata_only_updates_bn_affine():
    model = _make_model()
    bn_ids = {id(p) for m in model.modules() if isinstance(m, nn.BatchNorm2d) for p in (m.weight, m.bias)}
    before = {n: p.detach().clone() for n, p in model.named_parameters()}
    adapter = EATAAdapter(model, lr=1e-3, entropy_margin=0.99, d_margin=0.01)
    x = torch.randn(8, 3, 28, 28)
    adapter.adapt(x)
    assert adapter.predict(x).shape == (8, 9)
    for n, p in model.named_parameters():
        if id(p) not in bn_ids:
            assert torch.equal(before[n], p.detach()), f"{n} changed"
