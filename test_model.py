"""Causality: altering future audio features must leave past outputs unchanged."""

import torch

from model import TurnModel


def test_causal():
    torch.manual_seed(0)
    model = TurnModel(feat=8, dim=32, layers=2, window=20).eval()
    a, b = torch.randn(2, 60, 8), torch.randn(2, 60, 8)
    a2, b2 = a.clone(), b.clone()
    a2[:, 40:] += 5
    b2[:, 40:] += 5
    with torch.no_grad():
        before, after = model(a, b), model(a2, b2)
    assert before.shape == (2, 60, 2) and torch.isfinite(before).all()
    torch.testing.assert_close(before[:, :40], after[:, :40])
    assert not torch.allclose(before[:, 40:], after[:, 40:])


if __name__ == "__main__":
    test_causal()
    print("ok")
