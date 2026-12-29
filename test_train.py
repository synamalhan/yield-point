"""Checks for frame targets, the AUC and windowed inference."""

import numpy as np
import torch

from features import DEVICE
from model import TurnModel
from train import CROP, auc, predict, targets


def test_targets():
    # 0.2 s is read at frame 1 (ends 0.16 s); frame 2 ends at 0.24 s, after the point.
    y, mask = targets([(2, 1, 0.2, 1)], 10)
    assert mask.sum() == 1 and mask[1, 1, 1] == 1 and y[1, 1, 1] == 1


def test_auc():
    assert auc(np.array([0, 0, 1, 1]), np.array([0.1, 0.4, 0.4, 0.9])) == 0.875


def test_predict_windows_are_causal():
    torch.manual_seed(0)
    model = TurnModel(feat=4, dim=16, layers=2, window=20).to(DEVICE)
    a, b = np.random.default_rng(0).standard_normal((2, 2 * CROP + 37, 4)).astype(np.float32)
    before = predict(model, (a, b))
    cut = CROP + 100
    a2 = a.copy()
    a2[cut:] += 3
    after = predict(model, (a2, b))
    assert before.shape == (2, len(a), 2)
    np.testing.assert_allclose(before[:, :cut], after[:, :cut], atol=1e-5)


if __name__ == "__main__":
    test_targets()
    test_auc()
    test_predict_windows_are_causal()
    print("ok")
