"""Unit tests for BayesianResUNet3D tensor shapes, MC Dropout stochasticity, and Dice+CE loss."""

import torch
from src.losses.dice_ce import SoftDiceCrossEntropyLoss
from src.models.bayesian_resunet3d import BayesianResUNet3D


def test_bayesian_resunet3d_forward_and_backward() -> None:
    model = BayesianResUNet3D(in_channels=4, num_classes=4, base_channels=8, dropout_rate=0.20)
    criterion = SoftDiceCrossEntropyLoss(num_classes=4)

    x = torch.randn(1, 4, 32, 32, 32)
    y = torch.randint(0, 4, (1, 32, 32, 32))

    logits = model(x)
    assert logits.shape == (1, 4, 32, 32, 32)

    loss = criterion(logits, y)
    assert torch.isfinite(loss)
    loss.backward()


def test_mc_dropout_produces_stochastic_predictions() -> None:
    torch.manual_seed(42)
    model = BayesianResUNet3D(in_channels=4, num_classes=4, base_channels=8, dropout_rate=0.30)
    x = torch.randn(1, 4, 32, 32, 32)

    model.eval()
    with torch.no_grad():
        det_1 = model(x)
        det_2 = model(x)
    assert torch.allclose(det_1, det_2)

    model.enable_mc_dropout()
    with torch.no_grad():
        mc_1 = model(x)
        mc_2 = model(x)
    assert not torch.allclose(mc_1, mc_2)
