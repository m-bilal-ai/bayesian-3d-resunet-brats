"""Bayesian 3D Residual U-Net with Spatial Monte Carlo Dropout for BraTS."""

from typing import Tuple
import torch
import torch.nn as nn


class ResidualBlock3D(nn.Module):
    """Two-layer 3D residual block with InstanceNorm3d, LeakyReLU, and Dropout3d."""

    def __init__(self, in_channels: int, out_channels: int, dropout_rate: float = 0.20) -> None:
        super().__init__()
        self.conv1 = nn.Conv3d(in_channels, out_channels, kernel_size=3, padding=1, bias=False)
        self.norm1 = nn.InstanceNorm3d(out_channels, affine=True)
        self.act = nn.LeakyReLU(negative_slope=0.01, inplace=True)
        self.drop = nn.Dropout3d(p=dropout_rate) if dropout_rate > 0.0 else nn.Identity()
        self.conv2 = nn.Conv3d(out_channels, out_channels, kernel_size=3, padding=1, bias=False)
        self.norm2 = nn.InstanceNorm3d(out_channels, affine=True)
        if in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv3d(in_channels, out_channels, kernel_size=1, bias=False),
                nn.InstanceNorm3d(out_channels, affine=True),
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = self.shortcut(x)
        out = self.act(self.norm1(self.conv1(x)))
        out = self.drop(out)
        out = self.norm2(self.conv2(out))
        return self.act(out + residual)


class BayesianResUNet3D(nn.Module):
    """4-stage 3D Residual U-Net supporting deterministic and MC Dropout inference."""

    def __init__(
        self,
        in_channels: int = 4,
        num_classes: int = 4,
        base_channels: int = 32,
        dropout_rate: float = 0.20,
    ) -> None:
        super().__init__()
        c1, c2, c3, c4 = base_channels, base_channels * 2, base_channels * 4, base_channels * 8
        self.enc1 = ResidualBlock3D(in_channels, c1, dropout_rate=0.0)
        self.pool1 = nn.MaxPool3d(kernel_size=2, stride=2)
        self.enc2 = ResidualBlock3D(c1, c2, dropout_rate=dropout_rate * 0.5)
        self.pool2 = nn.MaxPool3d(kernel_size=2, stride=2)
        self.enc3 = ResidualBlock3D(c2, c3, dropout_rate=dropout_rate)
        self.pool3 = nn.MaxPool3d(kernel_size=2, stride=2)
        self.bottleneck = ResidualBlock3D(c3, c4, dropout_rate=dropout_rate)
        self.up3 = nn.ConvTranspose3d(c4, c3, kernel_size=2, stride=2)
        self.dec3 = ResidualBlock3D(c3 + c3, c3, dropout_rate=dropout_rate)
        self.up2 = nn.ConvTranspose3d(c3, c2, kernel_size=2, stride=2)
        self.dec2 = ResidualBlock3D(c2 + c2, c2, dropout_rate=dropout_rate * 0.5)
        self.up1 = nn.ConvTranspose3d(c2, c1, kernel_size=2, stride=2)
        self.dec1 = ResidualBlock3D(c1 + c1, c1, dropout_rate=0.0)
        self.head = nn.Conv3d(c1, num_classes, kernel_size=1)

    def enable_mc_dropout(self) -> None:
        """Keep Dropout3d active during eval() mode for stochastic MC forward passes."""
        self.eval()
        for module in self.modules():
            if isinstance(module, nn.Dropout3d):
                module.train()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool1(e1))
        e3 = self.enc3(self.pool2(e2))
        b = self.bottleneck(self.pool3(e3))
        d3 = self.dec3(torch.cat([self.up3(b), e3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
        return self.head(d1)


def count_trainable_parameters(model: nn.Module) -> Tuple[int, int]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable
