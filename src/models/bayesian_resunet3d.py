"""Bayesian 3D Residual U-Net with Spatial Monte Carlo Dropout for Multi-Modal MRI."""

from typing import List
import torch
import torch.nn as nn


class ResidualBlock3D(nn.Module):
    """3D Residual Convolutional Block with InstanceNorm, LeakyReLU, and Dropout3d."""

    def __init__(self, in_channels: int, out_channels: int, dropout_rate: float = 0.20) -> None:
        super().__init__()
        self.conv1 = nn.Conv3d(in_channels, out_channels, kernel_size=3, padding=1, bias=False)
        self.norm1 = nn.InstanceNorm3d(out_channels, affine=True)
        self.act1 = nn.LeakyReLU(negative_slope=0.01, inplace=True)
        self.drop = nn.Dropout3d(p=dropout_rate) if dropout_rate > 0.0 else nn.Identity()
        self.conv2 = nn.Conv3d(out_channels, out_channels, kernel_size=3, padding=1, bias=False)
        self.norm2 = nn.InstanceNorm3d(out_channels, affine=True)
        self.act2 = nn.LeakyReLU(negative_slope=0.01, inplace=True)

        self.skip = (
            nn.Sequential(
                nn.Conv3d(in_channels, out_channels, kernel_size=1, bias=False),
                nn.InstanceNorm3d(out_channels, affine=True),
            )
            if in_channels != out_channels
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = self.skip(x)
        out = self.act1(self.norm1(self.conv1(x)))
        out = self.drop(out)
        out = self.norm2(self.conv2(out))
        return self.act2(out + residual)


class BayesianResUNet3D(nn.Module):
    """4-Stage 3D Residual U-Net supporting deterministic and Monte Carlo Dropout inference."""

    def __init__(
        self,
        in_channels: int = 4,
        num_classes: int = 4,
        base_channels: int = 32,
        dropout_rate: float = 0.20,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.num_classes = num_classes
        self.dropout_rate = dropout_rate

        ch: List[int] = [base_channels * (2**i) for i in range(4)]  # [32, 64, 128, 256]

        # Encoder pathway
        self.enc1 = ResidualBlock3D(in_channels, ch[0], dropout_rate=dropout_rate * 0.5)
        self.pool1 = nn.Conv3d(ch[0], ch[0], kernel_size=2, stride=2, bias=False)

        self.enc2 = ResidualBlock3D(ch[0], ch[1], dropout_rate=dropout_rate * 0.75)
        self.pool2 = nn.Conv3d(ch[1], ch[1], kernel_size=2, stride=2, bias=False)

        self.enc3 = ResidualBlock3D(ch[1], ch[2], dropout_rate=dropout_rate)
        self.pool3 = nn.Conv3d(ch[2], ch[2], kernel_size=2, stride=2, bias=False)

        # Bottleneck
        self.bottleneck = ResidualBlock3D(ch[2], ch[3], dropout_rate=dropout_rate)

        # Decoder pathway
        self.up3 = nn.ConvTranspose3d(ch[3], ch[2], kernel_size=2, stride=2, bias=False)
        self.dec3 = ResidualBlock3D(ch[2] * 2, ch[2], dropout_rate=dropout_rate)

        self.up2 = nn.ConvTranspose3d(ch[2], ch[1], kernel_size=2, stride=2, bias=False)
        self.dec2 = ResidualBlock3D(ch[1] * 2, ch[1], dropout_rate=dropout_rate * 0.75)

        self.up1 = nn.ConvTranspose3d(ch[1], ch[0], kernel_size=2, stride=2, bias=False)
        self.dec1 = ResidualBlock3D(ch[0] * 2, ch[0], dropout_rate=dropout_rate * 0.5)

        self.head = nn.Conv3d(ch[0], num_classes, kernel_size=1, bias=True)

    def enable_mc_dropout(self) -> None:
        """Activate Dropout3d layers during eval() mode for variational MC sampling."""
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
