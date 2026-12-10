"""Combined Soft Multi-Class Dice Loss and Cross-Entropy Loss for 3D BraTS Segmentation."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class SoftDiceCrossEntropyLoss(nn.Module):
    """Weighted sum of Soft Multi-Class Dice Loss and Voxel-Wise Cross-Entropy Loss."""

    def __init__(
        self,
        num_classes: int = 4,
        dice_weight: float = 0.50,
        ce_weight: float = 0.50,
        include_background: bool = False,
        smooth: float = 1e-5,
    ) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.dice_weight = dice_weight
        self.ce_weight = ce_weight
        self.include_background = include_background
        self.smooth = smooth
        self.ce = nn.CrossEntropyLoss()

    def soft_dice_loss(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        probs = F.softmax(logits, dim=1)
        one_hot = F.one_hot(targets, num_classes=self.num_classes).permute(0, 4, 1, 2, 3).float()

        start_cls = 0 if self.include_background else 1
        probs = probs[:, start_cls:]
        one_hot = one_hot[:, start_cls:]

        dims = (0, 2, 3, 4)
        intersection = torch.sum(probs * one_hot, dim=dims)
        cardinality = torch.sum(probs + one_hot, dim=dims)
        dice_score = (2.0 * intersection + self.smooth) / (cardinality + self.smooth)
        return 1.0 - dice_score.mean()

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ce_loss = self.ce(logits, targets)
        dice_loss = self.soft_dice_loss(logits, targets)
        return self.dice_weight * dice_loss + self.ce_weight * ce_loss
