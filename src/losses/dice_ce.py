"""Combined Soft Multi-Class Dice and Cross-Entropy Loss for 3D BraTS Segmentation."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class DiceCELoss(nn.Module):
    """Weighted sum of foreground Soft Dice Loss and voxel-wise Cross-Entropy Loss."""

    def __init__(
        self,
        num_classes: int = 4,
        dice_weight: float = 0.50,
        ce_weight: float = 0.50,
        smooth: float = 1e-5,
    ) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.dice_weight = dice_weight
        self.ce_weight = ce_weight
        self.smooth = smooth

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ce_loss = F.cross_entropy(logits, targets)
        probs = F.softmax(logits, dim=1)
        one_hot = F.one_hot(targets, num_classes=self.num_classes).permute(0, 4, 1, 2, 3).float()
        fg_probs = probs[:, 1:]
        fg_targets = one_hot[:, 1:]
        dims = (0, 2, 3, 4)
        intersection = torch.sum(fg_probs * fg_targets, dim=dims)
        denominator = torch.sum(fg_probs + fg_targets, dim=dims)
        dice_score = (2.0 * intersection + self.smooth) / (denominator + self.smooth)
        dice_loss = 1.0 - dice_score.mean()
        return self.dice_weight * dice_loss + self.ce_weight * ce_loss
