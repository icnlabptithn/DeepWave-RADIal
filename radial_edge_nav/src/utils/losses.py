import torch
import torch.nn as nn


class CombinedLoss(nn.Module):
    """
    Flexible loss for free-space segmentation.

    Config keys (all optional, with defaults):
        type        : "bce" | "bce_dice"   (default: "bce")
        bce_weight  : float                (default: 1.0)
        dice_weight : float                (default: 1.0)

    pos_weight is passed separately (resolved from config in train_map.py).
    If pos_weight tensor is None or value==1.0, plain BCE is used.
    """

    def __init__(self, loss_cfg: dict, pos_weight: torch.Tensor = None):
        super().__init__()
        loss_cfg = loss_cfg or {}
        self.loss_type = str(loss_cfg.get("type", "bce")).lower()
        self.bce_weight = float(loss_cfg.get("bce_weight", 1.0))
        self.dice_weight = float(loss_cfg.get("dice_weight", 1.0))

        # pos_weight=1.0 is effectively no weighting
        if pos_weight is not None and float(pos_weight.item()) != 1.0:
            self.bce = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        else:
            self.bce = nn.BCEWithLogitsLoss()

    def dice_loss(self, logits: torch.Tensor, targets: torch.Tensor, smooth: float = 1.0) -> torch.Tensor:
        probs = torch.sigmoid(logits)
        # flatten batch
        probs = probs.view(-1)
        targets = targets.view(-1)
        intersection = (probs * targets).sum()
        dice = 1.0 - (2.0 * intersection + smooth) / (probs.sum() + targets.sum() + smooth)
        return dice

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        bce = self.bce(logits, targets)
        if self.loss_type == "bce_dice":
            dice = self.dice_loss(logits, targets)
            return self.bce_weight * bce + self.dice_weight * dice
        return bce
