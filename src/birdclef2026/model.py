"""Baseline BirdCLEF model and multi-label loss functions."""

from __future__ import annotations

import timm
import torch
import torch.nn as nn
import torch.nn.functional as F


class FocalLoss(nn.Module):
    """Binary focal loss for multi-label species logits."""

    def __init__(self, alpha: float = 0.25, gamma: float = 2.0) -> None:
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        bce = F.binary_cross_entropy_with_logits(inputs, targets, reduction="none")
        pt = torch.exp(-bce)
        focal = self.alpha * (1 - pt).pow(self.gamma) * bce
        return focal.mean()


class BirdCLEFModel(nn.Module):
    """Spectrogram-as-image classifier with a timm CNN backbone."""

    def __init__(
        self,
        model_name: str = "tf_efficientnet_b0_ns",
        num_classes: int = 234,
        pretrained: bool = True,
    ) -> None:
        super().__init__()
        self.backbone = timm.create_model(
            model_name,
            pretrained=pretrained,
            num_classes=0,
            in_chans=3,
        )
        self.feat_dim = int(self.backbone.num_features)
        self.classifier = nn.Linear(self.feat_dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.backbone.forward_features(x)
        if features.ndim == 4:
            features = features.mean(dim=(2, 3))
        return self.classifier(features)
