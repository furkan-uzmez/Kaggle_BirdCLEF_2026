import torch

from birdclef2026.model import BirdCLEFModel, FocalLoss


def test_focal_loss_returns_scalar() -> None:
    loss_fn = FocalLoss(alpha=0.25, gamma=2.0)
    logits = torch.zeros(2, 3)
    targets = torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 1.0]])
    loss = loss_fn(logits, targets)
    assert loss.ndim == 0
    assert loss.item() > 0


def test_model_forward_returns_num_class_logits() -> None:
    model = BirdCLEFModel(model_name="resnet18", num_classes=5, pretrained=False)
    x = torch.randn(2, 3, 128, 64)
    with torch.no_grad():
        logits = model(x)
    assert logits.shape == (2, 5)
