import torch
from torch.utils.data import DataLoader, TensorDataset

from birdclef2026.train import train_one_epoch, validate


class TinyModel(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.linear = torch.nn.Linear(2, 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x)


def test_train_one_epoch_updates_model_parameters() -> None:
    model = TinyModel()
    before = model.linear.weight.detach().clone()
    loader = DataLoader(
        TensorDataset(torch.ones(4, 2), torch.tensor([[1.0, 0.0]] * 4)),
        batch_size=2,
    )
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    loss = train_one_epoch(
        model,
        loader,
        optimizer,
        torch.nn.BCEWithLogitsLoss(),
        torch.device("cpu"),
    )
    assert loss > 0
    assert not torch.equal(before, model.linear.weight.detach())


def test_validate_returns_loss_and_macro_auc() -> None:
    model = TinyModel()
    loader = DataLoader(
        TensorDataset(
            torch.ones(4, 2),
            torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 0.0], [0.0, 1.0]]),
        ),
        batch_size=2,
    )
    metrics = validate(model, loader, torch.nn.BCEWithLogitsLoss(), torch.device("cpu"))
    assert set(metrics) == {"loss", "macro_auc"}
    assert metrics["loss"] > 0
