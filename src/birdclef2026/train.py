"""Training and validation loops for the BirdCLEF baseline."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from birdclef2026.config import TrainConfig
from birdclef2026.data_contract import class_columns_from_taxonomy
from birdclef2026.dataset import TrainAudioDataset
from birdclef2026.labels import make_label_index
from birdclef2026.metrics import macro_roc_auc_skip_empty
from birdclef2026.model import BirdCLEFModel, FocalLoss
from birdclef2026.paths import resolve_data_dir
from birdclef2026.seed import set_reproducibility
from birdclef2026.split import stratified_split_keep_singletons_in_train


def train_one_epoch(
    model: torch.nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    loss_fn: torch.nn.Module,
    device: torch.device,
) -> float:
    """Run one training epoch and return mean scalar loss."""
    model.train()
    losses: list[float] = []
    for mel, target in tqdm(loader, desc="train", leave=False):
        mel = mel.to(device)
        target = target.to(device)
        optimizer.zero_grad(set_to_none=True)
        logits = model(mel)
        loss = loss_fn(logits, target)
        loss.backward()
        optimizer.step()
        losses.append(float(loss.detach().cpu().item()))
    return float(np.mean(losses)) if losses else float("nan")


def validate(
    model: torch.nn.Module,
    loader: DataLoader,
    loss_fn: torch.nn.Module,
    device: torch.device,
) -> dict[str, float]:
    """Evaluate loss and competition-like macro AUC on a full validation loader."""
    model.eval()
    losses: list[float] = []
    targets: list[np.ndarray] = []
    scores: list[np.ndarray] = []
    with torch.no_grad():
        for mel, target in tqdm(loader, desc="valid", leave=False):
            mel = mel.to(device)
            target = target.to(device)
            logits = model(mel)
            loss = loss_fn(logits, target)
            losses.append(float(loss.detach().cpu().item()))
            targets.append(target.detach().cpu().numpy())
            scores.append(torch.sigmoid(logits).detach().cpu().numpy())

    y_true = np.concatenate(targets, axis=0) if targets else np.zeros((0, 0))
    y_score = np.concatenate(scores, axis=0) if scores else np.zeros((0, 0))
    auc = macro_roc_auc_skip_empty(y_true, y_score) if y_true.size else float("nan")
    loss = float(np.mean(losses)) if losses else float("nan")
    return {"loss": loss, "macro_auc": auc}


def _existing_train_audio_rows(train_df: pd.DataFrame, train_audio_dir: Path) -> pd.DataFrame:
    exists = train_df["filename"].map(lambda name: (train_audio_dir / str(name)).exists())
    return train_df[exists].reset_index(drop=True)


def run_training(cfg: TrainConfig, smoke: bool = False) -> Path:
    """Train the baseline and write a reloadable checkpoint."""
    set_reproducibility(cfg.seed)
    data_dir = resolve_data_dir()
    train_df = pd.read_csv(data_dir / "train.csv")
    taxonomy_df = pd.read_csv(data_dir / "taxonomy.csv")
    class_columns = class_columns_from_taxonomy(taxonomy_df)
    label2idx = make_label_index(class_columns)

    train_df = _existing_train_audio_rows(train_df, data_dir / "train_audio")
    train_split, val_split = stratified_split_keep_singletons_in_train(
        train_df,
        label_col="primary_label",
        valid_fraction=cfg.valid_fraction,
        seed=cfg.seed,
    )
    if smoke:
        train_split = train_split.sample(n=min(16, len(train_split)), random_state=cfg.seed)
        val_split = val_split.sample(n=min(8, len(val_split)), random_state=cfg.seed)

    batch_size = cfg.smoke_batch_size if smoke else cfg.batch_size
    num_workers = cfg.smoke_num_workers if smoke else cfg.num_workers
    train_ds = TrainAudioDataset(
        train_split, data_dir / "train_audio", label2idx, cfg.audio, is_train=True
    )
    val_ds = TrainAudioDataset(
        val_split, data_dir / "train_audio", label2idx, cfg.audio, is_train=False
    )
    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers
    )
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)

    device = torch.device("cuda" if torch.cuda.is_available() and not smoke else "cpu")
    model = BirdCLEFModel(cfg.model_name, cfg.num_classes, pretrained=not smoke).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay
    )
    loss_fn = FocalLoss()
    epochs = 1 if smoke else cfg.epochs
    last_metrics = {"loss": float("nan"), "macro_auc": float("nan")}

    for epoch in range(epochs):
        train_loss = train_one_epoch(model, train_loader, optimizer, loss_fn, device)
        last_metrics = validate(model, val_loader, loss_fn, device)
        print(
            f"epoch={epoch + 1} train_loss={train_loss:.5f} "
            f"val_loss={last_metrics['loss']:.5f} val_auc={last_metrics['macro_auc']:.5f}"
        )

    cfg.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = cfg.checkpoint_dir / ("smoke.pt" if smoke else "baseline.pt")
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "model_name": cfg.model_name,
            "num_classes": cfg.num_classes,
            "class_columns": class_columns,
            "audio_config": cfg.audio.__dict__,
            "metrics": last_metrics,
        },
        checkpoint_path,
    )
    return checkpoint_path
