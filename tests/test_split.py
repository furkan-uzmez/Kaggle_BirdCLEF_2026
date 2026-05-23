"""Tests for deterministic split and seed helpers."""

import random

import numpy as np
import pandas as pd
import torch

from birdclef2026.seed import set_reproducibility
from birdclef2026.split import stratified_split_keep_singletons_in_train


def test_stratified_split_keeps_singleton_labels_in_train() -> None:
    df = pd.DataFrame(
        {
            "filename": ["a.ogg", "b.ogg", "c.ogg", "d.ogg", "e.ogg"],
            "primary_label": ["x", "x", "y", "y", "z"],
        }
    )

    train_df, val_df = stratified_split_keep_singletons_in_train(
        df,
        label_col="primary_label",
        valid_fraction=0.5,
        seed=42,
    )

    assert "z" in set(train_df["primary_label"])
    assert "z" not in set(val_df["primary_label"])
    assert len(train_df) + len(val_df) == len(df)


def test_stratified_split_is_reproducible_for_same_seed() -> None:
    df = pd.DataFrame(
        {
            "filename": [f"{idx}.ogg" for idx in range(12)],
            "primary_label": ["x"] * 4 + ["y"] * 4 + ["z"] * 4,
        }
    )

    first_train, first_val = stratified_split_keep_singletons_in_train(
        df,
        label_col="primary_label",
        valid_fraction=0.25,
        seed=123,
    )
    second_train, second_val = stratified_split_keep_singletons_in_train(
        df,
        label_col="primary_label",
        valid_fraction=0.25,
        seed=123,
    )

    assert first_train["filename"].tolist() == second_train["filename"].tolist()
    assert first_val["filename"].tolist() == second_val["filename"].tolist()


def test_set_reproducibility_seeds_python_numpy_and_torch(monkeypatch) -> None:
    monkeypatch.delenv("CUBLAS_WORKSPACE_CONFIG", raising=False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    set_reproducibility(seed=7, deterministic=False)
    first = (random.random(), float(np.random.rand()), float(torch.rand(1).item()))

    set_reproducibility(seed=7, deterministic=False)
    second = (random.random(), float(np.random.rand()), float(torch.rand(1).item()))

    assert first == second
    assert torch.backends.cudnn.benchmark is False
