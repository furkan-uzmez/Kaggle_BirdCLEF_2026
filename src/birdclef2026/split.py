"""Deterministic validation split helpers."""

from __future__ import annotations

import pandas as pd
from sklearn.model_selection import train_test_split


def stratified_split_keep_singletons_in_train(
    df: pd.DataFrame,
    label_col: str,
    valid_fraction: float,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split records while keeping labels with fewer than two rows in train."""
    label_values = df[label_col].astype(str)
    label_counts = label_values.value_counts()
    singleton_labels = set(label_counts[label_counts < 2].index)

    singleton_df = df[label_values.isin(singleton_labels)].copy()
    split_df = df[~label_values.isin(singleton_labels)].copy()

    if split_df.empty:
        empty_val_df = df.iloc[0:0].copy().reset_index(drop=True)
        return df.copy().reset_index(drop=True), empty_val_df

    train_df, val_df = train_test_split(
        split_df,
        test_size=valid_fraction,
        random_state=seed,
        stratify=split_df[label_col].astype(str),
    )
    train_df = pd.concat([train_df, singleton_df], ignore_index=True)

    return train_df.reset_index(drop=True), val_df.reset_index(drop=True)
