"""Label encoding helpers for BirdCLEF train clips and soundscape windows."""

from __future__ import annotations

import torch


def make_label_index(class_columns: list[str]) -> dict[str, int]:
    return {str(label): idx for idx, label in enumerate(class_columns)}


def encode_primary_label(primary_label: str, label2idx: dict[str, int]) -> torch.Tensor:
    target = torch.zeros(len(label2idx), dtype=torch.float32)
    target[label2idx[str(primary_label)]] = 1.0
    return target


def encode_multilabel(primary_label_field: str, label2idx: dict[str, int]) -> torch.Tensor:
    target = torch.zeros(len(label2idx), dtype=torch.float32)
    for raw_token in str(primary_label_field).split(";"):
        token = raw_token.strip()
        if token and token in label2idx:
            target[label2idx[token]] = 1.0
    return target
