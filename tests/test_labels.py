"""Tests for BirdCLEF label encoding helpers."""

import torch

from birdclef2026.labels import encode_multilabel, encode_primary_label, make_label_index


def test_make_label_index_preserves_order() -> None:
    label2idx = make_label_index(["b", "a", "c"])
    assert label2idx == {"b": 0, "a": 1, "c": 2}


def test_encode_primary_label_sets_one_position() -> None:
    label = encode_primary_label("a", {"b": 0, "a": 1, "c": 2})
    assert torch.equal(label, torch.tensor([0.0, 1.0, 0.0]))


def test_encode_multilabel_splits_semicolon_values() -> None:
    label = encode_multilabel("b;c", {"b": 0, "a": 1, "c": 2})
    assert torch.equal(label, torch.tensor([1.0, 0.0, 1.0]))


def test_encode_multilabel_ignores_empty_tokens() -> None:
    label = encode_multilabel("b; ;", {"b": 0, "a": 1, "c": 2})
    assert torch.equal(label, torch.tensor([1.0, 0.0, 0.0]))
