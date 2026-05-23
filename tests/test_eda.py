"""Tests for birdclef2026.eda – class distribution, label density, collection stats."""

import pandas as pd

from birdclef2026.eda import (
    class_distribution_summary,
    collection_distribution,
    soundscape_label_density,
)


def test_class_distribution_summary_reports_long_tail_stats() -> None:
    train = pd.DataFrame(
        {
            "primary_label": ["a", "a", "b", "c", "c", "c"],
            "class_name": ["Aves", "Aves", "Insecta", "Aves", "Aves", "Aves"],
        }
    )
    summary = class_distribution_summary(train)
    assert summary["num_records"] == 6
    assert summary["num_species"] == 3
    assert summary["min_recordings_per_species"] == 1
    assert summary["max_recordings_per_species"] == 3
    assert summary["median_recordings_per_species"] == 2.0
    assert summary["class_name_counts"] == {"Aves": 5, "Insecta": 1}


def test_soundscape_label_density_counts_semicolon_labels() -> None:
    labels = pd.DataFrame(
        {
            "filename": ["s1.ogg", "s1.ogg", "s2.ogg"],
            "primary_label": ["a;b;c", "a", ""],
        }
    )
    density = soundscape_label_density(labels)
    assert density["num_windows"] == 3
    assert density["num_soundscape_files"] == 2
    assert density["min_labels_per_window"] == 0
    assert density["max_labels_per_window"] == 3
    assert density["mean_labels_per_window"] == 4 / 3


def test_collection_distribution_handles_missing_values() -> None:
    train = pd.DataFrame({"collection": ["XC", "iNat", "XC", None]})
    assert collection_distribution(train) == {"XC": 2, "iNat": 1, "missing": 1}
