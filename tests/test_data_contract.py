"""Tests for configuration, path resolution (Task 2) and data contract (Task 3)."""

from pathlib import Path

import pandas as pd

from birdclef2026.config import AudioConfig, InferenceConfig, TrainConfig
from birdclef2026.data_contract import (
    class_columns_from_taxonomy,
    parse_row_id,
    validate_sample_submission_columns,
)
from birdclef2026.paths import resolve_data_dir

# --- Task 2 tests: config and path resolution ---


def test_default_config_matches_competition_window() -> None:
    audio = AudioConfig()
    assert audio.sample_rate == 32_000
    assert audio.duration_seconds == 5.0
    assert audio.target_length == 160_000
    assert audio.n_mels == 128
    assert audio.f_max == 14_000


def test_train_config_uses_taxonomy_for_num_classes() -> None:
    cfg = TrainConfig()
    assert cfg.num_classes == 234
    assert cfg.seed == 42
    assert cfg.batch_size > 0


def test_inference_config_outputs_submission_csv() -> None:
    cfg = InferenceConfig()
    assert cfg.output_path.name == "submission.csv"


def test_resolve_data_dir_prefers_existing_candidate(tmp_path: Path) -> None:
    data_dir = tmp_path / "birdclef-2026"
    data_dir.mkdir()
    resolved = resolve_data_dir(project_root=tmp_path, candidates=[data_dir])
    assert resolved == data_dir


# --- Task 3 tests: data contract and submission column rules ---


def test_class_columns_follow_taxonomy_order() -> None:
    labels = [f"sp{i:03d}" for i in range(234)]
    taxonomy = pd.DataFrame({"primary_label": labels})
    assert class_columns_from_taxonomy(taxonomy) == labels


def test_validate_sample_submission_columns_accepts_exact_order() -> None:
    sample = pd.DataFrame(columns=["row_id", "b", "a", "c"])
    validate_sample_submission_columns(sample, ["b", "a", "c"])


def test_validate_sample_submission_columns_rejects_reordered_columns() -> None:
    sample = pd.DataFrame(columns=["row_id", "a", "b", "c"])
    try:
        validate_sample_submission_columns(sample, ["b", "a", "c"])
    except ValueError as exc:
        assert "sample_submission columns" in str(exc)
    else:
        raise AssertionError("reordered columns must fail")


def test_parse_row_id_extracts_soundscape_and_end_time() -> None:
    parsed = parse_row_id("BC2026_Test_0001_S05_20250227_010002_10")
    assert parsed.soundscape_id == "BC2026_Test_0001_S05_20250227_010002"
    assert parsed.end_time_seconds == 10
    assert parsed.start_time_seconds == 5
