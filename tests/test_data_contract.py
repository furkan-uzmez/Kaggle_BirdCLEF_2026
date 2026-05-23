"""Tests for configuration and path resolution (Task 2)."""

from pathlib import Path

from birdclef2026.config import AudioConfig, InferenceConfig, TrainConfig
from birdclef2026.paths import resolve_data_dir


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
