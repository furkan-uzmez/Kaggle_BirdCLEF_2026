"""Tests for BirdCLEF PyTorch Dataset wrappers."""

from pathlib import Path

import pandas as pd
import torch

from birdclef2026.config import AudioConfig
from birdclef2026.dataset import SoundscapeWindowDataset, TrainAudioDataset


def test_train_audio_dataset_returns_mel_and_label(monkeypatch) -> None:
    def fake_load_waveform(path: Path, cfg: AudioConfig, random_crop: bool) -> torch.Tensor:
        assert path.name == "clip.ogg"
        assert random_crop is True
        return torch.ones(1, cfg.target_length)

    def fake_waveform_to_logmel(waveform: torch.Tensor, cfg: AudioConfig) -> torch.Tensor:
        assert waveform.shape == (1, cfg.target_length)
        return torch.ones(3, cfg.n_mels, 10)

    monkeypatch.setattr("birdclef2026.dataset.load_waveform", fake_load_waveform)
    monkeypatch.setattr("birdclef2026.dataset.waveform_to_logmel", fake_waveform_to_logmel)

    df = pd.DataFrame({"filename": ["clip.ogg"], "primary_label": ["sp1"]})
    ds = TrainAudioDataset(
        df=df,
        audio_root=Path("/tmp/audio"),
        label2idx={"sp1": 0, "sp2": 1},
        cfg=AudioConfig(),
        is_train=True,
    )

    mel, target = ds[0]

    assert len(ds) == 1
    assert mel.shape == (3, 128, 10)
    assert target.tolist() == [1.0, 0.0]


def test_soundscape_window_dataset_returns_mel_and_multilabel(monkeypatch) -> None:
    def fake_load_soundscape_window(
        path: Path,
        cfg: AudioConfig,
        start: str,
        end: str,
    ) -> torch.Tensor:
        assert path.name == "soundscape.ogg"
        assert start == "00:00:05"
        assert end == "00:00:10"
        return torch.ones(1, cfg.target_length)

    def fake_waveform_to_logmel(waveform: torch.Tensor, cfg: AudioConfig) -> torch.Tensor:
        assert waveform.shape == (1, cfg.target_length)
        return torch.ones(3, cfg.n_mels, 12)

    monkeypatch.setattr("birdclef2026.dataset.load_soundscape_window", fake_load_soundscape_window)
    monkeypatch.setattr("birdclef2026.dataset.waveform_to_logmel", fake_waveform_to_logmel)

    df = pd.DataFrame(
        {
            "filename": ["soundscape.ogg"],
            "start": ["00:00:05"],
            "end": ["00:00:10"],
            "primary_label": ["sp1;sp3"],
        }
    )
    ds = SoundscapeWindowDataset(
        df=df,
        audio_root=Path("/tmp/soundscapes"),
        label2idx={"sp1": 0, "sp2": 1, "sp3": 2},
        cfg=AudioConfig(),
    )

    mel, target = ds[0]

    assert len(ds) == 1
    assert mel.shape == (3, 128, 12)
    assert target.tolist() == [1.0, 0.0, 1.0]
