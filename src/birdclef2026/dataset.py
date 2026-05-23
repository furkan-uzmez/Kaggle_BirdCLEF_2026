"""PyTorch Dataset wrappers for BirdCLEF audio rows."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import torch
import torchaudio
from torch.utils.data import Dataset

from birdclef2026.audio import crop_or_pad, load_waveform, mono, waveform_to_logmel
from birdclef2026.config import AudioConfig
from birdclef2026.labels import encode_multilabel, encode_primary_label


def _hms_to_seconds(value: str) -> float:
    hours, minutes, seconds = str(value).split(":")
    return (int(hours) * 60 * 60) + (int(minutes) * 60) + float(seconds)


def load_soundscape_window(path: Path, cfg: AudioConfig, start: str, end: str) -> torch.Tensor:
    """Load one labeled soundscape window and normalize it to ``cfg.target_length`` samples."""
    metadata = torchaudio.info(str(path))
    original_sample_rate = metadata.sample_rate
    start_seconds = _hms_to_seconds(start)
    end_seconds = _hms_to_seconds(end)
    frame_offset = int(start_seconds * original_sample_rate)
    num_frames = int((end_seconds - start_seconds) * original_sample_rate)
    waveform, sample_rate = torchaudio.load(
        str(path),
        frame_offset=frame_offset,
        num_frames=num_frames,
    )
    waveform = mono(waveform)
    if sample_rate != cfg.sample_rate:
        waveform = torchaudio.transforms.Resample(
            orig_freq=sample_rate,
            new_freq=cfg.sample_rate,
        )(waveform)
    return crop_or_pad(waveform, cfg.target_length, random_crop=False)


class TrainAudioDataset(Dataset):
    """Dataset for short ``train_audio`` clips with single primary labels."""

    def __init__(
        self,
        df: pd.DataFrame,
        audio_root: Path,
        label2idx: dict[str, int],
        cfg: AudioConfig,
        is_train: bool,
    ) -> None:
        self.df = df.reset_index(drop=True)
        self.audio_root = Path(audio_root)
        self.label2idx = label2idx
        self.cfg = cfg
        self.is_train = is_train

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        row = self.df.iloc[idx]
        path = self.audio_root / str(row["filename"])
        waveform = load_waveform(path, self.cfg, random_crop=self.is_train)
        mel = waveform_to_logmel(waveform, self.cfg)
        target = encode_primary_label(str(row["primary_label"]), self.label2idx)
        return mel, target


class SoundscapeWindowDataset(Dataset):
    """Dataset for labeled 5-second ``train_soundscapes`` windows."""

    def __init__(
        self,
        df: pd.DataFrame,
        audio_root: Path,
        label2idx: dict[str, int],
        cfg: AudioConfig,
    ) -> None:
        self.df = df.reset_index(drop=True)
        self.audio_root = Path(audio_root)
        self.label2idx = label2idx
        self.cfg = cfg

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        row = self.df.iloc[idx]
        path = self.audio_root / str(row["filename"])
        waveform = load_soundscape_window(
            path,
            self.cfg,
            start=str(row["start"]),
            end=str(row["end"]),
        )
        mel = waveform_to_logmel(waveform, self.cfg)
        target = encode_multilabel(str(row["primary_label"]), self.label2idx)
        return mel, target
