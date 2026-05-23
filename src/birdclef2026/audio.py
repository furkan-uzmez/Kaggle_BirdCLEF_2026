"""Audio loading and log-mel preprocessing utilities."""

from __future__ import annotations

import random
from pathlib import Path

import torch
import torch.nn.functional as F
import torchaudio
import torchaudio.transforms as T

from birdclef2026.config import AudioConfig


def mono(waveform: torch.Tensor) -> torch.Tensor:
    if waveform.ndim != 2:
        msg = f"waveform must have shape (channels, samples), got {tuple(waveform.shape)}"
        raise ValueError(msg)
    if waveform.shape[0] == 1:
        return waveform
    return waveform.mean(dim=0, keepdim=True)


def crop_or_pad(waveform: torch.Tensor, target_length: int, random_crop: bool) -> torch.Tensor:
    audio_len = waveform.shape[1]
    if audio_len == target_length:
        return waveform
    if audio_len < target_length:
        return F.pad(waveform, (0, target_length - audio_len))
    if random_crop:
        start = random.randint(0, audio_len - target_length)
    else:
        start = (audio_len - target_length) // 2
    return waveform[:, start : start + target_length]


def load_waveform(path: Path, cfg: AudioConfig, random_crop: bool) -> torch.Tensor:
    waveform, sample_rate = torchaudio.load(str(path))
    waveform = mono(waveform)
    if sample_rate != cfg.sample_rate:
        waveform = T.Resample(orig_freq=sample_rate, new_freq=cfg.sample_rate)(waveform)
    return crop_or_pad(waveform, cfg.target_length, random_crop=random_crop)


def waveform_to_logmel(waveform: torch.Tensor, cfg: AudioConfig) -> torch.Tensor:
    mel_transform = T.MelSpectrogram(
        sample_rate=cfg.sample_rate,
        n_fft=cfg.n_fft,
        hop_length=cfg.hop_length,
        n_mels=cfg.n_mels,
        f_min=cfg.f_min,
        f_max=cfg.f_max,
    )
    to_db = T.AmplitudeToDB(stype="power", top_db=cfg.top_db)
    mel = to_db(mel_transform(waveform))
    mel = (mel - mel.mean()) / mel.std().clamp_min(1e-6)
    return mel.repeat(3, 1, 1)
