"""Tests for birdclef2026.audio waveform and log-mel preprocessing utilities."""

import torch

from birdclef2026.audio import crop_or_pad, mono, waveform_to_logmel
from birdclef2026.config import AudioConfig
from tests.fixtures.audio import sine_wave


def test_mono_averages_stereo_waveform() -> None:
    stereo = torch.stack([torch.ones(8), torch.zeros(8)])
    out = mono(stereo)
    assert out.shape == (1, 8)
    assert torch.allclose(out, torch.full((1, 8), 0.5))


def test_crop_or_pad_pads_short_waveform() -> None:
    wav = torch.ones(1, 4)
    out = crop_or_pad(wav, target_length=8, random_crop=False)
    assert out.shape == (1, 8)
    assert torch.allclose(out[:, :4], torch.ones(1, 4))
    assert torch.allclose(out[:, 4:], torch.zeros(1, 4))


def test_crop_or_pad_center_crops_validation_waveform() -> None:
    wav = torch.arange(10, dtype=torch.float32).unsqueeze(0)
    out = crop_or_pad(wav, target_length=4, random_crop=False)
    assert out.tolist() == [[3.0, 4.0, 5.0, 6.0]]


def test_waveform_to_logmel_returns_pseudo_rgb_tensor() -> None:
    cfg = AudioConfig()
    wav = sine_wave(sample_rate=cfg.sample_rate, seconds=cfg.duration_seconds)
    mel = waveform_to_logmel(wav, cfg)
    assert mel.shape[0] == 3
    assert mel.shape[1] == cfg.n_mels
    assert torch.isfinite(mel).all()
