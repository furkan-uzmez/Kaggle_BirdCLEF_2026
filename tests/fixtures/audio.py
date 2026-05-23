from __future__ import annotations

import torch


def sine_wave(
    sample_rate: int = 32_000,
    seconds: float = 0.25,
    freq_hz: float = 440.0,
) -> torch.Tensor:
    t = torch.arange(int(sample_rate * seconds), dtype=torch.float32) / sample_rate
    return torch.sin(2 * torch.pi * freq_hz * t).unsqueeze(0)
