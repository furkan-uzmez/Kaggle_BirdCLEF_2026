"""Typed runtime, training and inference configuration dataclasses."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class AudioConfig:
    """Audio preprocessing parameters aligned with competition constraints."""

    sample_rate: int = 32_000
    duration_seconds: float = 5.0
    n_fft: int = 1024
    hop_length: int = 512
    n_mels: int = 128
    f_min: int = 50
    f_max: int = 14_000
    top_db: int = 80

    @property
    def target_length(self) -> int:
        """Number of samples in one competition window (sample_rate * duration)."""
        return int(self.sample_rate * self.duration_seconds)


@dataclass(frozen=True)
class TrainConfig:
    """Training hyperparameters and metadata."""

    seed: int = 42
    num_classes: int = 234
    batch_size: int = 16
    smoke_batch_size: int = 4
    num_workers: int = 4
    smoke_num_workers: int = 0
    epochs: int = 3
    learning_rate: float = 1e-4
    weight_decay: float = 1e-4
    valid_fraction: float = 0.15
    model_name: str = "tf_efficientnet_b0_ns"
    checkpoint_dir: Path = Path("artifacts/checkpoints")
    audio: AudioConfig = field(default_factory=AudioConfig)


@dataclass(frozen=True)
class InferenceConfig:
    """Inference / submission generation parameters."""

    num_classes: int = 234
    batch_size: int = 8
    checkpoint_path: Path = Path("artifacts/checkpoints/baseline.pt")
    output_path: Path = Path("submission.csv")
    audio: AudioConfig = field(default_factory=AudioConfig)
