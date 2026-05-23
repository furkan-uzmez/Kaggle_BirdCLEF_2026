"""Inference and Kaggle submission writing utilities."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import pandas as pd
import torch
import torchaudio
import torchaudio.transforms as T

from birdclef2026.audio import crop_or_pad, mono, waveform_to_logmel
from birdclef2026.config import AudioConfig, InferenceConfig
from birdclef2026.data_contract import (
    class_columns_from_taxonomy,
    parse_row_id,
    validate_sample_submission_columns,
)
from birdclef2026.model import BirdCLEFModel
from birdclef2026.paths import resolve_data_dir


def build_submission_frame(
    sample_submission: pd.DataFrame,
    class_columns: list[str],
    probabilities: Sequence[Sequence[float]],
) -> pd.DataFrame:
    """Build a submission frame with exact sample row IDs and class column order."""
    probability_rows = [list(row) for row in probabilities]
    expected_shape = (len(sample_submission), len(class_columns))
    actual_shape = (
        len(probability_rows),
        len(probability_rows[0]) if probability_rows else 0,
    )
    if actual_shape != expected_shape:
        raise ValueError(
            "probabilities must have shape "
            f"{expected_shape}, got {actual_shape}"
        )
    prob_df = pd.DataFrame(probability_rows, columns=pd.Index(class_columns))
    out = sample_submission[["row_id"]].copy()
    return pd.concat([out, prob_df], axis=1)


def _checkpoint_audio_config(checkpoint: dict[str, object], fallback: AudioConfig) -> AudioConfig:
    raw = checkpoint.get("audio_config")
    if isinstance(raw, dict):
        return AudioConfig(**raw)
    return fallback


def _load_soundscape(path: Path, audio_cfg: AudioConfig) -> torch.Tensor:
    waveform, sample_rate = torchaudio.load(str(path))
    waveform = mono(waveform)
    if sample_rate != audio_cfg.sample_rate:
        waveform = T.Resample(orig_freq=sample_rate, new_freq=audio_cfg.sample_rate)(waveform)
    return waveform


def infer_submission(cfg: InferenceConfig) -> Path:
    """Run CPU-safe inference over test soundscape rows and write ``submission.csv``."""
    data_dir = resolve_data_dir()
    taxonomy_df = pd.read_csv(data_dir / "taxonomy.csv")
    sample_submission = pd.read_csv(data_dir / "sample_submission.csv")
    class_columns = class_columns_from_taxonomy(taxonomy_df)
    validate_sample_submission_columns(sample_submission, class_columns)

    checkpoint = torch.load(cfg.checkpoint_path, map_location="cpu")
    audio_cfg = _checkpoint_audio_config(checkpoint, cfg.audio)
    model_name = str(checkpoint.get("model_name", "tf_efficientnet_b0_ns"))
    model = BirdCLEFModel(model_name=model_name, num_classes=len(class_columns), pretrained=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    probabilities: list[list[float]] = []
    soundscape_cache: dict[str, torch.Tensor] = {}
    with torch.inference_mode():
        for row_id in sample_submission["row_id"].astype(str).tolist():
            parsed = parse_row_id(row_id)
            waveform = soundscape_cache.get(parsed.soundscape_id)
            if waveform is None:
                path = data_dir / "test_soundscapes" / f"{parsed.soundscape_id}.ogg"
                waveform = _load_soundscape(path, audio_cfg)
                soundscape_cache[parsed.soundscape_id] = waveform

            start = parsed.start_time_seconds * audio_cfg.sample_rate
            end = parsed.end_time_seconds * audio_cfg.sample_rate
            segment = crop_or_pad(
                waveform[:, start:end], audio_cfg.target_length, random_crop=False
            )
            mel = waveform_to_logmel(segment, audio_cfg).unsqueeze(0)
            score = model(mel).sigmoid().squeeze(0).cpu().tolist()
            probabilities.append(score)

    submission = build_submission_frame(sample_submission, class_columns, probabilities)
    if cfg.output_path.parent != Path("."):
        cfg.output_path.parent.mkdir(parents=True, exist_ok=True)
    submission.to_csv(cfg.output_path, index=False)
    return cfg.output_path
