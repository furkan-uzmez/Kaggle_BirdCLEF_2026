"""Run the reproducible EDA report against local BirdCLEF data."""

from pathlib import Path

import pandas as pd

from birdclef2026.eda import sample_audio_metadata, write_eda_report
from birdclef2026.paths import resolve_data_dir


if __name__ == "__main__":
    data_dir = resolve_data_dir()
    train_df = pd.read_csv(data_dir / "train.csv")
    taxonomy_df = pd.read_csv(data_dir / "taxonomy.csv")
    soundscape_labels = pd.read_csv(data_dir / "train_soundscapes_labels.csv")
    sample_submission = pd.read_csv(data_dir / "sample_submission.csv")
    audio_metadata = sample_audio_metadata(
        train_df, data_dir / "train_audio", sample_size=500, seed=42
    )
    report = write_eda_report(
        train_df=train_df,
        taxonomy_df=taxonomy_df,
        soundscape_labels=soundscape_labels,
        sample_submission=sample_submission,
        audio_metadata=audio_metadata,
        output_dir=Path("reports/eda"),
    )
    audio_metadata.to_csv("reports/eda/audio_metadata_sample.csv", index=False)
    print(report)
