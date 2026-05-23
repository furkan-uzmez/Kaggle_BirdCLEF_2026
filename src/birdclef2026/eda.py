"""Reproducible dataset profiling, class imbalance, soundscape label density,
audio duration/sample-rate summaries, and markdown/figure report writing."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402


def class_distribution_summary(train_df: pd.DataFrame) -> dict[str, Any]:
    """Return long-tail statistics for species recording counts."""
    counts = train_df["primary_label"].astype(str).value_counts()
    class_counts = train_df["class_name"].fillna("missing").astype(str).value_counts()
    return {
        "num_records": int(len(train_df)),
        "num_species": int(counts.shape[0]),
        "min_recordings_per_species": int(counts.min()),
        "max_recordings_per_species": int(counts.max()),
        "median_recordings_per_species": float(counts.median()),
        "class_name_counts": {str(k): int(v) for k, v in class_counts.items()},
    }


def collection_distribution(train_df: pd.DataFrame) -> dict[str, int]:
    """Count recordings by source collection (XC / iNat / missing)."""
    values = train_df["collection"].fillna("missing").astype(str).value_counts()
    return {str(k): int(v) for k, v in values.items()}


def soundscape_label_density(soundscape_labels: pd.DataFrame) -> dict[str, float | int]:
    """Compute label-density statistics per 5-second soundscape window."""

    def count_labels(value: object) -> int:
        return len([token for token in str(value).split(";") if token.strip()])

    label_counts = soundscape_labels["primary_label"].map(count_labels)
    return {
        "num_windows": int(len(soundscape_labels)),
        "num_soundscape_files": int(soundscape_labels["filename"].nunique()),
        "min_labels_per_window": int(label_counts.min()),
        "max_labels_per_window": int(label_counts.max()),
        "mean_labels_per_window": float(label_counts.mean()),
    }


def _ffprobe_audio_info(path: Path) -> dict[str, object]:
    """Extract sample rate, num_frames and duration via ffprobe (subprocess)."""
    result = subprocess.run(
        [
            "ffprobe",
            "-v",
            "quiet",
            "-print_format",
            "json",
            "-show_streams",
            str(path),
        ],
        capture_output=True,
        text=True,
        timeout=30,
    )
    data = json.loads(result.stdout)
    stream = data["streams"][0]
    sample_rate = int(stream["sample_rate"])
    duration = float(stream["duration"])
    num_frames = int(round(duration * sample_rate))
    return {
        "sample_rate": sample_rate,
        "num_frames": num_frames,
        "duration_seconds": duration,
    }


def sample_audio_metadata(
    train_df: pd.DataFrame,
    audio_root: Path,
    sample_size: int = 500,
    seed: int = 42,
) -> pd.DataFrame:
    """Sample train_audio files and collect duration / sample-rate metadata."""
    sample = train_df.sample(n=min(sample_size, len(train_df)), random_state=seed)
    records: list[dict[str, object]] = []
    for row in sample.itertuples(index=False):
        filename = str(row.filename)
        path = audio_root / filename
        try:
            info = _ffprobe_audio_info(path)
            records.append(
                {
                    "filename": filename,
                    "sample_rate": info["sample_rate"],
                    "num_frames": info["num_frames"],
                    "duration_seconds": info["duration_seconds"],
                    "ok": True,
                    "error": "",
                }
            )
        except Exception as exc:
            records.append(
                {
                    "filename": filename,
                    "sample_rate": 0,
                    "num_frames": 0,
                    "duration_seconds": 0.0,
                    "ok": False,
                    "error": str(exc),
                }
            )
    return pd.DataFrame.from_records(records)


def write_eda_report(
    train_df: pd.DataFrame,
    taxonomy_df: pd.DataFrame,
    soundscape_labels: pd.DataFrame,
    sample_submission: pd.DataFrame,
    audio_metadata: pd.DataFrame,
    output_dir: Path,
) -> Path:
    """Generate the reproducible EDA markdown report and figures."""
    figures_dir = output_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)

    # --- Class imbalance figure ---
    species_counts = train_df["primary_label"].astype(str).value_counts()
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.bar(range(len(species_counts)), species_counts.values)
    ax.set_title("Recordings per species sorted descending")
    ax.set_xlabel("Species rank")
    ax.set_ylabel("Recording count")
    fig.tight_layout()
    class_plot = figures_dir / "class_imbalance.png"
    fig.savefig(class_plot, dpi=150)
    plt.close(fig)

    # --- Duration distribution figure ---
    if not audio_metadata.empty:
        ok_audio = audio_metadata[audio_metadata["ok"]]
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.hist(ok_audio["duration_seconds"], bins=50)
        ax.axvline(5.0, color="red", linestyle="--", label="5 second window")
        ax.set_title("Sampled train_audio duration distribution")
        ax.set_xlabel("Duration seconds")
        ax.set_ylabel("File count")
        ax.legend()
        fig.tight_layout()
        duration_plot = figures_dir / "duration_distribution.png"
        fig.savefig(duration_plot, dpi=150)
        plt.close(fig)
    else:
        duration_plot = figures_dir / "duration_distribution.png"

    # --- Summary statistics ---
    class_summary = class_distribution_summary(train_df)
    label_density = soundscape_label_density(soundscape_labels)
    collection_counts = collection_distribution(train_df)

    # --- Write markdown report ---
    median_recordings = class_summary["median_recordings_per_species"]
    readable_files = int(audio_metadata["ok"].sum()) if not audio_metadata.empty else 0
    leakage_note = (
        "- Keep soundscape validation leakage-safe; do not manually label validation "
        "or hidden test rows."
    )

    report = output_dir / "birdclef_eda.md"
    report.write_text(
        "\n".join(
            [
                "# BirdCLEF 2026 EDA Report",
                "",
                "## Dataset Shapes",
                f"- train.csv rows: {len(train_df):,}",
                f"- taxonomy.csv rows/classes: {len(taxonomy_df):,}",
                f"- train_soundscapes_labels.csv rows: {len(soundscape_labels):,}",
                f"- sample_submission.csv shape: {sample_submission.shape}",
                "",
                "## Class Distribution",
                f"- species count: {class_summary['num_species']}",
                f"- min recordings/species: {class_summary['min_recordings_per_species']}",
                f"- median recordings/species: {median_recordings:.2f}",
                f"- max recordings/species: {class_summary['max_recordings_per_species']}",
                f"- biological class counts: {class_summary['class_name_counts']}",
                f"- class imbalance figure: `{class_plot}`",
                "",
                "## Source Collection Distribution",
                f"- collection counts: {collection_counts}",
                "",
                "## Soundscape Label Density",
                f"- labeled 5-second windows: {label_density['num_windows']}",
                f"- labeled soundscape files: {label_density['num_soundscape_files']}",
                f"- mean labels/window: {label_density['mean_labels_per_window']:.3f}",
                f"- max labels/window: {label_density['max_labels_per_window']}",
                "",
                "## Audio Metadata Sample",
                f"- sampled files: {len(audio_metadata):,}",
                f"- readable files: {readable_files:,}",
                f"- duration figure: `{duration_plot}`",
                "",
                "## Modeling Implications",
                "- Use taxonomy primary_label order for the 234 output columns.",
                "- Use 5-second windows for validation and inference to match submission rows.",
                "- Track long-tail species behavior separately from aggregate metrics.",
                leakage_note,
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    return report
