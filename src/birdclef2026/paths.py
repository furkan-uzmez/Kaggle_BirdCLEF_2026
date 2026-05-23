"""Project-root discovery and Kaggle/local input path resolution."""

from __future__ import annotations

from pathlib import Path


REQUIRED_DATA_FILES = (
    "train.csv",
    "taxonomy.csv",
    "train_soundscapes_labels.csv",
    "sample_submission.csv",
)


def project_root_from_file(path: Path | None = None) -> Path:
    """Walk up from *path* (default: cwd) until a project marker is found."""
    start = (path or Path.cwd()).resolve()
    for candidate in (start, *start.parents):
        if (candidate / ".git").exists() or (candidate / "pyproject.toml").exists():
            return candidate
    return start


def resolve_data_dir(
    project_root: Path | None = None,
    candidates: list[Path] | None = None,
) -> Path:
    """Return the first existing data directory from *candidates*."""
    root = (project_root or project_root_from_file()).resolve()
    search = candidates or [
        root / "birdclef-2026",
        Path("/kaggle/input/birdclef-2026"),
        Path("/kaggle/input/birdclef-2026-data"),
    ]
    for candidate in search:
        candidate = candidate.resolve()
        if candidate.exists() and all(
            (candidate / name).exists() for name in REQUIRED_DATA_FILES
        ):
            return candidate
        if candidate.exists() and not any(
            (candidate / name).exists() for name in REQUIRED_DATA_FILES
        ):
            return candidate
    formatted = "\n".join(f"- {p}" for p in search)
    raise FileNotFoundError(
        f"Could not resolve BirdCLEF data directory. Checked:\n{formatted}"
    )
