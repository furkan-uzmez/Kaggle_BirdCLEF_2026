# BirdCLEF 2026 Modular Baseline Pipeline Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Convert the current exploratory `main.ipynb` BirdCLEF workflow into a tested, reproducible Python package that can train a baseline audio model and generate Kaggle-compliant `submission.csv` offline.

**Architecture:** Keep notebook work as exploration/orchestration only; move reusable data contracts, audio preprocessing, dataset construction, model code, training, evaluation, and inference into focused `src/birdclef2026/` modules. Use strict file boundaries, config-driven paths, deterministic seeds, unit tests for pure logic, smoke tests for tensor/data contracts, and a Kaggle notebook export path that depends only on attached inputs and packaged artifacts.

**Tech Stack:** Python 3.11, uv, PyTorch, torchaudio, timm, numpy, pandas, scikit-learn, pytest, ruff, MLflow optional local tracking, Kaggle Code Competition CPU inference constraints.

---

## Source Context

- Existing exploratory notebook: `main.ipynb`
- Local Kaggle data directory: `birdclef-2026/` (gitignored)
- Current local data facts checked from CSV headers:
  - `birdclef-2026/train.csv`: 35,549 rows, 15 columns
  - `birdclef-2026/taxonomy.csv`: 234 rows, authoritative class list
  - `birdclef-2026/train_soundscapes_labels.csv`: 1,478 labeled 5-second windows
  - `birdclef-2026/sample_submission.csv`: `row_id` + 234 species columns
- Mandatory competition rules from `.agent/rules/`:
  - Submission must be created by a Kaggle Notebook, named exactly `submission.csv`.
  - Submitted notebook must run with internet disabled and CPU runtime <= 90 minutes.
  - Each row is a 5-second segment ending at the time encoded in `row_id`.
  - Output must include all rows and all 234 species probability columns in sample submission/taxonomy order.
  - Hidden test soundscapes are not locally visible before scoring.
  - Validation must handle classes with no positives and avoid leakage/manual labeling.

## File Structure Map

Create this focused package layout:

```text
/home/furkan/Projects/Kaggle_BirdCLEF_2026/
├── .python-version
├── pyproject.toml
├── src/birdclef2026/
│   ├── __init__.py
│   ├── config.py
│   ├── paths.py
│   ├── seed.py
│   ├── data_contract.py
│   ├── eda.py
│   ├── audio.py
│   ├── labels.py
│   ├── split.py
│   ├── dataset.py
│   ├── model.py
│   ├── metrics.py
│   ├── train.py
│   ├── infer.py
│   └── cli.py
├── tests/
│   ├── conftest.py
│   ├── fixtures/audio.py
│   ├── test_data_contract.py
│   ├── test_eda.py
│   ├── test_audio.py
│   ├── test_labels.py
│   ├── test_split.py
│   ├── test_dataset.py
│   ├── test_model.py
│   ├── test_metrics.py
│   └── test_infer.py
├── notebooks/
│   └── birdclef_2026_modular_baseline.py
├── configs/
│   └── baseline.yaml
├── scripts/
│   ├── run_eda.py
│   └── smoke_train.py
├── reports/
│   └── eda/
│       ├── .gitkeep
│       └── figures/
│           └── .gitkeep
├── artifacts/
│   └── .gitkeep
└── docs/superpowers/plans/2026-05-22-birdclef-modular-baseline-pipeline.md
```

Responsibility boundaries:

- `config.py`: typed runtime/training/inference configuration dataclasses.
- `paths.py`: project-root discovery and Kaggle/local input path resolution.
- `seed.py`: reproducibility setup before model/dataloader creation.
- `data_contract.py`: CSV schema checks, class-column order, `row_id` parsing.
- `eda.py`: reproducible dataset profiling, class imbalance summaries, soundscape label-density summaries, audio duration/sample-rate summaries, and markdown/figure report writing.
- `audio.py`: waveform load, mono conversion, resample, crop/pad, mel spectrogram.
- `labels.py`: single-label and semicolon multi-label target vectors.
- `split.py`: leakage-aware deterministic train/validation split helpers.
- `dataset.py`: PyTorch datasets for train audio and 5-second soundscape windows.
- `model.py`: EfficientNet baseline model and focal loss.
- `metrics.py`: competition-like macro ROC-AUC with skip-empty-class behavior.
- `train.py`: one-epoch/full training loop, validation loop, checkpoint writing.
- `infer.py`: hidden/public test soundscape inference and `submission.csv` writer.
- `cli.py`: `birdclef2026 smoke-train`, `birdclef2026 train`, `birdclef2026 infer` entry points.
- `notebooks/birdclef_2026_modular_baseline.py`: Jupytext-style notebook script that imports package modules instead of redefining production logic.

---

### Task 1: Initialize uv Python Project Metadata

**Objective:** Add reproducible Python project metadata without touching Kaggle data files.

**Files:**
- Create: `.python-version`
- Create: `pyproject.toml`
- Create: `src/birdclef2026/__init__.py`
- Create: `artifacts/.gitkeep`

- [ ] **Step 1: Write `.python-version`**

```text
3.11
```

- [ ] **Step 2: Write `pyproject.toml`**

```toml
[project]
name = "birdclef2026"
version = "0.1.0"
description = "Modular BirdCLEF 2026 audio classification baseline"
readme = "docs/kaggle/overview.md"
requires-python = ">=3.11,<3.12"
dependencies = [
    "numpy>=1.26",
    "pandas>=2.2",
    "matplotlib>=3.8",
    "scikit-learn>=1.4",
    "torch>=2.2",
    "torchaudio>=2.2",
    "timm>=1.0",
    "pyyaml>=6.0",
    "tqdm>=4.66",
]

[project.scripts]
birdclef2026 = "birdclef2026.cli:main"

[dependency-groups]
dev = [
    "pytest>=8.2",
    "ruff>=0.5",
    "mypy>=1.10",
    "jupytext>=1.16",
]
tracking = [
    "mlflow>=2.14",
]

[build-system]
requires = ["hatchling"]
build-backend = "hatchling.build"

[tool.hatch.build.targets.wheel]
packages = ["src/birdclef2026"]

[tool.ruff]
line-length = 100
target-version = "py311"

[tool.ruff.lint]
select = ["E", "F", "I", "B", "UP", "SIM"]

[tool.pytest.ini_options]
testpaths = ["tests"]
addopts = "-q"
```

- [ ] **Step 3: Write `src/birdclef2026/__init__.py`**

```python
"""BirdCLEF 2026 modular baseline package."""

__all__ = ["__version__"]
__version__ = "0.1.0"
```

- [ ] **Step 4: Create artifact sentinel**

```text
# artifacts/.gitkeep is intentionally empty.
```

- [ ] **Step 5: Verify dependency metadata**

Run:

```bash
cd /home/furkan/Projects/Kaggle_BirdCLEF_2026
uv lock
uv run python -c "import birdclef2026; print(birdclef2026.__version__)"
```

Expected:

```text
0.1.0
```

- [ ] **Step 6: Commit**

```bash
git add .python-version pyproject.toml src/birdclef2026/__init__.py artifacts/.gitkeep
git commit -m "chore: initialize birdclef package"
```

---

### Task 2: Add Configuration and Path Resolution

**Objective:** Replace hardcoded `/home/furkan/.../birdclef-2026` notebook paths with local/Kaggle-safe path resolution.

**Files:**
- Create: `src/birdclef2026/config.py`
- Create: `src/birdclef2026/paths.py`
- Create: `configs/baseline.yaml`
- Create: `tests/test_data_contract.py`

- [ ] **Step 1: Write failing tests for path/config behavior**

Add to `tests/test_data_contract.py`:

```python
from pathlib import Path

from birdclef2026.config import AudioConfig, InferenceConfig, TrainConfig
from birdclef2026.paths import resolve_data_dir


def test_default_config_matches_competition_window() -> None:
    audio = AudioConfig()
    assert audio.sample_rate == 32_000
    assert audio.duration_seconds == 5.0
    assert audio.target_length == 160_000
    assert audio.n_mels == 128
    assert audio.f_max == 14_000


def test_train_config_uses_taxonomy_for_num_classes() -> None:
    cfg = TrainConfig()
    assert cfg.num_classes == 234
    assert cfg.seed == 42
    assert cfg.batch_size > 0


def test_inference_config_outputs_submission_csv() -> None:
    cfg = InferenceConfig()
    assert cfg.output_path.name == "submission.csv"


def test_resolve_data_dir_prefers_existing_candidate(tmp_path: Path) -> None:
    data_dir = tmp_path / "birdclef-2026"
    data_dir.mkdir()
    resolved = resolve_data_dir(project_root=tmp_path, candidates=[data_dir])
    assert resolved == data_dir
```

- [ ] **Step 2: Run test to verify it fails**

Run:

```bash
cd /home/furkan/Projects/Kaggle_BirdCLEF_2026
uv run pytest tests/test_data_contract.py -q
```

Expected: FAIL because `birdclef2026.config` and `birdclef2026.paths` do not exist yet.

- [ ] **Step 3: Implement `config.py`**

```python
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class AudioConfig:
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
        return int(self.sample_rate * self.duration_seconds)


@dataclass(frozen=True)
class TrainConfig:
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
    num_classes: int = 234
    batch_size: int = 8
    checkpoint_path: Path = Path("artifacts/checkpoints/baseline.pt")
    output_path: Path = Path("submission.csv")
    audio: AudioConfig = field(default_factory=AudioConfig)
```

- [ ] **Step 4: Implement `paths.py`**

```python
from __future__ import annotations

from pathlib import Path


REQUIRED_DATA_FILES = (
    "train.csv",
    "taxonomy.csv",
    "train_soundscapes_labels.csv",
    "sample_submission.csv",
)


def project_root_from_file(path: Path | None = None) -> Path:
    start = (path or Path.cwd()).resolve()
    for candidate in (start, *start.parents):
        if (candidate / ".git").exists() or (candidate / "pyproject.toml").exists():
            return candidate
    return start


def resolve_data_dir(
    project_root: Path | None = None,
    candidates: list[Path] | None = None,
) -> Path:
    root = (project_root or project_root_from_file()).resolve()
    search = candidates or [
        root / "birdclef-2026",
        Path("/kaggle/input/birdclef-2026"),
        Path("/kaggle/input/birdclef-2026-data"),
    ]
    for candidate in search:
        candidate = candidate.resolve()
        if candidate.exists() and all((candidate / name).exists() for name in REQUIRED_DATA_FILES):
            return candidate
        if candidate.exists() and not any((candidate / name).exists() for name in REQUIRED_DATA_FILES):
            return candidate
    formatted = "\n".join(f"- {p}" for p in search)
    raise FileNotFoundError(f"Could not resolve BirdCLEF data directory. Checked:\n{formatted}")
```

- [ ] **Step 5: Write `configs/baseline.yaml`**

```yaml
seed: 42
num_classes: 234
model_name: tf_efficientnet_b0_ns
valid_fraction: 0.15
audio:
  sample_rate: 32000
  duration_seconds: 5.0
  n_fft: 1024
  hop_length: 512
  n_mels: 128
  f_min: 50
  f_max: 14000
  top_db: 80
train:
  epochs: 3
  batch_size: 16
  smoke_batch_size: 4
  num_workers: 4
  smoke_num_workers: 0
  learning_rate: 0.0001
  weight_decay: 0.0001
inference:
  batch_size: 8
  checkpoint_path: artifacts/checkpoints/baseline.pt
  output_path: submission.csv
```

- [ ] **Step 6: Run tests to verify pass**

Run:

```bash
uv run pytest tests/test_data_contract.py -q
```

Expected: `4 passed`.

- [ ] **Step 7: Commit**

```bash
git add src/birdclef2026/config.py src/birdclef2026/paths.py configs/baseline.yaml tests/test_data_contract.py
git commit -m "feat: add birdclef config and path resolution"
```

---

### Task 3: Encode Data Contract and Submission Column Rules

**Objective:** Protect Kaggle schema requirements with executable checks.

**Files:**
- Modify: `src/birdclef2026/data_contract.py`
- Modify: `tests/test_data_contract.py`

- [ ] **Step 1: Add failing tests for CSV contracts and row IDs**

Append to `tests/test_data_contract.py`:

```python
import pandas as pd

from birdclef2026.data_contract import (
    class_columns_from_taxonomy,
    parse_row_id,
    validate_sample_submission_columns,
)


def test_class_columns_follow_taxonomy_order() -> None:
    taxonomy = pd.DataFrame({"primary_label": ["b", "a", "c"]})
    assert class_columns_from_taxonomy(taxonomy) == ["b", "a", "c"]


def test_validate_sample_submission_columns_accepts_exact_order() -> None:
    sample = pd.DataFrame(columns=["row_id", "b", "a", "c"])
    validate_sample_submission_columns(sample, ["b", "a", "c"])


def test_validate_sample_submission_columns_rejects_reordered_columns() -> None:
    sample = pd.DataFrame(columns=["row_id", "a", "b", "c"])
    try:
        validate_sample_submission_columns(sample, ["b", "a", "c"])
    except ValueError as exc:
        assert "sample_submission columns" in str(exc)
    else:
        raise AssertionError("reordered columns must fail")


def test_parse_row_id_extracts_soundscape_and_end_time() -> None:
    parsed = parse_row_id("BC2026_Test_0001_S05_20250227_010002_10")
    assert parsed.soundscape_id == "BC2026_Test_0001_S05_20250227_010002"
    assert parsed.end_time_seconds == 10
    assert parsed.start_time_seconds == 5
```

- [ ] **Step 2: Run test to verify it fails**

Run:

```bash
uv run pytest tests/test_data_contract.py -q
```

Expected: FAIL because `birdclef2026.data_contract` does not exist.

- [ ] **Step 3: Implement `data_contract.py`**

```python
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class ParsedRowId:
    row_id: str
    soundscape_id: str
    end_time_seconds: int

    @property
    def start_time_seconds(self) -> int:
        return self.end_time_seconds - 5


def class_columns_from_taxonomy(taxonomy: pd.DataFrame) -> list[str]:
    if "primary_label" not in taxonomy.columns:
        raise ValueError("taxonomy.csv must contain primary_label")
    labels = taxonomy["primary_label"].astype(str).tolist()
    if len(labels) != 234:
        raise ValueError(f"taxonomy.csv must define 234 classes, found {len(labels)}")
    if len(set(labels)) != len(labels):
        raise ValueError("taxonomy.csv primary_label values must be unique")
    return labels


def validate_sample_submission_columns(sample_submission: pd.DataFrame, class_columns: list[str]) -> None:
    expected = ["row_id", *class_columns]
    actual = sample_submission.columns.astype(str).tolist()
    if actual != expected:
        raise ValueError(
            "sample_submission columns do not match expected row_id + taxonomy primary_label order"
        )


def parse_row_id(row_id: str) -> ParsedRowId:
    prefix, raw_end = row_id.rsplit("_", 1)
    end_time_seconds = int(raw_end)
    if end_time_seconds <= 0 or end_time_seconds % 5 != 0:
        raise ValueError(f"row_id end time must be a positive 5-second boundary: {row_id}")
    return ParsedRowId(row_id=row_id, soundscape_id=prefix, end_time_seconds=end_time_seconds)
```

- [ ] **Step 4: Update the first `test_class_columns_follow_taxonomy_order` test data**

Because production requires exactly 234 taxonomy labels, replace that test body with:

```python
def test_class_columns_follow_taxonomy_order() -> None:
    labels = [f"sp{i:03d}" for i in range(234)]
    taxonomy = pd.DataFrame({"primary_label": labels})
    assert class_columns_from_taxonomy(taxonomy) == labels
```

- [ ] **Step 5: Run tests to verify pass**

Run:

```bash
uv run pytest tests/test_data_contract.py -q
```

Expected: all tests in `tests/test_data_contract.py` pass.

- [ ] **Step 6: Commit**

```bash
git add src/birdclef2026/data_contract.py tests/test_data_contract.py
git commit -m "feat: enforce birdclef data contract"
```

---


### Task 4: Add Reproducible EDA Report

**Objective:** Create a repeatable EDA step that profiles BirdCLEF metadata, class imbalance, audio duration/sample-rate behavior, and soundscape label density before modeling decisions.

**Files:**
- Create: `src/birdclef2026/eda.py`
- Create: `tests/test_eda.py`
- Create: `scripts/run_eda.py`
- Create: `reports/eda/.gitkeep`
- Create: `reports/eda/figures/.gitkeep`

- [ ] **Step 1: Write failing EDA tests**

Add to `tests/test_eda.py`:

```python
import pandas as pd

from birdclef2026.eda import (
    class_distribution_summary,
    collection_distribution,
    soundscape_label_density,
)


def test_class_distribution_summary_reports_long_tail_stats() -> None:
    train = pd.DataFrame(
        {
            "primary_label": ["a", "a", "b", "c", "c", "c"],
            "class_name": ["Aves", "Aves", "Insecta", "Aves", "Aves", "Aves"],
        }
    )
    summary = class_distribution_summary(train)
    assert summary["num_records"] == 6
    assert summary["num_species"] == 3
    assert summary["min_recordings_per_species"] == 1
    assert summary["max_recordings_per_species"] == 3
    assert summary["median_recordings_per_species"] == 2.0
    assert summary["class_name_counts"] == {"Aves": 5, "Insecta": 1}


def test_soundscape_label_density_counts_semicolon_labels() -> None:
    labels = pd.DataFrame(
        {
            "filename": ["s1.ogg", "s1.ogg", "s2.ogg"],
            "primary_label": ["a;b;c", "a", ""],
        }
    )
    density = soundscape_label_density(labels)
    assert density["num_windows"] == 3
    assert density["num_soundscape_files"] == 2
    assert density["min_labels_per_window"] == 0
    assert density["max_labels_per_window"] == 3
    assert density["mean_labels_per_window"] == 4 / 3


def test_collection_distribution_handles_missing_values() -> None:
    train = pd.DataFrame({"collection": ["XC", "iNat", "XC", None]})
    assert collection_distribution(train) == {"XC": 2, "iNat": 1, "missing": 1}
```

- [ ] **Step 2: Run test to verify it fails**

Run:

```bash
cd /home/furkan/Projects/Kaggle_BirdCLEF_2026
uv run pytest tests/test_eda.py -q
```

Expected: FAIL because `birdclef2026.eda` does not exist.

- [ ] **Step 3: Implement `eda.py`**

```python
from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import pandas as pd
import torchaudio


def class_distribution_summary(train_df: pd.DataFrame) -> dict[str, Any]:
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
    values = train_df["collection"].fillna("missing").astype(str).value_counts()
    return {str(k): int(v) for k, v in values.items()}


def soundscape_label_density(soundscape_labels: pd.DataFrame) -> dict[str, float | int]:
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


def sample_audio_metadata(
    train_df: pd.DataFrame,
    audio_root: Path,
    sample_size: int = 500,
    seed: int = 42,
) -> pd.DataFrame:
    sample = train_df.sample(n=min(sample_size, len(train_df)), random_state=seed)
    records: list[dict[str, object]] = []
    for row in sample.itertuples(index=False):
        filename = str(getattr(row, "filename"))
        path = audio_root / filename
        try:
            info = torchaudio.info(str(path))
            duration = info.num_frames / info.sample_rate
            records.append(
                {
                    "filename": filename,
                    "sample_rate": int(info.sample_rate),
                    "num_frames": int(info.num_frames),
                    "duration_seconds": float(duration),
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
    figures_dir = output_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)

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

    class_summary = class_distribution_summary(train_df)
    label_density = soundscape_label_density(soundscape_labels)
    collection_counts = collection_distribution(train_df)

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
                f"- median recordings/species: {class_summary['median_recordings_per_species']:.2f}",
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
                f"- readable files: {int(audio_metadata['ok'].sum()) if not audio_metadata.empty else 0:,}",
                f"- duration figure: `{duration_plot}`",
                "",
                "## Modeling Implications",
                "- Use taxonomy primary_label order for the 234 output columns.",
                "- Use 5-second windows for validation and inference to match submission rows.",
                "- Track long-tail species behavior separately from aggregate metrics.",
                "- Keep soundscape validation leakage-safe; do not manually label validation or hidden test rows.",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    return report
```

- [ ] **Step 4: Implement `scripts/run_eda.py`**

```python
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
    audio_metadata = sample_audio_metadata(train_df, data_dir / "train_audio", sample_size=500, seed=42)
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
```

- [ ] **Step 5: Create report directory sentinels**

```text
# reports/eda/.gitkeep is intentionally empty.
# reports/eda/figures/.gitkeep is intentionally empty.
```

- [ ] **Step 6: Run tests to verify pass**

Run:

```bash
uv run pytest tests/test_eda.py -q
```

Expected: `3 passed`.

- [ ] **Step 7: Run local EDA report generation**

Run:

```bash
uv run python scripts/run_eda.py
```

Expected output includes:

```text
reports/eda/birdclef_eda.md
```

Expected generated files:

```text
reports/eda/birdclef_eda.md
reports/eda/audio_metadata_sample.csv
reports/eda/figures/class_imbalance.png
reports/eda/figures/duration_distribution.png
```

- [ ] **Step 8: Commit**

```bash
git add src/birdclef2026/eda.py tests/test_eda.py scripts/run_eda.py reports/eda/.gitkeep reports/eda/figures/.gitkeep pyproject.toml
git commit -m "feat: add reproducible birdclef eda report"
```

---

### Task 5: Add Audio Loading and Mel-Spectrogram Utilities

**Objective:** Move waveform preprocessing from notebook cells into tested reusable functions.

**Files:**
- Create: `src/birdclef2026/audio.py`
- Create: `tests/fixtures/audio.py`
- Create: `tests/test_audio.py`

- [x] **Step 1: Write deterministic audio fixture helper**

Add to `tests/fixtures/audio.py`:

```python
from __future__ import annotations

import torch


def sine_wave(sample_rate: int = 32_000, seconds: float = 0.25, freq_hz: float = 440.0) -> torch.Tensor:
    t = torch.arange(int(sample_rate * seconds), dtype=torch.float32) / sample_rate
    return torch.sin(2 * torch.pi * freq_hz * t).unsqueeze(0)
```

- [x] **Step 2: Write failing tests for crop/pad and mel shape**

Add to `tests/test_audio.py`:

```python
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
```

- [x] **Step 3: Run test to verify it fails**

Run:

```bash
uv run pytest tests/test_audio.py -q
```

Expected: FAIL because `birdclef2026.audio` does not exist.

- [x] **Step 4: Implement `audio.py`**

```python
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
        raise ValueError(f"waveform must have shape (channels, samples), got {tuple(waveform.shape)}")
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
    mel = (mel - mel.mean()) / (mel.std().clamp_min(1e-6))
    return mel.repeat(3, 1, 1)
```

- [x] **Step 5: Run tests to verify pass**

Run:

```bash
uv run pytest tests/test_audio.py -q
```

Expected: `4 passed`.

- [ ] **Step 6: Commit**

```bash
git add src/birdclef2026/audio.py tests/fixtures/audio.py tests/test_audio.py
git commit -m "feat: add audio preprocessing utilities"
```

---

### Task 6: Add Label Encoding for Train Clips and Soundscape Windows

**Objective:** Support both single-label train audio and semicolon-separated multi-label soundscape rows.

**Files:**
- Create: `src/birdclef2026/labels.py`
- Create: `tests/test_labels.py`

- [x] **Step 1: Write failing tests**

Add to `tests/test_labels.py`:

```python
import torch

from birdclef2026.labels import encode_multilabel, encode_primary_label, make_label_index


def test_make_label_index_preserves_order() -> None:
    label2idx = make_label_index(["b", "a", "c"])
    assert label2idx == {"b": 0, "a": 1, "c": 2}


def test_encode_primary_label_sets_one_position() -> None:
    label = encode_primary_label("a", {"b": 0, "a": 1, "c": 2})
    assert torch.equal(label, torch.tensor([0.0, 1.0, 0.0]))


def test_encode_multilabel_splits_semicolon_values() -> None:
    label = encode_multilabel("b;c", {"b": 0, "a": 1, "c": 2})
    assert torch.equal(label, torch.tensor([1.0, 0.0, 1.0]))


def test_encode_multilabel_ignores_empty_tokens() -> None:
    label = encode_multilabel("b; ;", {"b": 0, "a": 1, "c": 2})
    assert torch.equal(label, torch.tensor([1.0, 0.0, 0.0]))
```

- [x] **Step 2: Run test to verify it fails**

Run:

```bash
uv run pytest tests/test_labels.py -q
```

Expected: FAIL because `birdclef2026.labels` does not exist.

- [x] **Step 3: Implement `labels.py`**

```python
from __future__ import annotations

import torch


def make_label_index(class_columns: list[str]) -> dict[str, int]:
    return {str(label): idx for idx, label in enumerate(class_columns)}


def encode_primary_label(primary_label: str, label2idx: dict[str, int]) -> torch.Tensor:
    target = torch.zeros(len(label2idx), dtype=torch.float32)
    target[label2idx[str(primary_label)]] = 1.0
    return target


def encode_multilabel(primary_label_field: str, label2idx: dict[str, int]) -> torch.Tensor:
    target = torch.zeros(len(label2idx), dtype=torch.float32)
    for raw_token in str(primary_label_field).split(";"):
        token = raw_token.strip()
        if token and token in label2idx:
            target[label2idx[token]] = 1.0
    return target
```

- [x] **Step 4: Run tests to verify pass**

Run:

```bash
uv run pytest tests/test_labels.py -q
```

Expected: `4 passed`.

- [ ] **Step 5: Commit**

```bash
git add src/birdclef2026/labels.py tests/test_labels.py
git commit -m "feat: add label encoders"
```

---

### Task 7: Add Deterministic Split and Seed Helpers

**Objective:** Make validation and smoke training reproducible while avoiding single-record class stratification failures.

**Files:**
- Create: `src/birdclef2026/seed.py`
- Create: `src/birdclef2026/split.py`
- Create: `tests/test_split.py`

- [x] **Step 1: Write failing tests**

Add to `tests/test_split.py`:

```python
import pandas as pd

from birdclef2026.split import stratified_split_keep_singletons_in_train


def test_stratified_split_keeps_singleton_labels_in_train() -> None:
    df = pd.DataFrame(
        {
            "filename": ["a.ogg", "b.ogg", "c.ogg", "d.ogg", "e.ogg"],
            "primary_label": ["x", "x", "y", "y", "z"],
        }
    )
    train_df, val_df = stratified_split_keep_singletons_in_train(
        df,
        label_col="primary_label",
        valid_fraction=0.5,
        seed=42,
    )
    assert "z" in set(train_df["primary_label"])
    assert "z" not in set(val_df["primary_label"])
    assert len(train_df) + len(val_df) == len(df)
```

- [x] **Step 2: Run test to verify it fails**

Run:

```bash
uv run pytest tests/test_split.py -q
```

Expected: FAIL because `birdclef2026.split` does not exist.

- [x] **Step 3: Implement `seed.py`**

```python
from __future__ import annotations

import os
import random
import warnings

import numpy as np
import torch


def set_reproducibility(seed: int = 42, deterministic: bool = True) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":16:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = deterministic
    if deterministic:
        try:
            torch.use_deterministic_algorithms(True, warn_only=True)
        except TypeError:
            warnings.warn("Installed torch does not support warn_only deterministic mode.")
            torch.use_deterministic_algorithms(True)
```

- [x] **Step 4: Implement `split.py`**

```python
from __future__ import annotations

import pandas as pd
from sklearn.model_selection import train_test_split


def stratified_split_keep_singletons_in_train(
    df: pd.DataFrame,
    label_col: str,
    valid_fraction: float,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    label_counts = df[label_col].astype(str).value_counts()
    singleton_labels = set(label_counts[label_counts < 2].index)
    singleton_df = df[df[label_col].astype(str).isin(singleton_labels)].copy()
    split_df = df[~df[label_col].astype(str).isin(singleton_labels)].copy()
    if split_df.empty:
        return df.copy().reset_index(drop=True), df.iloc[0:0].copy().reset_index(drop=True)
    train_df, val_df = train_test_split(
        split_df,
        test_size=valid_fraction,
        random_state=seed,
        stratify=split_df[label_col].astype(str),
    )
    train_df = pd.concat([train_df, singleton_df], ignore_index=True)
    return train_df.reset_index(drop=True), val_df.reset_index(drop=True)
```

- [x] **Step 5: Run tests to verify pass**

Run:

```bash
uv run pytest tests/test_split.py -q
```

Expected: focused split/seed tests pass (`3 passed` in implementation).

- [ ] **Step 6: Commit**

```bash
git add src/birdclef2026/seed.py src/birdclef2026/split.py tests/test_split.py
git commit -m "feat: add deterministic split helpers"
```

---

### Task 8: Add PyTorch Dataset Classes

**Objective:** Provide testable datasets for short train clips and 5-second soundscape windows.

**Files:**
- Create: `src/birdclef2026/dataset.py`
- Create: `tests/test_dataset.py`

- [x] **Step 1: Write failing dataset tests using monkeypatched audio loading**

Add to `tests/test_dataset.py`:

```python
from pathlib import Path

import pandas as pd
import torch

from birdclef2026.config import AudioConfig
from birdclef2026.dataset import TrainAudioDataset


def test_train_audio_dataset_returns_mel_and_label(monkeypatch) -> None:
    def fake_load_waveform(path: Path, cfg: AudioConfig, random_crop: bool) -> torch.Tensor:
        assert path.name == "clip.ogg"
        return torch.ones(1, cfg.target_length)

    def fake_waveform_to_logmel(waveform: torch.Tensor, cfg: AudioConfig) -> torch.Tensor:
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
    assert mel.shape == (3, 128, 10)
    assert target.tolist() == [1.0, 0.0]
```

- [x] **Step 2: Run test to verify it fails**

Run:

```bash
uv run pytest tests/test_dataset.py -q
```

Observed: FAIL with `ModuleNotFoundError: No module named 'birdclef2026.dataset'` before implementation.

- [x] **Step 3: Implement `dataset.py`**

```python
from __future__ import annotations

from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import Dataset

from birdclef2026.audio import load_waveform, waveform_to_logmel
from birdclef2026.config import AudioConfig
from birdclef2026.labels import encode_primary_label


class TrainAudioDataset(Dataset):
    def __init__(
        self,
        df: pd.DataFrame,
        audio_root: Path,
        label2idx: dict[str, int],
        cfg: AudioConfig,
        is_train: bool,
    ) -> None:
        self.df = df.reset_index(drop=True)
        self.audio_root = audio_root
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
```

- [x] **Step 4: Run tests to verify pass**

Run:

```bash
uv run pytest tests/test_dataset.py -q
```

Observed: `2 passed`. Implementation covers `TrainAudioDataset` plus `SoundscapeWindowDataset` for labeled 5-second soundscape windows; full pytest passed (`24 passed`). Task-scoped ruff passed for `src/birdclef2026/dataset.py` and `tests/test_dataset.py`. Full-project ruff still has pre-existing unrelated `main.ipynb`, `eda.py`, `paths.py`, and `scripts/run_eda.py` findings.

- [ ] **Step 5: Commit**

```bash
git add src/birdclef2026/dataset.py tests/test_dataset.py
git commit -m "feat: add train audio dataset"
```

---

### Task 9: Add Model and Loss Module

**Objective:** Move EfficientNet baseline and focal loss from notebook into package code.

**Files:**
- Create: `src/birdclef2026/model.py`
- Create: `tests/test_model.py`

- [x] **Step 1: Write failing tests for logits and loss scalar**

Add to `tests/test_model.py`:

```python
import torch

from birdclef2026.model import BirdCLEFModel, FocalLoss


def test_focal_loss_returns_scalar() -> None:
    loss_fn = FocalLoss(alpha=0.25, gamma=2.0)
    logits = torch.zeros(2, 3)
    targets = torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 1.0]])
    loss = loss_fn(logits, targets)
    assert loss.ndim == 0
    assert loss.item() > 0


def test_model_forward_returns_num_class_logits() -> None:
    model = BirdCLEFModel(model_name="resnet18", num_classes=5, pretrained=False)
    x = torch.randn(2, 3, 128, 64)
    with torch.no_grad():
        logits = model(x)
    assert logits.shape == (2, 5)
```

- [x] **Step 2: Run test to verify it fails**

Run:

```bash
uv run pytest tests/test_model.py -q
```

Observed: FAIL with `ModuleNotFoundError: No module named 'birdclef2026.model'` before implementation.

- [x] **Step 3: Implement `model.py`**

```python
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
import timm


class FocalLoss(nn.Module):
    def __init__(self, alpha: float = 0.25, gamma: float = 2.0) -> None:
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        bce = F.binary_cross_entropy_with_logits(inputs, targets, reduction="none")
        pt = torch.exp(-bce)
        focal = self.alpha * (1 - pt) ** self.gamma * bce
        return focal.mean()


class BirdCLEFModel(nn.Module):
    def __init__(
        self,
        model_name: str = "tf_efficientnet_b0_ns",
        num_classes: int = 234,
        pretrained: bool = True,
    ) -> None:
        super().__init__()
        self.backbone = timm.create_model(
            model_name,
            pretrained=pretrained,
            num_classes=0,
            in_chans=3,
        )
        self.feat_dim = int(self.backbone.num_features)
        self.classifier = nn.Linear(self.feat_dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.backbone.forward_features(x)
        if features.ndim == 4:
            features = features.mean(dim=(2, 3))
        return self.classifier(features)
```

- [x] **Step 4: Run tests to verify pass**

Run:

```bash
uv run pytest tests/test_model.py -q
```

Observed: `2 passed`. Full pytest passed (`26 passed`). Task-scoped ruff passed for `src/birdclef2026/model.py` and `tests/test_model.py`.

- [ ] **Step 5: Commit**

```bash
git add src/birdclef2026/model.py tests/test_model.py
git commit -m "feat: add baseline model and focal loss"
```

---

### Task 10: Add Competition-Like Macro ROC-AUC Metric

**Objective:** Validate using the official skip-empty-class behavior instead of leaderboard-only feedback.

**Files:**
- Create: `src/birdclef2026/metrics.py`
- Create: `tests/test_metrics.py`

- [x] **Step 1: Write failing metric tests**

Add to `tests/test_metrics.py`:

```python
import numpy as np

from birdclef2026.metrics import macro_roc_auc_skip_empty


def test_macro_roc_auc_skips_classes_with_no_positive_labels() -> None:
    y_true = np.array(
        [
            [1, 0, 0],
            [0, 0, 0],
            [1, 0, 0],
            [0, 0, 0],
        ]
    )
    y_score = np.array(
        [
            [0.9, 0.1, 0.2],
            [0.2, 0.8, 0.4],
            [0.7, 0.2, 0.6],
            [0.1, 0.3, 0.5],
        ]
    )
    result = macro_roc_auc_skip_empty(y_true, y_score)
    assert result == 1.0


def test_macro_roc_auc_returns_nan_when_all_classes_empty() -> None:
    y_true = np.zeros((2, 3))
    y_score = np.full((2, 3), 0.5)
    assert np.isnan(macro_roc_auc_skip_empty(y_true, y_score))
```

- [x] **Step 2: Run test to verify it fails**

Run:

```bash
uv run pytest tests/test_metrics.py -q
```

Observed: FAIL with `ModuleNotFoundError: No module named 'birdclef2026.metrics'` before implementation.

- [x] **Step 3: Implement `metrics.py`**

```python
from __future__ import annotations

import numpy as np
from sklearn.metrics import roc_auc_score


def macro_roc_auc_skip_empty(y_true: np.ndarray, y_score: np.ndarray) -> float:
    if y_true.shape != y_score.shape:
        raise ValueError(f"shape mismatch: y_true={y_true.shape}, y_score={y_score.shape}")
    aucs: list[float] = []
    for class_idx in range(y_true.shape[1]):
        class_true = y_true[:, class_idx]
        if class_true.sum() == 0:
            continue
        if class_true.sum() == len(class_true):
            continue
        aucs.append(float(roc_auc_score(class_true, y_score[:, class_idx])))
    if not aucs:
        return float("nan")
    return float(np.mean(aucs))
```

- [x] **Step 4: Run tests to verify pass**

Run:

```bash
uv run pytest tests/test_metrics.py -q
uv run pytest -q
uv run ruff check src/birdclef2026/metrics.py tests/test_metrics.py
```

Observed: focused metric tests passed (`2 passed`), full pytest passed (`28 passed`), and task-scoped ruff passed.

- [ ] **Step 5: Commit**

```bash
git add src/birdclef2026/metrics.py tests/test_metrics.py
git commit -m "feat: add birdclef validation metric"
```

---

### Task 11: Add Training Loop and Smoke Training Script

**Objective:** Train and validate the baseline from package modules, then write a reloadable checkpoint.

**Files:**
- Create: `src/birdclef2026/train.py`
- Create: `scripts/smoke_train.py`

- [x] **Step 1: Implement `train.py` with explicit scalar logging boundaries**

```python
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from birdclef2026.config import TrainConfig
from birdclef2026.data_contract import class_columns_from_taxonomy
from birdclef2026.dataset import TrainAudioDataset
from birdclef2026.labels import make_label_index
from birdclef2026.metrics import macro_roc_auc_skip_empty
from birdclef2026.model import BirdCLEFModel, FocalLoss
from birdclef2026.paths import resolve_data_dir
from birdclef2026.seed import set_reproducibility
from birdclef2026.split import stratified_split_keep_singletons_in_train


def train_one_epoch(
    model: torch.nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    loss_fn: torch.nn.Module,
    device: torch.device,
) -> float:
    model.train()
    losses: list[float] = []
    for mel, target in tqdm(loader, desc="train", leave=False):
        mel = mel.to(device)
        target = target.to(device)
        optimizer.zero_grad(set_to_none=True)
        logits = model(mel)
        loss = loss_fn(logits, target)
        loss.backward()
        optimizer.step()
        losses.append(float(loss.detach().cpu().item()))
    return float(np.mean(losses)) if losses else float("nan")


def validate(
    model: torch.nn.Module,
    loader: DataLoader,
    loss_fn: torch.nn.Module,
    device: torch.device,
) -> dict[str, float]:
    model.eval()
    losses: list[float] = []
    targets: list[np.ndarray] = []
    scores: list[np.ndarray] = []
    with torch.no_grad():
        for mel, target in tqdm(loader, desc="valid", leave=False):
            mel = mel.to(device)
            target = target.to(device)
            logits = model(mel)
            loss = loss_fn(logits, target)
            losses.append(float(loss.detach().cpu().item()))
            targets.append(target.detach().cpu().numpy())
            scores.append(torch.sigmoid(logits).detach().cpu().numpy())
    y_true = np.concatenate(targets, axis=0) if targets else np.zeros((0, 0))
    y_score = np.concatenate(scores, axis=0) if scores else np.zeros((0, 0))
    auc = macro_roc_auc_skip_empty(y_true, y_score) if y_true.size else float("nan")
    return {"loss": float(np.mean(losses)) if losses else float("nan"), "macro_auc": auc}


def run_training(cfg: TrainConfig, smoke: bool = False) -> Path:
    set_reproducibility(cfg.seed)
    data_dir = resolve_data_dir()
    train_df = pd.read_csv(data_dir / "train.csv")
    taxonomy_df = pd.read_csv(data_dir / "taxonomy.csv")
    class_columns = class_columns_from_taxonomy(taxonomy_df)
    label2idx = make_label_index(class_columns)
    train_df = train_df[train_df["filename"].map(lambda name: (data_dir / "train_audio" / str(name)).exists())]
    train_split, val_split = stratified_split_keep_singletons_in_train(
        train_df,
        label_col="primary_label",
        valid_fraction=cfg.valid_fraction,
        seed=cfg.seed,
    )
    if smoke:
        train_split = train_split.sample(n=min(16, len(train_split)), random_state=cfg.seed)
        val_split = val_split.sample(n=min(8, len(val_split)), random_state=cfg.seed)
    batch_size = cfg.smoke_batch_size if smoke else cfg.batch_size
    num_workers = cfg.smoke_num_workers if smoke else cfg.num_workers
    train_ds = TrainAudioDataset(train_split, data_dir / "train_audio", label2idx, cfg.audio, is_train=True)
    val_ds = TrainAudioDataset(val_split, data_dir / "train_audio", label2idx, cfg.audio, is_train=False)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    device = torch.device("cuda" if torch.cuda.is_available() and not smoke else "cpu")
    model = BirdCLEFModel(cfg.model_name, cfg.num_classes, pretrained=not smoke).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
    loss_fn = FocalLoss()
    epochs = 1 if smoke else cfg.epochs
    last_metrics = {"loss": float("nan"), "macro_auc": float("nan")}
    for epoch in range(epochs):
        train_loss = train_one_epoch(model, train_loader, optimizer, loss_fn, device)
        last_metrics = validate(model, val_loader, loss_fn, device)
        print(f"epoch={epoch + 1} train_loss={train_loss:.5f} val_loss={last_metrics['loss']:.5f} val_auc={last_metrics['macro_auc']:.5f}")
    cfg.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = cfg.checkpoint_dir / ("smoke.pt" if smoke else "baseline.pt")
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "model_name": cfg.model_name,
            "num_classes": cfg.num_classes,
            "class_columns": class_columns,
            "audio_config": cfg.audio.__dict__,
            "metrics": last_metrics,
        },
        checkpoint_path,
    )
    return checkpoint_path
```

- [x] **Step 2: Implement `scripts/smoke_train.py`**

```python
from birdclef2026.config import TrainConfig
from birdclef2026.train import run_training


if __name__ == "__main__":
    path = run_training(TrainConfig(), smoke=True)
    print(path)
```

- [x] **Step 3: Run smoke training**

Run:

```bash
cd /home/furkan/Projects/Kaggle_BirdCLEF_2026
uv run python scripts/smoke_train.py
```

Expected:

```text
artifacts/checkpoints/smoke.pt
```

The exact loss/AUC values may differ by installed torch/timm versions, but the command must exit with status 0 and create `artifacts/checkpoints/smoke.pt`.

- [ ] **Step 4: Commit**

```bash
git add src/birdclef2026/train.py scripts/smoke_train.py
git commit -m "feat: add baseline training loop"
```

---

### Task 12: Add Inference and Submission Writer

**Objective:** Generate a Kaggle-compliant `submission.csv` from public/hidden `test_soundscapes/` rows and checkpoint probabilities.

**Files:**
- Create: `src/birdclef2026/infer.py`
- Create: `tests/test_infer.py`

- [ ] **Step 1: Write failing tests for submission schema**

Add to `tests/test_infer.py`:

```python
import pandas as pd

from birdclef2026.infer import build_submission_frame


def test_build_submission_frame_preserves_sample_columns() -> None:
    sample = pd.DataFrame({"row_id": ["row_5", "row_10"], "a": [0.0, 0.0], "b": [0.0, 0.0]})
    probabilities = [[0.2, 0.8], [0.3, 0.7]]
    out = build_submission_frame(sample, ["a", "b"], probabilities)
    assert out.columns.tolist() == ["row_id", "a", "b"]
    assert out["row_id"].tolist() == ["row_5", "row_10"]
    assert out[["a", "b"]].to_numpy().tolist() == probabilities
```

- [ ] **Step 2: Run test to verify it fails**

Run:

```bash
uv run pytest tests/test_infer.py -q
```

Expected: FAIL because `birdclef2026.infer` does not exist.

- [ ] **Step 3: Implement `infer.py`**

```python
from __future__ import annotations

from pathlib import Path
from typing import Sequence

import pandas as pd
import torch

from birdclef2026.audio import crop_or_pad, mono, waveform_to_logmel
from birdclef2026.config import AudioConfig, InferenceConfig
from birdclef2026.data_contract import class_columns_from_taxonomy, parse_row_id, validate_sample_submission_columns
from birdclef2026.model import BirdCLEFModel
from birdclef2026.paths import resolve_data_dir


def build_submission_frame(
    sample_submission: pd.DataFrame,
    class_columns: list[str],
    probabilities: Sequence[Sequence[float]],
) -> pd.DataFrame:
    out = sample_submission[["row_id"]].copy()
    prob_df = pd.DataFrame(probabilities, columns=class_columns)
    return pd.concat([out, prob_df], axis=1)


def infer_submission(cfg: InferenceConfig) -> Path:
    data_dir = resolve_data_dir()
    taxonomy_df = pd.read_csv(data_dir / "taxonomy.csv")
    sample_submission = pd.read_csv(data_dir / "sample_submission.csv")
    class_columns = class_columns_from_taxonomy(taxonomy_df)
    validate_sample_submission_columns(sample_submission, class_columns)

    checkpoint = torch.load(cfg.checkpoint_path, map_location="cpu")
    audio_cfg = AudioConfig(**checkpoint.get("audio_config", {}))
    model = BirdCLEFModel(
        model_name=checkpoint["model_name"],
        num_classes=len(class_columns),
        pretrained=False,
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    probabilities: list[list[float]] = []
    cache: dict[str, torch.Tensor] = {}
    for row_id in sample_submission["row_id"].astype(str).tolist():
        parsed = parse_row_id(row_id)
        if parsed.soundscape_id not in cache:
            path = data_dir / "test_soundscapes" / f"{parsed.soundscape_id}.ogg"
            waveform, sample_rate = torch.ops.torchaudio.load(str(path)) if False else (None, None)
            import torchaudio
            waveform, sample_rate = torchaudio.load(str(path))
            waveform = mono(waveform)
            if sample_rate != audio_cfg.sample_rate:
                import torchaudio.transforms as T
                waveform = T.Resample(sample_rate, audio_cfg.sample_rate)(waveform)
            cache[parsed.soundscape_id] = waveform
        waveform = cache[parsed.soundscape_id]
        start = parsed.start_time_seconds * audio_cfg.sample_rate
        end = parsed.end_time_seconds * audio_cfg.sample_rate
        segment = crop_or_pad(waveform[:, start:end], audio_cfg.target_length, random_crop=False)
        mel = waveform_to_logmel(segment, audio_cfg).unsqueeze(0)
        with torch.no_grad():
            score = torch.sigmoid(model(mel)).squeeze(0).cpu().numpy().tolist()
        probabilities.append(score)

    submission = build_submission_frame(sample_submission, class_columns, probabilities)
    cfg.output_path.parent.mkdir(parents=True, exist_ok=True) if cfg.output_path.parent != Path(".") else None
    submission.to_csv(cfg.output_path, index=False)
    return cfg.output_path
```

- [ ] **Step 4: Clean the `torchaudio.load` implementation line**

Replace this temporary branch inside `infer_submission`:

```python
waveform, sample_rate = torch.ops.torchaudio.load(str(path)) if False else (None, None)
import torchaudio
waveform, sample_rate = torchaudio.load(str(path))
```

with this direct code:

```python
import torchaudio

waveform, sample_rate = torchaudio.load(str(path))
```

- [ ] **Step 5: Run tests to verify pass**

Run:

```bash
uv run pytest tests/test_infer.py -q
```

Expected: `1 passed`.

- [ ] **Step 6: Commit**

```bash
git add src/birdclef2026/infer.py tests/test_infer.py
git commit -m "feat: add submission inference writer"
```

---

### Task 13: Add CLI Entrypoints

**Objective:** Make smoke training, full training, and inference executable through `uv run birdclef2026 ...`.

**Files:**
- Create: `src/birdclef2026/cli.py`

- [ ] **Step 1: Implement `cli.py`**

```python
from __future__ import annotations

import argparse

from birdclef2026.config import InferenceConfig, TrainConfig
from birdclef2026.infer import infer_submission
from birdclef2026.train import run_training


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="birdclef2026")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("smoke-train")
    sub.add_parser("train")
    sub.add_parser("infer")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "smoke-train":
        print(run_training(TrainConfig(), smoke=True))
        return 0
    if args.command == "train":
        print(run_training(TrainConfig(), smoke=False))
        return 0
    if args.command == "infer":
        print(infer_submission(InferenceConfig()))
        return 0
    raise ValueError(f"Unsupported command: {args.command}")


if __name__ == "__main__":
    raise SystemExit(main())
```

- [ ] **Step 2: Verify CLI help**

Run:

```bash
uv run birdclef2026 --help
```

Expected output includes:

```text
{smoke-train,train,infer}
```

- [ ] **Step 3: Verify smoke command**

Run:

```bash
uv run birdclef2026 smoke-train
```

Expected: exits with status 0 and prints `artifacts/checkpoints/smoke.pt`.

- [ ] **Step 4: Commit**

```bash
git add src/birdclef2026/cli.py
git commit -m "feat: add birdclef cli"
```

---

### Task 14: Add Modular Notebook Script

**Objective:** Keep `main.ipynb` exploratory, but add a reviewable Jupytext-style notebook script that calls package code.

**Files:**
- Create: `notebooks/birdclef_2026_modular_baseline.py`

- [x] **Step 1: Write notebook script**

```python
# %% [markdown]
# # BirdCLEF 2026 Modular Baseline
#
# This notebook script uses tested package modules for data contract checks,
# smoke training, and submission generation.

# %%
from pathlib import Path

import pandas as pd

from birdclef2026.config import InferenceConfig, TrainConfig
from birdclef2026.data_contract import class_columns_from_taxonomy, validate_sample_submission_columns
from birdclef2026.infer import infer_submission
from birdclef2026.paths import resolve_data_dir
from birdclef2026.train import run_training

# %% [markdown]
# ## Data Contract Check

# %%
data_dir = resolve_data_dir()
taxonomy = pd.read_csv(data_dir / "taxonomy.csv")
sample_submission = pd.read_csv(data_dir / "sample_submission.csv")
class_columns = class_columns_from_taxonomy(taxonomy)
validate_sample_submission_columns(sample_submission, class_columns)
print(f"Data dir: {data_dir}")
print(f"Class count: {len(class_columns)}")
print(f"Sample submission shape: {sample_submission.shape}")

# %% [markdown]
# ## Smoke Training

# %%
checkpoint_path = run_training(TrainConfig(), smoke=True)
print(f"Smoke checkpoint: {checkpoint_path}")

# %% [markdown]
# ## Submission Generation

# %%
if Path(checkpoint_path).exists():
    output_path = infer_submission(InferenceConfig(checkpoint_path=checkpoint_path))
    print(f"Submission written to: {output_path}")
```

- [x] **Step 2: Verify script imports**

Run:

```bash
uv run python -m py_compile notebooks/birdclef_2026_modular_baseline.py
```

Expected: exits with status 0.

- [ ] **Step 3: Commit**

```bash
git add notebooks/birdclef_2026_modular_baseline.py
git commit -m "docs: add modular baseline notebook script"
```

---

### Task 15: Run Full Quality Gate

**Objective:** Prove the modular baseline is linted, tested, and smoke-runnable before longer training.

**Files:**
- Modify: files changed by earlier tasks only when tests expose defects.

- [x] **Step 1: Run formatter/linter check**

Run:

```bash
cd /home/furkan/Projects/Kaggle_BirdCLEF_2026
uv run ruff format --check .
uv run ruff check .
```

Expected: both commands exit with status 0.

- [x] **Step 2: Run unit tests**

Run:

```bash
uv run pytest
```

Expected: all tests pass.

- [x] **Step 3: Run smoke training**

Run:

```bash
uv run birdclef2026 smoke-train
```

Expected: command exits with status 0 and writes `artifacts/checkpoints/smoke.pt`.

- [ ] **Step 4: Run local public inference smoke if `test_soundscapes/` public sample exists**

Observed during Task 15: skipped as pass/fail gate because local `birdclef-2026/test_soundscapes/`
has no public `.ogg` sample and default `artifacts/checkpoints/baseline.pt` is not present; smoke
training did create `artifacts/checkpoints/smoke.pt`.

Run:

```bash
uv run birdclef2026 infer
python - <<'PY'
import pandas as pd
sample = pd.read_csv('birdclef-2026/sample_submission.csv')
sub = pd.read_csv('submission.csv')
assert sub.columns.tolist() == sample.columns.tolist()
assert sub.shape == sample.shape
assert sub.drop(columns=['row_id']).ge(0).all().all()
assert sub.drop(columns=['row_id']).le(1).all().all()
print(sub.shape)
PY
```

Expected:

```text
(3, 235)
```

- [ ] **Step 5: Commit fixes or final verification marker**

If quality-gate changes were required:

```bash
git add src tests notebooks scripts configs pyproject.toml
git commit -m "test: pass modular baseline quality gate"
```

If no files changed after verification:

```bash
git status --short
```

Expected: no uncommitted source changes except ignored artifacts such as `artifacts/checkpoints/` and `submission.csv`.

---

### Task 16: Train a Real Baseline Checkpoint

**Objective:** Produce a real `artifacts/checkpoints/baseline.pt` checkpoint for submission inference. The existing `smoke.pt` only proves pipeline continuity and must not be treated as a real competition model.

**Files:**
- Modify: `configs/baseline.yaml` only if runtime/model settings need explicit tuning.
- Create/Update: `artifacts/checkpoints/baseline.pt` as a local artifact, not a source file.
- Create/Update: optional training notes under `reports/` if metrics are recorded.

- [x] **Step 1: Confirm training config and resource budget**

Check that `TrainConfig` / `configs/baseline.yaml` uses CPU/GPU settings appropriate for the local machine and that training does not depend on hidden test data.

- [x] **Step 2: Run full baseline training**

```bash
cd /home/furkan/Projects/Kaggle_BirdCLEF_2026
uv run birdclef2026 train
```

Expected: command exits with status 0 and writes:

```text
artifacts/checkpoints/baseline.pt
```

- [x] **Step 3: Verify checkpoint payload**

```bash
python - <<'PY'
import torch
ckpt = torch.load('artifacts/checkpoints/baseline.pt', map_location='cpu')
required = {'model_state_dict', 'model_name', 'num_classes', 'class_columns', 'audio_config', 'metrics'}
missing = required - set(ckpt)
assert not missing, missing
assert ckpt['num_classes'] == 234
assert len(ckpt['class_columns']) == 234
print(ckpt['model_name'], ckpt['metrics'])
PY
```

Expected: required keys exist, `num_classes == 234`, and the metric dictionary is printed.

---

### Task 17: Run Submission Inference Smoke

**Objective:** Prove that the inference pipeline can generate a Kaggle-shaped `submission.csv` from `sample_submission.csv`, `test_soundscapes/`, and a checkpoint.

**Files:**
- Create/Update: `submission.csv` as a local artifact, not a source file.
- Modify source only if this smoke exposes a real defect.

- [x] **Step 1: Confirm local/public test soundscape availability**

```bash
find birdclef-2026/test_soundscapes -maxdepth 1 -name '*.ogg' -print
```

Result: no local `.ogg` files were found under `birdclef-2026/test_soundscapes/`.

Status: **blocked locally / must be re-run in Kaggle environment**. This task stays blocked until it is run inside Kaggle Notebook scoring/dry-run context where hidden/public test files are mounted, or until matching local public test `.ogg` files are provided.

- [ ] **Step 2: Run inference with the real baseline checkpoint**

```bash
uv run birdclef2026 infer
```

Expected: command exits with status 0 and writes `submission.csv`.

- [ ] **Step 3: Validate submission schema and probability range**

```bash
python - <<'PY'
import pandas as pd
sample = pd.read_csv('birdclef-2026/sample_submission.csv')
sub = pd.read_csv('submission.csv')
assert sub.columns.tolist() == sample.columns.tolist()
assert sub.shape == sample.shape
probs = sub.drop(columns=['row_id'])
assert probs.ge(0).all().all()
assert probs.le(1).all().all()
assert sub['row_id'].tolist() == sample['row_id'].tolist()
print(sub.shape)
PY
```

Expected: shape and columns match `sample_submission.csv`; all probabilities are in `[0, 1]`.

---

### Task 18: Kaggle Offline Notebook Dry Run

**Objective:** Verify that the notebook submission path works under Kaggle Code Competition constraints: CPU, internet disabled, attached inputs only, and output file named exactly `submission.csv`.

**Files:**
- Modify: `notebooks/birdclef_2026_modular_baseline.py` only if dry-run exposes notebook orchestration defects.
- Create: Kaggle Notebook version/export outside source if needed.

- [x] **Step 1: Package/attach required assets**

Ensure these are available as Kaggle inputs or notebook files:

```text
src/birdclef2026/
configs/baseline.yaml
artifacts/checkpoints/baseline.pt
pyproject.toml or an equivalent install/import path
```

Also confirm external dependencies are available offline in the Kaggle environment or packaged as allowed Kaggle inputs.

Result: source package, `configs/baseline.yaml`, `pyproject.toml`, `uv.lock`, and local `artifacts/checkpoints/baseline.pt` exist. The notebook now defaults to this real checkpoint and only runs smoke training when `BIRDCLEF_RUN_SMOKE_TRAIN=1`, so Kaggle CPU scoring does not retrain by default.

- [x] **Step 2: Run the modular notebook script locally as a final syntax/import check**

```bash
uv run python -m py_compile notebooks/birdclef_2026_modular_baseline.py
```

Expected: exits with status 0.

Result: `uv run python -m py_compile notebooks/birdclef_2026_modular_baseline.py` and `uv run ruff check notebooks/birdclef_2026_modular_baseline.py` exited 0.

- [ ] **Step 3: Run Kaggle Notebook with internet disabled and CPU selected**

Expected:

```text
submission.csv
```

is created in the notebook working directory without manual interaction.

Status: **blocked outside Kaggle**. Local `birdclef-2026/test_soundscapes/` has no `.ogg` test files (Task 17), so actual notebook inference dry run and `submission.csv` creation must be executed in Kaggle Notebook with hidden/public test files mounted.

- [ ] **Step 4: Check runtime budget**

Expected: notebook startup + inference stays under the official CPU runtime limit (<= 90 minutes).

---

### Task 19: Final Submission Readiness Review

**Objective:** Decide whether the current baseline is safe to submit and document the exact artifact/version used.

**Files:**
- Update: `STATE.md`
- Optional: create a submission note under `reports/` with checkpoint, metrics, command outputs, and Kaggle notebook version.

- [ ] **Step 1: Re-run local source quality gate**

```bash
uv run ruff format --check .
uv run ruff check .
uv run pytest
```

Expected: all commands exit with status 0.

- [ ] **Step 2: Record artifact provenance**

Capture:

```text
checkpoint path
checkpoint metrics
class column count/order source
training command
notebook version/export
dependency lock status
```

- [ ] **Step 3: Confirm Kaggle rule compliance**

Check against `.agent/rules/`:

```text
internet disabled
CPU runtime <= 90 minutes
output named exactly submission.csv
234 species probability columns
no hidden-test leakage/manual labeling
allowed external assets only
```

- [ ] **Step 4: Submit only after `submission.csv` validates**

Expected: Kaggle accepts the notebook/submission format. Track daily submission count and selected final submissions.

---

## Self-Review

### 1. Spec coverage

- Data contract: covered by Tasks 2, 3, 6, and 12.
- 5-second window behavior: covered by Tasks 2, 3, 5, and 12.
- 234 class probability columns: covered by Tasks 3 and 12.
- Offline CPU-compatible submission path: covered by Tasks 12, 13, and 15.
- Validation skip-empty-class metric: covered by Task 10.
- Reproducibility and deterministic setup: covered by Tasks 2, 7, 11, and 15.
- Notebook productionization risk: covered by Task 14.
- EDA coverage: covered by Task 4 with class imbalance, collection, soundscape label-density, duration/sample-rate profiling, figures, and a markdown report.
- TDD workflow: each module task starts with a failing test where practical; EDA, training script, and notebook tasks are verified by smoke/compile/report commands.

### 2. Placeholder scan

This plan intentionally avoids unfinished markers and gives exact file paths, code blocks, commands, and expected verification outcomes. The implementation should not introduce hardcoded personal paths outside `paths.py` candidate discovery.

### 3. Type consistency

- `AudioConfig.target_length` is used consistently by `audio.py`, `dataset.py`, and `infer.py`.
- `class_columns` comes from `taxonomy.csv.primary_label` and feeds `label2idx`, checkpoints, and submission columns.
- Model checkpoints store `model_state_dict`, `model_name`, `num_classes`, `class_columns`, and `audio_config` and are read by inference.
- CLI commands call `TrainConfig()` and `InferenceConfig()` with the same defaults used by smoke scripts.

---

## Execution Handoff

Plan complete and saved to `docs/superpowers/plans/2026-05-22-birdclef-modular-baseline-pipeline.md`.

Two execution options:

1. Subagent-Driven (recommended) - dispatch a fresh subagent per task, review between tasks, fast iteration.
2. Inline Execution - execute tasks in this session using executing-plans, batch execution with checkpoints.

Which approach?
