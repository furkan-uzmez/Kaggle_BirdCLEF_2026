# BirdCLEF 2026 Modular Baseline

Modular Python baseline for the BirdCLEF+ 2026 Kaggle competition. The project turns the exploratory notebook workflow into a tested package for audio preprocessing, label encoding, model training, inference, and Kaggle submission generation.

## Project Status

- Competition: BirdCLEF+ 2026 audio classification
- Target metric: macro ROC-AUC with empty-class handling
- Current baseline: EfficientNet-B0 spectrogram model
- Checkpoint artifact: `artifacts/checkpoints/baseline.pt` is generated locally and ignored by Git
- Kaggle inference: `birdclef-2026-kaggle-inference-notebook.ipynb` is the latest notebook used for Kaggle-side scoring

## Repository Layout

```text
configs/                         Baseline configuration
src/birdclef2026/                Package source code
scripts/                         Local helper entrypoints
notebooks/                       Jupytext-style notebook scripts
birdclef-2026-kaggle-inference-notebook.ipynb
                                 Kaggle inference-only notebook
tests/                           Unit tests
planning_superpowers/            Implementation plan and task history
kaggle_competation_info/         Saved competition reference pages
STATE.md                         Detailed project state and session history
```

Ignored local artifacts include Kaggle data under `birdclef-2026/`, checkpoints under `artifacts/checkpoints/`, EDA outputs, caches, and generated graph exports.

## Setup

This project targets Python 3.11 and uses `uv`.

```bash
uv sync
```

If you only need runtime dependencies, use the default environment. Development tools such as pytest and Ruff are defined in the dev dependency group.

## Common Commands

Run tests:

```bash
uv run pytest
```

Run lint checks:

```bash
uv run ruff check .
```

Run formatting check:

```bash
uv run ruff format --check .
```

Run a smoke training pass:

```bash
uv run birdclef2026 smoke-train
```

Train the baseline checkpoint:

```bash
uv run birdclef2026 train
```

Run local inference, when test soundscapes are available:

```bash
uv run birdclef2026 infer
```

## Data And Artifacts

The Kaggle dataset is expected locally at:

```text
birdclef-2026/
```

That directory is intentionally ignored because it contains competition data. The trained baseline checkpoint is expected at:

```text
artifacts/checkpoints/baseline.pt
```

Checkpoint files are also ignored. Upload the checkpoint to Kaggle as a model or dataset before running the Kaggle inference notebook.

## Kaggle Inference

Use `birdclef-2026-kaggle-inference-notebook.ipynb` for Kaggle scoring. It is a standalone inference notebook that:

- loads BirdCLEF competition files from Kaggle input paths
- loads the uploaded baseline checkpoint
- defines preprocessing and model code inline for offline execution
- writes `submission.csv`
- validates shape, columns, row IDs, and probability values

Before submitting, confirm the checkpoint path in the notebook matches the Kaggle model or dataset input path.

## Development Notes

- Source package: `birdclef2026`
- CLI entrypoint: `birdclef2026`
- Default config: `configs/baseline.yaml`
- Detailed progress log: `STATE.md`
- Local public test soundscapes may be unavailable; full inference dry run may require Kaggle's mounted test files.
