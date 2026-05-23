# %% [markdown]
# # BirdCLEF 2026 Modular Baseline
#
# This Jupytext-style notebook script keeps exploratory work out of production code.
# It calls tested package modules for data contract checks, smoke training, and
# Kaggle-compliant submission generation.

# %%
from pathlib import Path

import pandas as pd

from birdclef2026.config import InferenceConfig, TrainConfig
from birdclef2026.data_contract import (
    class_columns_from_taxonomy,
    validate_sample_submission_columns,
)
from birdclef2026.infer import infer_submission
from birdclef2026.paths import resolve_data_dir
from birdclef2026.train import run_training

# %% [markdown]
# ## Data Contract Check
#
# Confirm that the local or Kaggle input directory exposes the required CSV files
# and that `sample_submission.csv` uses the exact `taxonomy.csv.primary_label`
# class order required by the competition.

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
#
# Run the smallest package-level training path to verify model, data loading,
# preprocessing, loss, metric, and checkpoint writing work together. Use full
# training through the CLI or package API once the smoke path is healthy.

# %%
checkpoint_path = run_training(TrainConfig(), smoke=True)
print(f"Smoke checkpoint: {checkpoint_path}")

# %% [markdown]
# ## Submission Generation
#
# Generate `submission.csv` only after the smoke checkpoint exists. In Kaggle,
# this cell must run offline on CPU and preserve the sample submission row/column
# contract exactly.

# %%
if Path(checkpoint_path).exists():
    output_path = infer_submission(InferenceConfig(checkpoint_path=checkpoint_path))
    print(f"Submission written to: {output_path}")
else:
    print(f"Skipping inference because checkpoint is missing: {checkpoint_path}")
