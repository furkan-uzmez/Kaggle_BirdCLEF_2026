"""Reproducibility helpers for BirdCLEF experiments."""

from __future__ import annotations

import os
import random
import warnings

import numpy as np
import torch


def set_reproducibility(seed: int = 42, deterministic: bool = True) -> None:
    """Seed Python, NumPy, and PyTorch PRNGs for reproducible local runs."""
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
            warnings.warn(
                "Installed torch does not support warn_only deterministic mode.",
                stacklevel=2,
            )
            torch.use_deterministic_algorithms(True)
