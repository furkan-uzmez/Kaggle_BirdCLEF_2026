import pandas as pd
import pytest

from birdclef2026.infer import build_submission_frame


def test_build_submission_frame_preserves_sample_columns() -> None:
    sample = pd.DataFrame({"row_id": ["row_5", "row_10"], "a": [0.0, 0.0], "b": [0.0, 0.0]})
    probabilities = [[0.2, 0.8], [0.3, 0.7]]

    out = build_submission_frame(sample, ["a", "b"], probabilities)

    assert out.columns.tolist() == ["row_id", "a", "b"]
    assert out["row_id"].tolist() == ["row_5", "row_10"]
    assert out[["a", "b"]].to_numpy().tolist() == probabilities


def test_build_submission_frame_rejects_wrong_probability_shape() -> None:
    sample = pd.DataFrame({"row_id": ["row_5", "row_10"], "a": [0.0, 0.0], "b": [0.0, 0.0]})

    with pytest.raises(ValueError, match="probabilities"):
        build_submission_frame(sample, ["a", "b"], [[0.1, 0.2, 0.3]])
