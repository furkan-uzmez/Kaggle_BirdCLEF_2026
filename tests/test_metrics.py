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
