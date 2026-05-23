"""CSV schema checks, class-column order, and row_id parsing.

Encodes the Kaggle BirdCLEF 2026 data contract:
- taxonomy.csv.primary_label defines the authoritative 234 submission classes.
- sample_submission.csv columns must be row_id + taxonomy order (no reorder/drop/rename).
- row_id encodes [soundscape_filename]_[end_time]; each row covers a 5-second segment.

See .agent/rules/01-data-contract.md for the full MUST / MUST NOT / SHOULD list.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class ParsedRowId:
    """A parsed competition row identifier.

    Attributes:
        row_id: Original row_id string.
        soundscape_id: Soundscape filename prefix (everything before the last ``_``).
        end_time_seconds: End-of-window timestamp in seconds (positive, multiple of 5).
    """

    row_id: str
    soundscape_id: str
    end_time_seconds: int

    @property
    def start_time_seconds(self) -> int:
        """Start of the 5-second segment covered by this row."""
        return self.end_time_seconds - 5


def class_columns_from_taxonomy(taxonomy: pd.DataFrame) -> list[str]:
    """Return the ordered list of 234 species labels from *taxonomy*.

    The competition mandates that ``taxonomy.csv.primary_label`` is the
    authoritative class list. Column order in the submission must follow
    taxonomy order exactly.

    Raises:
        ValueError: If ``primary_label`` column is missing, the row count
            is not 234, or labels are not unique.
    """
    if "primary_label" not in taxonomy.columns:
        raise ValueError("taxonomy.csv must contain primary_label")
    labels = taxonomy["primary_label"].astype(str).tolist()
    if len(labels) != 234:
        raise ValueError(f"taxonomy.csv must define 234 classes, found {len(labels)}")
    if len(set(labels)) != len(labels):
        raise ValueError("taxonomy.csv primary_label values must be unique")
    return labels


def validate_sample_submission_columns(
    sample_submission: pd.DataFrame,
    class_columns: list[str],
) -> None:
    """Assert *sample_submission* columns are exactly ``row_id`` + *class_columns*.

    The competition forbids changing, reordering, dropping, or renaming
    submission species columns.

    Raises:
        ValueError: If columns do not match the expected order.
    """
    expected = ["row_id", *class_columns]
    actual = sample_submission.columns.astype(str).tolist()
    if actual != expected:
        raise ValueError(
            "sample_submission columns do not match expected row_id + taxonomy primary_label order"
        )


def parse_row_id(row_id: str) -> ParsedRowId:
    """Parse a competition ``row_id`` into soundscape ID and end-time.

    Format: ``[soundscape_filename]_[end_time]`` where *end_time* is a
    positive integer that is a multiple of 5 (each row covers a 5-second
    segment ending at *end_time*).

    Raises:
        ValueError: If *end_time* is not a positive 5-second boundary.
    """
    prefix, raw_end = row_id.rsplit("_", 1)
    end_time_seconds = int(raw_end)
    if end_time_seconds <= 0 or end_time_seconds % 5 != 0:
        raise ValueError(f"row_id end time must be a positive 5-second boundary: {row_id}")
    return ParsedRowId(row_id=row_id, soundscape_id=prefix, end_time_seconds=end_time_seconds)
