"""
Load and check the UCI Car Evaluation data.

The loader downloads car.data when it is missing, checks the shape and every
categorical value, and can save a small stratified sample for quick checks.
"""

from __future__ import annotations

import io
import urllib.error
import urllib.request
from pathlib import Path

import pandas as pd

from .config import (
    CLASS_ORDER,
    COLUMNS,
    DATA_PATH,
    DOMAIN_VALUES,
    SAMPLE_PATH,
    TARGET_COLUMN,
    UCI_CAR_URL,
)


class DatasetError(RuntimeError):
    """Raised when the dataset cannot be obtained or fails validation."""


def download_dataset(
    destination: Path = DATA_PATH,
    url: str = UCI_CAR_URL,
    timeout: int = 30,
) -> Path:
    """
    Download the UCI Car Evaluation file if it is not already present.

    The file is written atomically (to a temporary path first) so that an
    interrupted download cannot leave a corrupt dataset behind.
    """
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)

    if destination.exists() and destination.stat().st_size > 0:
        return destination

    request = urllib.request.Request(
        url,
        headers={"User-Agent": "CPU5006-rule-based-research/1.0"},
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            payload = response.read()
    except (urllib.error.URLError, TimeoutError) as exc:
        raise DatasetError(
            "Could not download the Car Evaluation dataset. "
            f"Please download car.data manually from {url} and place it at "
            f"{destination}."
        ) from exc

    if not payload:
        raise DatasetError("The downloaded dataset was empty.")

    # Validate first; a broken download must not replace a good data file.
    text = payload.decode("utf-8")
    frame = _parse_frame(io.StringIO(text))
    _validate_frame(frame)

    temporary = destination.with_suffix(".tmp")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(destination)
    return destination


def _parse_frame(source: io.StringIO | Path | str) -> pd.DataFrame:
    """Read the headerless CSV and attach the documented column names."""
    frame = pd.read_csv(
        source,
        header=None,
        names=COLUMNS,
        dtype=str,
        keep_default_na=False,
    )
    # Trim stray spaces and normalise case so comparisons are consistent.
    for column in COLUMNS:
        frame[column] = frame[column].str.strip().str.lower()
    return frame


def _validate_frame(frame: pd.DataFrame) -> None:
    """Check shape, missing values and every categorical domain value."""
    if frame.shape[1] != len(COLUMNS):
        raise DatasetError(
            f"Expected {len(COLUMNS)} columns, found {frame.shape[1]}."
        )
    if len(frame) != 1728:
        raise DatasetError(
            f"Expected 1,728 records, found {len(frame)}. "
            "The file may be truncated."
        )
    if frame.isna().any().any():
        raise DatasetError("The dataset contains missing values.")

    problems: list[str] = []
    for column, allowed in DOMAIN_VALUES.items():
        unexpected = sorted(set(frame[column]) - set(allowed))
        if unexpected:
            problems.append(f"{column}: {unexpected}")
    if problems:
        raise DatasetError(
            "Unexpected categorical values: " + "; ".join(problems)
        )


def load_dataset(path: Path = DATA_PATH) -> pd.DataFrame:
    """
    Load, validate and return the Car Evaluation dataset.

    Returns
    -------
    pandas.DataFrame
        Six categorical feature columns and the ordinal target ``class``.
    """
    path = Path(path)
    if not path.exists():
        download_dataset(path)
    frame = _parse_frame(path)
    _validate_frame(frame)
    return frame


def save_stratified_sample(
    frame: pd.DataFrame,
    destination: Path = SAMPLE_PATH,
    n_per_class: int = 5,
    random_state: int = 42,
) -> Path:
    """
    Save a small stratified sample for quick inspection.

    Five cars per class gives 20 rows and keeps all four labels, including
    the two rare ones.
    """
    parts = [
        group.sample(
            n=min(n_per_class, len(group)),
            random_state=random_state,
        )
        for _, group in frame.groupby(TARGET_COLUMN, sort=False)
    ]
    sample = (
        pd.concat(parts)
        .sort_values(TARGET_COLUMN, key=lambda s: s.map(CLASS_ORDER.index))
        .reset_index(drop=True)
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    sample.to_csv(destination, index=False)
    return destination


def dataset_summary(frame: pd.DataFrame) -> dict:
    """Return descriptive statistics used in the paper and tables."""
    counts = frame[TARGET_COLUMN].value_counts().reindex(CLASS_ORDER)
    percentages = (counts / len(frame) * 100).round(2)

    feature_summary = {}
    for column in DOMAIN_VALUES:
        if column == TARGET_COLUMN:
            continue
        feature_summary[column] = {
            "levels": int(frame[column].nunique()),
            "values": sorted(frame[column].unique().tolist()),
        }

    return {
        "n_records": int(len(frame)),
        "n_features": int(frame.shape[1] - 1),
        "n_classes": int(frame[TARGET_COLUMN].nunique()),
        "missing_values": int(frame.isna().sum().sum()),
        "duplicate_rows": int(frame.duplicated().sum()),
        "class_counts": {k: int(v) for k, v in counts.items()},
        "class_percentages": {k: float(v) for k, v in percentages.items()},
        "class_imbalance_ratio": round(float(counts.max() / counts.min()), 2),
        "feature_summary": feature_summary,
    }
