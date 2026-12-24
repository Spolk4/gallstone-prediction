"""Loading and preparing the UCI Gallstone dataset."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_PATH = REPO_ROOT / "data" / "dataset_uci.csv"

TARGET = "Gallstone Status"

# The five predictors chosen in the original project.
FEATURES = [
    "Hyperlipidemia",
    "Hypothyroidism",
    "Triglyceride",
    "Vitamin D",
    "C-Reactive Protein (CRP)",
]

# Columns stored as 0/1 (or small integer codes) that the notebook casts to "category".
CATEGORICAL_COLUMNS = [
    "Gender",
    "Comorbidity",
    "Hypothyroidism",
    "Hyperlipidemia",
    "Gallstone Status",
    "Coronary Artery Disease (CAD)",
    "Diabetes Mellitus (DM)",
]

EXPECTED_ROWS = 319
EXPECTED_COLUMNS = 39


def load_data(path: str | Path = DEFAULT_DATA_PATH, check_shape: bool = True) -> pd.DataFrame:
    """Read ``dataset_uci.csv`` and cast the coded columns to ``category``.

    This mirrors the notebook's preprocessing step, which is needed so that
    ``pd.get_dummies`` expands the binary predictors into ``Hyperlipidemia_1``
    and ``Hypothyroidism_1``.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")
    df = pd.read_csv(path)
    missing = [c for c in [TARGET, *FEATURES] if c not in df.columns]
    if missing:
        raise ValueError(f"Dataset is missing required columns: {missing}")
    if check_shape and df.shape != (EXPECTED_ROWS, EXPECTED_COLUMNS):
        raise ValueError(
            f"Expected {EXPECTED_ROWS} rows x {EXPECTED_COLUMNS} columns, got {df.shape}"
        )
    schema = {c: "category" for c in CATEGORICAL_COLUMNS if c in df.columns}
    return df.astype(schema)


def prepare_features(
    df: pd.DataFrame, features: list[str] | None = None
) -> tuple[pd.DataFrame, pd.Series]:
    """Return ``(X, y)``: the selected predictors (dummy-coded) and the target as ints."""
    features = list(features) if features is not None else list(FEATURES)
    x = df[features].copy()
    # Make sure binary columns are categorical even if load_data was bypassed.
    for col in ("Hyperlipidemia", "Hypothyroidism"):
        if col in x.columns and not isinstance(x[col].dtype, pd.CategoricalDtype):
            x[col] = x[col].astype("category")
    x = pd.get_dummies(data=x, drop_first=True)
    y = df[TARGET].astype(int)
    y.name = TARGET
    return x, y


# Column order produced by prepare_features with the default FEATURES.
MODEL_COLUMNS = [
    "Triglyceride",
    "Vitamin D",
    "C-Reactive Protein (CRP)",
    "Hyperlipidemia_1",
    "Hypothyroidism_1",
]
