"""Gallstone status prediction from the UCI Gallstone dataset (MSDA 665 Project 1)."""

from .data import (
    DEFAULT_DATA_PATH,
    FEATURES,
    MODEL_COLUMNS,
    TARGET,
    load_data,
    prepare_features,
)
from .model import (
    evaluate_model,
    majority_baseline_accuracy,
    split_data,
    train_decision_tree,
    train_logistic_regression,
    tree_rules,
)

__all__ = [
    "DEFAULT_DATA_PATH",
    "FEATURES",
    "MODEL_COLUMNS",
    "TARGET",
    "load_data",
    "prepare_features",
    "evaluate_model",
    "majority_baseline_accuracy",
    "split_data",
    "train_decision_tree",
    "train_logistic_regression",
    "tree_rules",
]
