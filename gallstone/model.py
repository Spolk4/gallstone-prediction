"""Training and evaluation of the logistic regression and decision tree models."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, export_text

TEST_SIZE = 0.20
# Split used for both models in the final notebook.
RANDOM_STATE = 90
# Split used for the decision tree in an earlier draft of the notebook.
EARLIER_TREE_RANDOM_STATE = 42

CLASS_NAMES = ["No gallstones (0)", "Gallstones (1)"]


def split_data(x: pd.DataFrame, y: pd.Series, random_state: int = RANDOM_STATE):
    """80/20 train/test split, matching ``train_test_split(..., test_size=0.20, random_state=...)``."""
    return train_test_split(x, y, test_size=TEST_SIZE, random_state=random_state)


def train_logistic_regression(x_train: pd.DataFrame, y_train: pd.Series) -> LogisticRegression:
    """Logistic regression with scikit-learn defaults, as in the notebook."""
    model = LogisticRegression()
    model.fit(x_train, y_train)
    return model


def train_decision_tree(
    x_train: pd.DataFrame, y_train: pd.Series, max_depth: int = 3
) -> DecisionTreeClassifier:
    """Entropy decision tree limited to depth 3, as in the notebook."""
    model = DecisionTreeClassifier(criterion="entropy", max_depth=max_depth)
    model.fit(x_train, y_train)
    return model


@dataclass
class Evaluation:
    name: str
    accuracy: float
    confusion: np.ndarray
    report: dict
    auc: float | None = None
    extra: dict = field(default_factory=dict)

    def report_frame(self) -> pd.DataFrame:
        return pd.DataFrame(self.report).T


def evaluate_model(model, x_test: pd.DataFrame, y_test: pd.Series, name: str) -> Evaluation:
    """Accuracy, confusion matrix, classification report and ROC AUC on the test set."""
    y_pred = model.predict(x_test)
    auc = None
    if hasattr(model, "predict_proba"):
        auc = float(roc_auc_score(y_test, model.predict_proba(x_test)[:, 1]))
    return Evaluation(
        name=name,
        accuracy=float(accuracy_score(y_test, y_pred)),
        confusion=confusion_matrix(y_test, y_pred),
        report=classification_report(
            y_test, y_pred, target_names=CLASS_NAMES, output_dict=True, zero_division=0
        ),
        auc=auc,
    )


def majority_baseline_accuracy(y_train: pd.Series, y_test: pd.Series) -> float:
    """Accuracy of always predicting the most common class in the training set."""
    majority = int(pd.Series(y_train).astype(int).mode().iloc[0])
    return float((pd.Series(y_test).astype(int) == majority).mean())


def tree_rules(model: DecisionTreeClassifier, feature_names) -> str:
    """Plain-text version of the fitted decision tree."""
    return export_text(model, feature_names=list(feature_names))
