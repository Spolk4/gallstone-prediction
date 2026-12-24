"""Train and evaluate both models from the command line and save the figures.

Usage (from the repository root):

    python scripts/run_models.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402
from sklearn.metrics import RocCurveDisplay  # noqa: E402
from sklearn.model_selection import StratifiedKFold, cross_val_score  # noqa: E402
from sklearn.tree import DecisionTreeClassifier, plot_tree  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from gallstone import load_data, prepare_features  # noqa: E402
from gallstone.model import (  # noqa: E402
    EARLIER_TREE_RANDOM_STATE,
    RANDOM_STATE,
    evaluate_model,
    majority_baseline_accuracy,
    split_data,
    train_decision_tree,
    train_logistic_regression,
    tree_rules,
)

FIGURES = ROOT / "figures"


def plot_confusion(confusion, title: str, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(
        pd.DataFrame(confusion), annot=True, cmap="YlGnBu", fmt="g", cbar=False, ax=ax,
        xticklabels=["No (0)", "Yes (1)"], yticklabels=["No (0)", "Yes (1)"],
    )
    ax.set_xlabel("Predicted gallstone status")
    ax.set_ylabel("Actual gallstone status")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def print_eval(ev, baseline: float) -> None:
    print(f"\n=== {ev.name} ===")
    print(f"Accuracy: {ev.accuracy:.4f}   (majority-class baseline: {baseline:.4f})")
    if ev.auc is not None:
        print(f"ROC AUC:  {ev.auc:.4f}")
    print("Confusion matrix (rows = actual, columns = predicted; 0 = no, 1 = yes):")
    print(ev.confusion)
    print(ev.report_frame().round(3).to_string())


def main() -> None:
    FIGURES.mkdir(exist_ok=True)
    df = load_data()
    x, y = prepare_features(df)
    print(f"Data: {df.shape[0]} rows x {df.shape[1]} columns; model matrix {x.shape}")
    print("Target counts:", y.value_counts().sort_index().to_dict(), "(1 = gallstones)")

    # Final notebook: both models on the 80/20 split with random_state=90.
    x_train, x_test, y_train, y_test = split_data(x, y, RANDOM_STATE)
    baseline = majority_baseline_accuracy(y_train, y_test)

    logreg = train_logistic_regression(x_train, y_train)
    lr_eval = evaluate_model(logreg, x_test, y_test, "Logistic regression (split random_state=90)")
    print_eval(lr_eval, baseline)
    print("Coefficients:")
    for feature, coef in zip(x.columns, logreg.coef_[0]):
        print(f"  {feature}: {coef:.4f}")
    print(f"  Intercept: {logreg.intercept_[0]:.4f}")
    plot_confusion(lr_eval.confusion, "Logistic regression - confusion matrix",
                   FIGURES / "confusion_logistic_regression.png")

    fig, ax = plt.subplots(figsize=(5, 4))
    RocCurveDisplay.from_estimator(logreg, x_test, y_test, ax=ax, name="Logistic regression")
    ax.plot([0, 1], [0, 1], "--", color="grey", label="Chance")
    ax.set_title("ROC curve - logistic regression (test set)")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(FIGURES / "roc_logistic_regression.png", dpi=150)
    plt.close(fig)

    tree = train_decision_tree(x_train, y_train)
    tree_eval = evaluate_model(tree, x_test, y_test, "Decision tree, depth 3 (split random_state=90)")
    print_eval(tree_eval, baseline)
    print("Tree rules:")
    print(tree_rules(tree, x.columns))
    plot_confusion(tree_eval.confusion, "Decision tree - confusion matrix",
                   FIGURES / "confusion_decision_tree.png")

    fig, ax = plt.subplots(figsize=(16, 8))
    plot_tree(tree, feature_names=list(x.columns), class_names=["No", "Yes"],
              filled=True, rounded=True, impurity=True, proportion=False, fontsize=9, ax=ax)
    ax.set_title("Decision tree (entropy, max_depth=3), trained on the random_state=90 split")
    fig.tight_layout()
    fig.savefig(FIGURES / "decision_tree.png", dpi=150)
    plt.close(fig)

    # Earlier draft: the decision tree on the 80/20 split with random_state=42.
    x_tr2, x_te2, y_tr2, y_te2 = split_data(x, y, EARLIER_TREE_RANDOM_STATE)
    tree42 = train_decision_tree(x_tr2, y_tr2)
    tree42_eval = evaluate_model(
        tree42, x_te2, y_te2, "Decision tree, depth 3 (earlier draft, split random_state=42)"
    )
    print_eval(tree42_eval, majority_baseline_accuracy(y_tr2, y_te2))
    print("Tree rules (earlier draft):")
    print(tree_rules(tree42, x.columns))

    # Extra check (not in the original project): 5-fold stratified cross-validation.
    print("\n=== 5-fold stratified cross-validation (extra check) ===")
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
    xf = x.astype(float)
    for name, model in [
        ("Logistic regression", LogisticRegression()),
        ("Decision tree (depth 3)", DecisionTreeClassifier(criterion="entropy", max_depth=3, random_state=0)),
    ]:
        scores = cross_val_score(model, xf, y, cv=cv)
        print(f"{name}: {scores.round(3)}  mean {scores.mean():.3f}  std {scores.std():.3f}")

    print(f"\nFigures saved to {FIGURES}")


if __name__ == "__main__":
    main()
