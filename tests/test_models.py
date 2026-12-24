import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier

from gallstone.model import (
    EARLIER_TREE_RANDOM_STATE,
    RANDOM_STATE,
    evaluate_model,
    majority_baseline_accuracy,
    split_data,
    train_decision_tree,
    train_logistic_regression,
    tree_rules,
)


@pytest.fixture(scope="module")
def split(xy):
    x, y = xy
    return split_data(x, y, RANDOM_STATE)


def test_split_sizes(split):
    x_train, x_test, y_train, y_test = split
    assert len(x_train) == len(y_train) == 255
    assert len(x_test) == len(y_test) == 64
    assert x_train.shape[1] == x_test.shape[1] == 5


def test_logistic_regression_trains_and_beats_baseline(split):
    x_train, x_test, y_train, y_test = split
    model = train_logistic_regression(x_train, y_train)
    assert isinstance(model, LogisticRegression)
    ev = evaluate_model(model, x_test, y_test, "logistic")
    assert ev.accuracy > majority_baseline_accuracy(y_train, y_test)
    assert ev.accuracy == pytest.approx(0.734375)  # 73% in the original notebook
    assert ev.confusion.tolist() == [[22, 7], [10, 25]]
    assert 0.5 < ev.auc <= 1.0


def test_decision_tree_trains_and_beats_baseline(split):
    x_train, x_test, y_train, y_test = split
    model = train_decision_tree(x_train, y_train)
    assert isinstance(model, DecisionTreeClassifier)
    assert model.get_depth() <= 3
    assert model.criterion == "entropy"
    ev = evaluate_model(model, x_test, y_test, "tree")
    assert ev.accuracy > majority_baseline_accuracy(y_train, y_test)
    assert ev.accuracy == pytest.approx(0.71875)  # final notebook's tree split (random_state=90)
    assert ev.confusion.tolist() == [[23, 6], [12, 23]]


def test_earlier_draft_tree_split(xy):
    x, y = xy
    x_train, x_test, y_train, y_test = split_data(x, y, EARLIER_TREE_RANDOM_STATE)
    model = train_decision_tree(x_train, y_train)
    ev = evaluate_model(model, x_test, y_test, "tree-42")
    assert ev.accuracy == pytest.approx(0.75)  # earlier draft (random_state=42)
    assert ev.accuracy > majority_baseline_accuracy(y_train, y_test)


def test_predictions_are_binary(split):
    x_train, x_test, y_train, _ = split
    for model in (train_logistic_regression(x_train, y_train), train_decision_tree(x_train, y_train)):
        preds = model.predict(x_test)
        assert set(np.unique(preds)) <= {0, 1}


def test_tree_rules_text(split):
    x_train, _, y_train, _ = split
    rules = tree_rules(train_decision_tree(x_train, y_train), x_train.columns)
    assert "C-Reactive Protein (CRP)" in rules
    assert "class: 1" in rules
