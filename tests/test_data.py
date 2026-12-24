import pandas as pd
import pytest

from gallstone import DEFAULT_DATA_PATH, FEATURES, MODEL_COLUMNS, TARGET, load_data, prepare_features


def test_data_file_exists():
    assert DEFAULT_DATA_PATH.exists()


def test_load_data_shape(raw):
    assert raw.shape == (319, 39)
    assert raw.isna().sum().sum() == 0


def test_load_data_columns_and_dtypes(raw):
    assert TARGET in raw.columns
    for col in FEATURES:
        assert col in raw.columns
    for col in ["Gender", "Hypothyroidism", "Hyperlipidemia", TARGET]:
        assert isinstance(raw[col].dtype, pd.CategoricalDtype)


def test_target_is_binary_and_balanced(raw):
    counts = raw[TARGET].astype(int).value_counts().to_dict()
    assert set(counts) == {0, 1}
    assert counts == {0: 161, 1: 158}


def test_prepare_features_shapes_and_columns(xy):
    x, y = xy
    assert x.shape == (319, 5)
    assert y.shape == (319,)
    assert list(x.columns) == MODEL_COLUMNS
    assert set(y.unique()) == {0, 1}
    assert x.isna().sum().sum() == 0


def test_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_data(tmp_path / "nope.csv")


def test_missing_columns_raise(tmp_path):
    bad = tmp_path / "bad.csv"
    pd.DataFrame({"a": [1, 2]}).to_csv(bad, index=False)
    with pytest.raises(ValueError):
        load_data(bad)
