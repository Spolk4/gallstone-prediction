import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from gallstone import load_data, prepare_features  # noqa: E402


@pytest.fixture(scope="session")
def raw():
    return load_data()


@pytest.fixture(scope="session")
def xy(raw):
    return prepare_features(raw)
