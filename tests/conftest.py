import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


@pytest.fixture(scope="session")
def model_and_card():
    """The shipped model and its card, loaded once for all tests."""
    from ml.predictor import load_model  # imported here, after ROOT is on sys.path

    return load_model()
