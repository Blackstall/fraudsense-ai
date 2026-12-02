import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("FRAUDSENSE_STATE_DIR", tempfile.mkdtemp(prefix="fraudsense-test-"))
os.environ.setdefault("RATE_LIMIT_PER_MINUTE", "1000")

import pytest  # noqa: E402

from fraudsense.data_gen import load_or_generate  # noqa: E402


@pytest.fixture(scope="session")
def raw():
    return load_or_generate()


@pytest.fixture(scope="session")
def client():
    from fastapi.testclient import TestClient

    from api.main import app

    with TestClient(app) as c:
        yield c
