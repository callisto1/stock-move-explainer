import os

import pytest

from stock_explainer.config import Settings


@pytest.fixture(autouse=True)
def isolated_settings(monkeypatch, tmp_path):
    """Keep a developer's .env file and environment variables out of the offline tests."""
    monkeypatch.chdir(tmp_path)
    if os.environ.get("RUN_LIVE_TESTS") == "1":
        return  # live tests read real keys from the environment or the repo's .env
    for name in Settings.model_fields:
        monkeypatch.delenv(name.upper(), raising=False)
