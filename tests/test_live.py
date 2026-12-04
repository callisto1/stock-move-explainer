"""One real end-to-end run: yfinance prices, Claude and whichever news sources are configured.

RUN_LIVE_TESTS=1 uv run pytest tests/test_live.py -s
"""

import os
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from stock_explainer.api.app import build_services, create_app
from stock_explainer.config import Settings

REPO_ENV_FILE = Path(__file__).resolve().parent.parent / ".env"

pytestmark = [
    pytest.mark.live,
    pytest.mark.skipif(
        os.environ.get("RUN_LIVE_TESTS") != "1", reason="set RUN_LIVE_TESTS=1 to run"
    ),
]


def test_explains_the_largest_recent_move_for_a_real_ticker(tmp_path):
    settings = Settings(
        _env_file=REPO_ENV_FILE,
        database_path=tmp_path / "live.db",
        max_moves_explained=1,
        signal_sources="market_context,exa",
    )
    client = TestClient(create_app(build_services(settings)))

    body = client.get("/tickers/NVDA", params={"lookback_days": 30}).json()

    explained = [m for m in body["movements"] if m["status"] == "explained"]
    assert body["counts"]["movements"] > 0, "no move above threshold in the window"
    assert len(explained) == 1, body["movements"]
    explanation = explained[0]["explanation"]
    assert explanation["summary"]
    assert [e["rank"] for e in explanation["evidence"]] == list(
        range(1, len(explanation["evidence"]) + 1)
    )
    print(explanation["summary"])
