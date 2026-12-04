"""ASGI entry point: `uvicorn stock_explainer.main:app`."""

import logging

from stock_explainer.api.app import create_app

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

app = create_app()
