"""Builds the enabled signal sources from settings."""

import logging
from collections.abc import Callable

from stock_explainer.config import Settings
from stock_explainer.signals.base import SignalSource
from stock_explainer.signals.exa import ExaNewsSource
from stock_explainer.signals.market_context import MarketContextSource
from stock_explainer.signals.specialists import ProviderFactory, build_specialist_sources
from stock_explainer.signals.web_search import WebSearcher, WebSearchSource

logger = logging.getLogger(__name__)


class UnknownSignalSourceError(ValueError):
    pass


def build_signal_sources(
    settings: Settings,
    make_provider: ProviderFactory,
    make_web_searcher: Callable[[], WebSearcher] | None = None,
) -> list[SignalSource]:
    sources: list[SignalSource] = []
    for name in settings.enabled_signal_sources:
        if name == "market_context":
            sources.append(MarketContextSource())
        elif name == "exa":
            if settings.exa_api_key:
                sources.append(ExaNewsSource(settings.exa_api_key, settings.exa_results_per_query))
            else:
                logger.warning(
                    "Signal source 'exa' is enabled but EXA_API_KEY is not set; skipping"
                )
        elif name == "web_search":
            if make_web_searcher is not None:
                sources.append(
                    WebSearchSource(make_web_searcher(), settings.web_search_max_results)
                )
            else:
                logger.warning("Signal source 'web_search' has no searcher configured; skipping")
        elif name == "specialists":
            if settings.specialists_file:
                sources.extend(
                    build_specialist_sources(
                        settings.specialists_file,
                        settings.specialist_timeout_seconds,
                        make_provider,
                    )
                )
        else:
            raise UnknownSignalSourceError(f"Unknown signal source '{name}' in SIGNAL_SOURCES")
    if not any(s.name in ("exa", "web_search") for s in sources):
        logger.warning("No news source is active: enable exa (with EXA_API_KEY) or web_search")
    return sources
