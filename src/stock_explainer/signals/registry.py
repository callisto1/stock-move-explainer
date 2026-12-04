"""Builds the enabled signal sources from settings."""

import logging

from stock_explainer.config import Settings
from stock_explainer.signals.base import SignalSource
from stock_explainer.signals.exa import ExaNewsSource
from stock_explainer.signals.market_context import MarketContextSource
from stock_explainer.signals.specialists import ProviderFactory, build_specialist_sources
from stock_explainer.signals.web_search import WebSearchSource

logger = logging.getLogger(__name__)


class UnknownSignalSourceError(ValueError):
    pass


def build_signal_sources(settings: Settings, make_provider: ProviderFactory) -> list[SignalSource]:
    sources: list[SignalSource] = []
    for name in settings.enabled_signal_sources:
        if name == "market_context":
            sources.append(MarketContextSource())
        elif name == "web_search":
            if settings.llm_provider == "anthropic":
                sources.append(WebSearchSource(settings.web_search_max_uses))
            else:
                logger.warning("Signal source 'web_search' needs LLM_PROVIDER=anthropic; skipping")
        elif name == "exa":
            if settings.exa_api_key:
                sources.append(ExaNewsSource(settings.exa_api_key, settings.exa_results_per_query))
            else:
                logger.warning(
                    "Signal source 'exa' is enabled but EXA_API_KEY is not set; skipping"
                )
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
        logger.warning(
            "No news source is active: set EXA_API_KEY (or use web_search with Anthropic)"
        )
    return sources
