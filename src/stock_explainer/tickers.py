import re

# Letters, digits and the punctuation used by real symbols (BRK.B, BF-B, ^GSPC, EURUSD=X).
_TICKER_PATTERN = re.compile(r"^[A-Z0-9][A-Z0-9.\-=^]{0,14}$|^\^[A-Z0-9.\-=]{1,14}$")


class InvalidTickerError(ValueError):
    pass


def normalize_ticker(raw: str) -> str:
    ticker = raw.strip().upper()
    if not _TICKER_PATTERN.match(ticker):
        raise InvalidTickerError(f"'{raw}' is not a valid ticker symbol")
    return ticker
