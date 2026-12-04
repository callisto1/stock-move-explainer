import re

# Letters, digits and the punctuation used by real symbols (BRK.B, BF-B, ^GSPC, EURUSD=X).
_TICKER_PATTERN = re.compile(r"^[A-Z0-9][A-Z0-9.\-=^]{0,14}$|^\^[A-Z0-9.\-=]{1,14}$")


class InvalidTickerError(ValueError):
    pass


def normalize_ticker(raw: str) -> str:
    stripped = raw.strip()
    # Check before upper-casing: str.upper() folds some non-ASCII letters (ß -> SS).
    ticker = stripped.upper() if stripped.isascii() else ""
    if not _TICKER_PATTERN.match(ticker):
        raise InvalidTickerError(f"'{raw}' is not a valid ticker symbol")
    return ticker
