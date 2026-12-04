"""Terminal demo against a running server.

    uv run uvicorn stock_explainer.main:app          # in one terminal
    uv run python scripts/demo.py NVDA --lookback 30 # in another

Fetches the report for a ticker, prints each large move with its top-ranked evidence,
then asks the chat endpoint two questions in one session.
"""

import argparse
import sys
import textwrap

import httpx

DIVIDER = "─" * 78


def wrap(text: str, indent: str = "    ") -> str:
    return textwrap.fill(text, width=78, initial_indent=indent, subsequent_indent=indent)


def print_report(report: dict, top: int) -> None:
    counts = report["counts"]
    print(DIVIDER)
    print(f"{report['company_name']} ({report['ticker']}), {report['sector'] or 'unknown sector'}")
    print(
        f"{report['window']['start']} to {report['window']['end']}: "
        f"{counts['movements']} moves of at least {report['threshold_pct']}% over "
        f"{counts['trading_days']} trading days "
        f"({counts['explained']} explained, {counts['pending']} pending, {counts['failed']} failed)"
    )
    for movement in report["movements"]:
        print(DIVIDER)
        market = movement["market_pct_change"]
        market_text = f", market {market:+.2f}%" if market is not None else ""
        print(
            f"{movement['date']}  {movement['pct_change']:+.2f}%{market_text}  "
            f"[{movement['status']}]"
        )
        explanation = movement["explanation"]
        if explanation is None:
            if movement["error"]:
                print(wrap(f"Error: {movement['error']}"))
            continue
        print(wrap(f"Driver: {explanation['primary_driver']}. {explanation['summary']}"))
        for evidence in explanation["evidence"][:top]:
            source = evidence["source"]
            print(
                f"    #{evidence['rank']} ({evidence['relevance_score']:.2f}, "
                f"{evidence['category']}, {source['type']}) {source['title']}"
            )
            print(wrap(evidence["rationale"], indent="        "))
            if source["uri"].startswith("http"):
                print(f"        {source['uri']}")


def ask(client: httpx.Client, message: str, session_id: str | None, ticker: str) -> str:
    print(DIVIDER)
    print(f"You: {message}")
    response = client.post(
        "/chat", json={"message": message, "session_id": session_id, "ticker": ticker}
    )
    response.raise_for_status()
    body = response.json()
    print(wrap(f"Claude: {body['answer']}", indent=""))
    for citation in body["citations"]:
        print(f"    [{citation['date']} #{citation['rank']}] {citation['title']}")
    return body["session_id"]


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("ticker", nargs="?", default="NVDA")
    parser.add_argument("--lookback", type=int, default=30, help="days back from today")
    parser.add_argument("--top", type=int, default=3, help="evidence items to show per move")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--no-chat", action="store_true")
    args = parser.parse_args()

    # Explaining several moves for the first time can take a few minutes.
    with httpx.Client(base_url=args.base_url, timeout=900) as client:
        print(f"Fetching {args.ticker} (first run explains each move; this can take minutes)...")
        response = client.get(
            f"/tickers/{args.ticker}",
            params={"lookback_days": args.lookback, "include_prices": "false"},
        )
        if response.status_code != 200:
            print(f"Error {response.status_code}: {response.json()['error']['message']}")
            return 1
        print_report(response.json(), args.top)

        if not args.no_chat:
            session = ask(
                client,
                f"What was the biggest move for {args.ticker} recently, and why?",
                None,
                args.ticker,
            )
            ask(
                client,
                "Was that move mostly about the company, or the wider market?",
                session,
                args.ticker,
            )
    print(DIVIDER)
    return 0


if __name__ == "__main__":
    sys.exit(main())
