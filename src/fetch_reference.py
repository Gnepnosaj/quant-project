from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import yfinance as yf

ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data"
DEFAULT_PROXY = "SPY"


def fetch_reference(
    proxy: str,
    start: str,
    end: str,
    destination: Path,
) -> None:
    try:
        raw = yf.download(proxy, start=start, end=end, auto_adjust=True, progress=False)
    except Exception as exc:  # pragma: no cover
        raise RuntimeError(f"Failed to download market proxy {proxy}: {exc}") from exc

    if raw.empty:
        raise RuntimeError("Market proxy download returned empty data.")

    df = raw[["Close", "Volume"]].rename(columns={"Close": f"{proxy.upper()}_CLOSE", "Volume": f"{proxy.upper()}_VOLUME"})
    df = df.sort_index()

    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        df.to_parquet(destination)
        fmt = "parquet"
    except ImportError:
        df.to_pickle(destination)
        fmt = "pickle"

    print(
        f"Saved market proxy {proxy.upper()} ({df.shape[0]} rows) to {destination} "
        f"(storage format: {fmt})."
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download market proxy reference data.")
    parser.add_argument("--proxy", default=DEFAULT_PROXY, help="Ticker to use as market proxy (default: SPY).")
    parser.add_argument("--start", default="2000-01-01", help="Start date (YYYY-MM-DD).")
    parser.add_argument("--end", default="2025-01-01", help="End date (YYYY-MM-DD).")
    parser.add_argument(
        "--output",
        default=str(DATA_DIR / "market_proxy.parquet"),
        help="Destination file for the proxy data.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    fetch_reference(args.proxy, args.start, args.end, Path(args.output))


if __name__ == "__main__":
    main()
