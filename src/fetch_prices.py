from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Iterable, List

import pandas as pd
import yfinance as yf

ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data"
DEFAULT_TICKERS = ["AAPL", "MSFT", "GOOGL"]
VOLUME_PATH = DATA_DIR / "volume.parquet"


def fetch_prices(
    tickers: Iterable[str],
    start: str = "2018-01-01",
    end: str = "2025-01-01",
    destination: Path | None = None,
    min_years: float = 3.0,
) -> pd.DataFrame:
    """Download adjusted close prices, clean them, and persist to parquet."""

    tickers = _normalize_tickers(tickers)
    if not tickers:
        raise ValueError("At least one ticker must be provided.")
    if min_years <= 0:
        raise ValueError("--min-years must be positive.")
    required_days = int(252 * min_years)

    destination = destination or (DATA_DIR / "prices.parquet")
    destination.parent.mkdir(parents=True, exist_ok=True)

    try:
        raw = yf.download(
            tickers,
            start=start,
            end=end,
            auto_adjust=True,
            progress=False,
        )
    except Exception as exc:  # pragma: no cover - yfinance/network specific
        raise RuntimeError(
            "Price download failed. Check your network or SSL certificates and try again."
        ) from exc

    if raw.empty:
        raise RuntimeError("yfinance returned no data; verify tickers and date range.")

    close = _extract_field(raw, "Close")
    volume = _extract_field(raw, "Volume", allow_missing=True)
    skipped: List[str] = []
    missing_cols = [t for t in tickers if t not in close.columns]
    skipped.extend(missing_cols)
    available_cols = [t for t in tickers if t in close.columns]
    if not available_cols:
        raise RuntimeError("No requested tickers were returned by yfinance.")
    close = close[available_cols]

    cleaned = (
        close.sort_index()
        .ffill()
        .dropna(axis=1, how="all")
    )

    dropped_all_nan = [c for c in available_cols if c not in cleaned.columns]
    skipped.extend(dropped_all_nan)

    if cleaned.empty:
        raise RuntimeError("DataFrame is empty after cleaning (all columns were NaN).")

    cleaned, short_columns = _drop_short_history(cleaned, required_days)
    skipped.extend(short_columns)

    # Preserve requested ticker order for downstream plotting consistency.
    ordered_cols = [c for c in tickers if c in cleaned.columns]
    if not ordered_cols:
        raise RuntimeError("No usable Close columns found after download.")
    cleaned = cleaned[ordered_cols]

    volume_clean = None
    if volume is not None:
        volume_clean = (
            volume.sort_index()
            .ffill()
            .reindex(cleaned.index)
            .reindex(columns=ordered_cols)
        )

    storage_format = _persist_prices(cleaned, destination)
    cleaned.attrs["storage_format"] = storage_format
    cleaned.attrs["skipped"] = _unique_preserve_order(skipped)
    cleaned.attrs["required_days"] = required_days

    volume_path = VOLUME_PATH
    if volume_clean is not None:
        volume_path.parent.mkdir(parents=True, exist_ok=True)
        _persist_prices(volume_clean.fillna(0.0), volume_path)
        cleaned.attrs["volume_path"] = str(volume_path)

    return cleaned


def _extract_field(raw: pd.DataFrame, field: str, allow_missing: bool = False) -> pd.DataFrame | None:
    """Extract a specific OHLCV field regardless of layout."""
    if isinstance(raw.columns, pd.MultiIndex):
        if field in raw.columns.get_level_values(0):
            data = raw.xs(field, axis=1, level=0)
        elif field == "Close" and "Adj Close" in raw.columns.get_level_values(0):
            data = raw.xs("Adj Close", axis=1, level=0)
        else:
            data = None
    else:
        if field in raw.columns:
            data = raw[[field]]
        elif field == "Close" and "Adj Close" in raw.columns:
            data = raw[["Adj Close"]]
        else:
            data = None

    if data is None:
        if allow_missing:
            return None
        raise RuntimeError(f"{field} column missing from yfinance output.")

    if isinstance(data, pd.Series):
        data = data.to_frame(name=field)

    data.columns = [str(col).upper() for col in data.columns]
    return data


def _persist_prices(df: pd.DataFrame, destination: Path) -> str:
    """Save the DataFrame, preferring Parquet but falling back to pickle."""
    try:
        df.to_parquet(destination)
        return "parquet"
    except ImportError:
        df.to_pickle(destination)
        return "pickle"


def _normalize_tickers(tickers: Iterable[str]) -> List[str]:
    normalized: List[str] = []
    for ticker in tickers:
        if not ticker:
            continue
        candidate = ticker.strip().upper()
        if candidate:
            normalized.append(candidate)
    return normalized


def _drop_short_history(df: pd.DataFrame, required_days: int) -> tuple[pd.DataFrame, List[str]]:
    if required_days <= 0 or df.empty:
        return df, []
    counts = df.notna().sum()
    short_cols = counts[counts < required_days].index.tolist()
    if short_cols:
        df = df.drop(columns=short_cols)
    return df, short_cols


def _unique_preserve_order(items: Iterable[str]) -> List[str]:
    seen = set()
    ordered: List[str] = []
    for item in items:
        if item and item not in seen:
            seen.add(item)
            ordered.append(item)
    return ordered


def _read_ticker_file(path: Path) -> List[str]:
    if not path.exists():
        raise FileNotFoundError(f"Ticker file not found: {path}")
    content = path.read_text(encoding="utf-8").splitlines()
    return _normalize_tickers(content)


def resolve_tickers(cli_tickers: Iterable[str], tickers_file: str | None) -> List[str]:
    if tickers_file:
        return _read_ticker_file(Path(tickers_file))
    return _normalize_tickers(cli_tickers)


def parse_args(argv: List[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download historical prices to parquet.")
    parser.add_argument(
        "--tickers",
        nargs="+",
        default=DEFAULT_TICKERS,
        help="Ticker list passed via CLI (ignored if --tickers-file is provided).",
    )
    parser.add_argument(
        "--tickers-file",
        default=None,
        help="Optional text file (one ticker per line). Overrides --tickers.",
    )
    parser.add_argument("--start", default="2018-01-01", help="Start date (YYYY-MM-DD)")
    parser.add_argument("--end", default="2025-01-01", help="End date (YYYY-MM-DD)")
    parser.add_argument(
        "--min-years",
        type=float,
        default=3.0,
        help="Minimum years of history required to keep a ticker (default: 3).",
    )
    parser.add_argument(
        "--output",
        default=str(DATA_DIR / "prices.parquet"),
        help="Output file path (Parquet or pickle fallback).",
    )
    return parser.parse_args(argv)


def main(argv: List[str] | None = None) -> None:
    args = parse_args(argv or sys.argv[1:])
    tickers = resolve_tickers(args.tickers, args.tickers_file)
    df = fetch_prices(
        tickers,
        start=args.start,
        end=args.end,
        destination=Path(args.output),
        min_years=args.min_years,
    )
    storage_format = df.attrs.get("storage_format", "parquet")
    skipped = df.attrs.get("skipped", [])
    if skipped:
        print(f"Skipped (no/short data): {', '.join(skipped)}")
    print(f"Kept {df.shape[1]} tickers.")
    print(
        f"Saved {df.shape[0]} rows x {df.shape[1]} cols spanning "
        f"{df.index.min().date()} -> {df.index.max().date()} to {args.output} "
        f"(storage format: {storage_format})."
    )


if __name__ == "__main__":
    main()
