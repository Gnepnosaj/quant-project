from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Iterable, List

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402  (import after backend selection)

ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT_DIR / "data" / "prices.parquet"
PLOT_PATH = ROOT_DIR / "data" / "prices_plot.png"
DEFAULT_TICKERS = ["AAPL", "MSFT", "GOOGL"]


def load_prices(source: Path) -> pd.DataFrame:
    if not source.exists():
        raise FileNotFoundError(f"Data file not found: {source}")

    try:
        return pd.read_parquet(source)
    except ImportError:
        return pd.read_pickle(source)
    except (ValueError, OSError):
        # Handle the fallback pickle format generated when pyarrow is unavailable.
        return pd.read_pickle(source)


def prepare_subset(
    df: pd.DataFrame,
    tickers: Iterable[str] | None,
    start: str | None,
    end: str | None,
) -> pd.DataFrame:
    df = df.sort_index()
    if start or end:
        df = df.loc[start:end]

    tickers = [t.upper() for t in tickers] if tickers else []
    if tickers:
        available = [t for t in tickers if t in df.columns]
        if not available:
            raise ValueError("None of the requested tickers are in the data file.")
        subset = df[available]
    else:
        subset = df.iloc[:, :3]
        if subset.empty:
            raise ValueError("Price file does not contain enough columns to plot.")

    subset = subset.ffill().dropna(how="all")
    if subset.empty:
        raise ValueError("Subset is empty after forward-filling.")

    return subset


def normalize_prices(df: pd.DataFrame) -> pd.DataFrame:
    first = df.iloc[0]
    # Avoid division by zero -> replace zeros with NaN then forward fill again.
    first = first.replace({0: pd.NA}).ffill().bfill()
    normalized = df.divide(first)
    return normalized


def plot_prices(
    df: pd.DataFrame,
    output: Path,
    title: str = "Standardized Price History",
) -> Path:
    fig, ax = plt.subplots(figsize=(10, 6))
    for column in df.columns[:3]:
        ax.plot(df.index, df[column], label=column)

    ax.set_title(title)
    ax.set_ylabel("Normalized price (start = 1.0)")
    ax.set_xlabel("Date")
    ax.legend()
    ax.grid(alpha=0.3, linewidth=0.8)
    fig.tight_layout()

    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=150)
    plt.close(fig)
    return output


def parse_args(argv: List[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plot normalized price series.")
    parser.add_argument(
        "--tickers",
        nargs="+",
        default=None,
        help="Tickers to plot (defaults to the first 3 columns in the file).",
    )
    parser.add_argument("--start", default=None, help="Start date for the plot window.")
    parser.add_argument("--end", default=None, help="End date for the plot window.")
    parser.add_argument(
        "--data",
        default=str(DATA_PATH),
        help="Input Parquet file produced by fetch_prices.py",
    )
    parser.add_argument(
        "--output",
        default=str(PLOT_PATH),
        help="Destination path for the PNG chart.",
    )
    return parser.parse_args(argv)


def main(argv: List[str] | None = None) -> None:
    args = parse_args(argv or sys.argv[1:])
    df = load_prices(Path(args.data))
    subset = prepare_subset(df, args.tickers, args.start, args.end)
    standardized = normalize_prices(subset)
    plot_path = plot_prices(standardized, Path(args.output))
    print(f"Saved plot with {len(standardized.columns)} series to {plot_path}.")


if __name__ == "__main__":
    main()
