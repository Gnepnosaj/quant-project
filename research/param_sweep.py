from __future__ import annotations

import argparse
import itertools
import math
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Sequence

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

# Ensure project modules (src.*) are importable when running as a script.
ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
if str(ROOT_DIR) not in sys.path:
    sys.path.append(str(ROOT_DIR))

from src import backtest, metrics, portfolio  # noqa: E402

REPORT_DIR = ROOT_DIR / "report"
DEFAULT_LOOKBACKS = [6, 9, 12]
DEFAULT_TOPS = [5, 10, 20, 30]
DEFAULT_COSTS = [5, 10, 20, 30, 50]


def load_prices(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Price file not found: {path}. Run fetch_prices first.")
    try:
        df = pd.read_parquet(path)
    except (ImportError, ValueError, OSError):
        df = pd.read_pickle(path)

    if not isinstance(df.index, pd.DatetimeIndex):
        raise ValueError("Price data index must be datetime.")

    return df.sort_index()


def compute_momentum(px: pd.DataFrame, lookback_months: int) -> pd.DataFrame:
    """Generalized (L-1) momentum where L is lookback_months in trading days."""
    if px.empty:
        return px.copy()

    px = px.sort_index()
    returns = px.pct_change()
    growth = 1.0 + returns

    long_window = max(int(round(21 * lookback_months)), 22)
    short_window = 21

    def _roll_prod(arr: np.ndarray) -> float:
        return float(np.prod(arr) - 1.0)

    r_long = growth.rolling(long_window, min_periods=long_window).apply(_roll_prod, raw=True)
    r_short = growth.rolling(short_window, min_periods=short_window).apply(_roll_prod, raw=True)
    momentum = r_long - r_short
    return momentum


def build_weights(signal: pd.DataFrame, top_n: int, long_only: bool = True, cap: float = 0.05) -> pd.DataFrame:
    return portfolio.ranks_to_weights(signal, top_n=top_n, long_only=long_only, cap=cap)


def run_once(
    px: pd.DataFrame,
    lookback: int,
    top_n: int,
    costs_bps: float,
    cap: float = 0.05,
) -> Dict[str, float]:
    signal = compute_momentum(px, lookback)
    weights = build_weights(signal, top_n, long_only=True, cap=cap)
    if weights.empty:
        raise RuntimeError("Weights DataFrame is empty; check signal or lookback window.")

    bt = backtest.vector_bt(px, weights, costs_bps=costs_bps)
    stats = metrics.summary(bt["net"], turnover=bt["turnover"])

    result = {
        "lookback_months": lookback,
        "top_n": top_n,
        "costs_bps": costs_bps,
    }
    result.update(stats)
    return result


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Parameter sweep for momentum strategy.")
    parser.add_argument("--start", type=str, default=None, help="Start date (YYYY-MM-DD)")
    parser.add_argument("--end", type=str, default=None, help="End date (YYYY-MM-DD)")
    parser.add_argument(
        "--lookbacks",
        type=int,
        nargs="+",
        default=DEFAULT_LOOKBACKS,
        help=f"Lookback months (default: {DEFAULT_LOOKBACKS})",
    )
    parser.add_argument(
        "--tops",
        type=int,
        nargs="+",
        default=DEFAULT_TOPS,
        help=f"Top-N values (default: {DEFAULT_TOPS})",
    )
    parser.add_argument(
        "--costs",
        type=float,
        nargs="+",
        default=DEFAULT_COSTS,
        help=f"Trading costs in bps (default: {DEFAULT_COSTS})",
    )
    parser.add_argument(
        "--data",
        type=str,
        default=str(ROOT_DIR / "data" / "prices.parquet"),
        help="Input price file (default: data/prices.parquet).",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=str(REPORT_DIR),
        help="Directory for CSVs/plots (default: report/).",
    )
    return parser.parse_args(argv)


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def _plot_heatmap(
    data: pd.DataFrame,
    lookback: int,
    metric: str,
    cmap: str,
    path: Path,
    fmt: str = ".2f",
) -> None:
    if data.empty:
        return

    top_values = sorted(data.columns)
    cost_values = sorted(data.index)
    matrix = data.loc[cost_values, top_values].values

    fig, ax = plt.subplots(figsize=(6, 4))
    im = ax.imshow(matrix, aspect="auto", cmap=cmap, origin="lower")

    ax.set_xticks(range(len(top_values)))
    ax.set_xticklabels(top_values)
    ax.set_yticks(range(len(cost_values)))
    ax.set_yticklabels(cost_values)
    ax.set_xlabel("Top-N")
    ax.set_ylabel("Costs (bps)")
    ax.set_title(f"{metric} | lookback={lookback}m")

    for (i, j), val in np.ndenumerate(matrix):
        if math.isnan(val):
            text = "nan"
        else:
            text = f"{val:{fmt}}"
        ax.text(j, i, text, ha="center", va="center", color="black", fontsize=9)

    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    px = load_prices(Path(args.data))
    if args.start or args.end:
        px = px.loc[args.start:args.end]
    px = px.ffill().dropna(axis=1, how="all")

    if px.empty:
        raise RuntimeError("Price data is empty after applying date filters.")

    lookbacks = sorted(set(args.lookbacks))
    tops = sorted(set(args.tops))
    costs = sorted(set(args.costs))

    output_dir = ensure_dir(Path(args.output_dir))
    results: List[Dict[str, float]] = []

    for lookback in lookbacks:
        min_days = int(round(21 * lookback)) + 21
        if len(px) < min_days:
            print(f"[lb={lookback}] skipped: sample shorter than {min_days} days.")
            continue

        for top_n, cost in itertools.product(tops, costs):
            try:
                res = run_once(px, lookback, top_n, cost)
                results.append(res)
                sharpe = res.get("Sharpe", float("nan"))
                maxdd = res.get("MaxDD", float("nan"))
                print(f"[lb={lookback} N={top_n} c={cost}] Sharpe={sharpe:.2f} MaxDD={maxdd:.2%}")
            except Exception as exc:
                print(f"[lb={lookback} N={top_n} c={cost}] failed: {exc}")
                continue

    if not results:
        print("No successful parameter runs; nothing to save.")
        return

    results_df = pd.DataFrame(results)
    results_path = output_dir / "sweep_results.csv"
    results_df.to_csv(results_path, index=False)

    best_records = []
    for lookback in lookbacks:
        subset = results_df[results_df["lookback_months"] == lookback]
        if subset.empty:
            continue
        subset = subset.dropna(subset=["Sharpe"])
        if subset.empty:
            continue
        best_idx = subset["Sharpe"].idxmax()
        best_records.append(subset.loc[best_idx])

        pivot_sharpe = subset.pivot_table(
            index="costs_bps",
            columns="top_n",
            values="Sharpe",
            aggfunc="mean",
        )
        pivot_maxdd = subset.pivot_table(
            index="costs_bps",
            columns="top_n",
            values="MaxDD",
            aggfunc="mean",
        )

        _plot_heatmap(
            pivot_sharpe,
            lookback,
            metric="Sharpe",
            cmap="RdYlGn",
            path=output_dir / f"heatmap_sharpe_lb{lookback}.png",
        )
        _plot_heatmap(
            pivot_maxdd,
            lookback,
            metric="MaxDD",
            cmap="YlGnBu",
            path=output_dir / f"heatmap_maxdd_lb{lookback}.png",
        )

    if best_records:
        best_df = pd.DataFrame(best_records)
        best_df.to_csv(output_dir / "sweep_best.csv", index=False)
    else:
        print("No best records to save (possibly all Sharpe were NaN).")


if __name__ == "__main__":
    main()
