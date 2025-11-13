from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Optional

import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.append(str(ROOT_DIR))

from src import backtest, config, indicators, metrics, portfolio, report

DATA_PATH = ROOT_DIR / "data" / "prices.parquet"


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="In-sample / out-of-sample backtest.")
    parser.add_argument("--lookback_months", type=float, default=config.BASELINE["lookback_months"])
    parser.add_argument("--top", type=int, default=config.BASELINE["top_n"])
    parser.add_argument("--bottom", type=int, default=config.LS["bottom_n"])
    parser.add_argument("--gross", type=float, default=config.LS["gross"])
    parser.add_argument("--costs_bps", type=float, default=config.BASELINE["costs_bps"])
    parser.add_argument("--borrow_bps", type=float, default=config.LS["borrow_cost_bps"])
    parser.add_argument("--long_only", type=int, choices=[0, 1], default=1 if config.BASELINE["long_only"] else 0)
    parser.add_argument("--long_short", type=int, choices=[0, 1], default=0)
    parser.add_argument("--cap", type=float, default=config.BASELINE["cap"])
    parser.add_argument("--gross_max", type=float, default=config.RISK["gross_max"])
    parser.add_argument("--loss_limit_bps", type=float, default=config.RISK["loss_limit_bps"])
    parser.add_argument("--lookback_vol", type=int, default=config.RISK["lookback_vol"])
    parser.add_argument("--target_vol", type=float, default=config.RISK["target_vol"])
    parser.add_argument("--max_leverage", type=float, default=config.RISK["max_leverage"])
    parser.add_argument("--data", type=str, default=str(DATA_PATH))
    return parser.parse_args(argv)


def load_prices(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Price file not found: {path}. Run fetch_prices first.")
    try:
        df = pd.read_parquet(path)
    except (ImportError, ValueError, OSError):
        df = pd.read_pickle(path)
    if not isinstance(df.index, pd.DatetimeIndex):
        raise ValueError("Price data must use a DatetimeIndex.")
    return df.sort_index()


def run_segment(
    px: pd.DataFrame,
    start: str,
    end: str,
    label: str,
    params: argparse.Namespace,
) -> tuple[dict, dict]:
    data = px.loc[start:end]
    data = data.ffill().dropna(axis=1, how="all")
    if data.empty or data.shape[1] == 0:
        raise RuntimeError(f"{label} segment has no usable data.")

    long_short = bool(params.long_short)
    cap = config.LS.get("cap", params.cap) if long_short else params.cap

    signal = indicators.momentum_custom(data, lookback_months=params.lookback_months)
    if long_short:
        weights = portfolio.ranks_to_weights_longshort(
            signal,
            top_n=params.top,
            bottom_n=params.bottom,
            gross=params.gross,
            cap=cap,
        )
    else:
        weights = portfolio.ranks_to_weights(
            signal,
            top_n=params.top,
            long_only=bool(params.long_only),
            cap=cap,
        )
    if weights.empty:
        raise RuntimeError(f"{label} weights are empty; check lookback and data window.")

    borrow = params.borrow_bps if long_short else 0.0
    bt = backtest.vector_bt(
        data,
        weights,
        costs_bps=params.costs_bps,
        borrow_cost_bps=borrow,
        cap=cap,
        gross_max=params.gross_max,
        lookback_vol=params.lookback_vol,
        target_vol=params.target_vol,
        max_leverage=params.max_leverage,
        loss_limit_bps=params.loss_limit_bps,
    )
    stats = metrics.summary(bt["net"], turnover=bt["turnover"])
    stats["TripsLossLimit"] = bt.get("loss_limit_trips", 0)

    report_dir = report.REPORT_DIR
    report_dir.mkdir(parents=True, exist_ok=True)
    equity_path = report_dir / f"{label}_equity.png"
    summary_path = report_dir / f"{label}_summary.csv"

    report.plot_equity(bt["equity"], params.top, params.costs_bps, equity_path)
    report.save_summary_csv(stats, summary_path)

    return stats, {"equity": equity_path, "summary": summary_path}


def main(argv: Optional[list[str]] = None) -> None:
    args = parse_args(argv)
    try:
        px = load_prices(Path(args.data))
    except Exception as exc:
        print(f"Failed to load prices: {exc}")
        sys.exit(1)

    segments = [
        ("is", "2018-01-01", "2021-12-31"),
        ("oos", "2022-01-01", "2025-01-01"),
    ]

    stats_map = {}
    for label, start, end in segments:
        try:
            stats, paths = run_segment(px, start, end, label, args)
            stats_map[label] = stats
            print(
                f"[{label.upper()} {start}->{end}] Sharpe={stats['Sharpe']:.2f} "
                f"MaxDD={stats['MaxDD']:.2%} CAGR={stats['CAGR']:.2%}"
            )
        except Exception as exc:
            print(f"{label.upper()} segment failed: {exc}")
            continue

    if "is" in stats_map and "oos" in stats_map:
        print(
            f"Sharpe IS {stats_map['is']['Sharpe']:.2f} vs OOS {stats_map['oos']['Sharpe']:.2f} | "
            f"MaxDD IS {stats_map['is']['MaxDD']:.2%} vs OOS {stats_map['oos']['MaxDD']:.2%} | "
            f"CAGR IS {stats_map['is']['CAGR']:.2%} vs OOS {stats_map['oos']['CAGR']:.2%}"
        )


if __name__ == "__main__":
    main()
