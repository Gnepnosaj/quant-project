from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import pandas as pd

from . import backtest, config, indicators, metrics, portfolio, report

ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data"
DATA_PATH = DATA_DIR / "prices.parquet"
VOLUME_PATH = DATA_DIR / "volume.parquet"
SECTOR_MAP_PATH = DATA_DIR / "sector_map.csv"
MARKET_PROXY_PATH = DATA_DIR / "market_proxy.parquet"
BETAS_TEMPLATE = "betas_{proxy}_{window}.parquet"
DEFAULT_LOOKBACK = config.BASELINE["lookback_months"]


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run a monthly Top-N momentum backtest.")
    parser.add_argument("--top", type=int, default=config.BASELINE["top_n"], help="Top-N universe size.")
    parser.add_argument(
        "--costs_bps",
        type=float,
        default=config.BASELINE["costs_bps"],
        help="One-way trading cost in bps.",
    )
    parser.add_argument(
        "--long_only",
        type=int,
        choices=[0, 1],
        default=1 if config.BASELINE["long_only"] else 0,
        help="1=Long-only portfolio (default).",
    )
    parser.add_argument(
        "--lookback_months",
        type=float,
        default=DEFAULT_LOOKBACK,
        help="Momentum lookback in months for the long leg (default baseline).",
    )
    parser.add_argument(
        "--long_short",
        type=int,
        choices=[0, 1],
        default=0,
        help="Set to 1 to run the long-short configuration (Top vs Bottom).",
    )
    parser.add_argument(
        "--bottom",
        type=int,
        default=config.LS["bottom_n"],
        help="Bottom-N size for short legs (only used when --long_short=1).",
    )
    parser.add_argument(
        "--gross",
        type=float,
        default=config.LS["gross"],
        help="Target gross exposure (|w| sum) for long-short mode.",
    )
    parser.add_argument(
        "--borrow_bps",
        type=float,
        default=config.LS["borrow_cost_bps"],
        help="Borrow cost in bps (annualized, converted to daily) for shorts.",
    )
    parser.add_argument(
        "--cap",
        type=float,
        default=0.05,
        help="Per-name absolute weight cap (applies to both long-only and long-short).",
    )
    parser.add_argument(
        "--sector_neutral",
        type=int,
        choices=[0, 1],
        default=0,
        help="If 1, enforce per-sector neutral allocations (requires sector_map.csv).",
    )
    parser.add_argument(
        "--gross_max",
        type=float,
        default=config.RISK["gross_max"],
        help="Maximum gross exposure after risk clamp.",
    )
    parser.add_argument(
        "--loss_limit_bps",
        type=float,
        default=config.RISK["loss_limit_bps"],
        help="Daily loss limit in bps before flattening positions (set 0 or large value to disable).",
    )
    parser.add_argument(
        "--lookback_vol",
        type=int,
        default=config.RISK["lookback_vol"],
        help="Lookback window (days) for realized volatility targeting.",
    )
    parser.add_argument(
        "--target_vol",
        type=float,
        default=config.RISK["target_vol"],
        help="Annualized target volatility for the strategy (0 disables vol targeting).",
    )
    parser.add_argument(
        "--max_leverage",
        type=float,
        default=config.RISK["max_leverage"],
        help="Maximum leverage multiplier after volatility targeting.",
    )
    parser.add_argument(
        "--beta_neutral",
        type=int,
        choices=[0, 1],
        default=0,
        help="Set to 1 to neutralize portfolio beta vs the market proxy.",
    )
    parser.add_argument(
        "--beta_proxy",
        type=str,
        default="SPY",
        help="Ticker used as the market proxy for beta neutralization.",
    )
    parser.add_argument(
        "--beta_window",
        type=int,
        default=252,
        help="Rolling window (days) for beta estimation (min 126).",
    )
    parser.add_argument("--start", type=str, default=None, help="Start date (YYYY-MM-DD).")
    parser.add_argument("--end", type=str, default=None, help="End date (YYYY-MM-DD).")
    parser.add_argument("--data", type=str, default=str(DATA_PATH), help="Input price file.")
    parser.add_argument(
        "--min_price",
        type=float,
        default=0.0,
        help="Filter out symbols with last close below this USD level (0 disables).",
    )
    parser.add_argument(
        "--dv_window",
        type=int,
        default=20,
        help="Rolling window (trading days) for dollar-volume filtering.",
    )
    parser.add_argument(
        "--min_dollar_vol",
        type=float,
        default=0.0,
        help="Minimum mean dollar volume over dv_window to remain eligible (0 disables).",
    )
    parser.add_argument("--report_dir", type=str, default=None, help="Report output directory.")
    return parser.parse_args(argv)


def load_prices(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(
            f"Price file not found: {path}. Run `python -m src.fetch_prices` first."
        )
    try:
        df = pd.read_parquet(path)
    except (ImportError, ValueError, OSError):
        df = pd.read_pickle(path)

    if not isinstance(df.index, pd.DatetimeIndex):
        raise ValueError("Price data must have a DatetimeIndex.")

    return df


def load_volume(path: Path, index: pd.DatetimeIndex, columns: pd.Index) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(
            f"Volume file not found: {path}. Run `python -m src.fetch_prices` to generate volume data."
        )
    try:
        df = pd.read_parquet(path)
    except (ImportError, ValueError, OSError):
        df = pd.read_pickle(path)
    df = df.sort_index()
    df = df.reindex(index).ffill()
    df = df.reindex(columns=columns, fill_value=0.0)
    return df


def load_sector_map(path: Path, columns: pd.Index) -> pd.Series:
    if not path.exists():
        print(f"Sector map not found at {path}. All tickers will be assigned to 'Other'.")
        return pd.Series("Other", index=columns)
    mapping = {}
    df = pd.read_csv(path)
    for _, row in df.iterrows():
        ticker = str(row.get("ticker", "")).strip().upper()
        sector = str(row.get("sector", "Other")).strip() or "Other"
        if ticker:
            mapping[ticker] = sector
    return pd.Series([mapping.get(col, "Other") for col in columns], index=columns)


def load_market_proxy(path: Path, proxy: str) -> pd.Series:
    if not path.exists():
        raise FileNotFoundError(
            f"Market proxy file not found at {path}. Run `python -m src.fetch_reference` first."
        )
    try:
        df = pd.read_parquet(path)
    except (ImportError, ValueError, OSError):
        df = pd.read_pickle(path)
    proxy = proxy.upper()
    close_col = f"{proxy}_CLOSE"
    if close_col not in df.columns:
        raise ValueError(f"Proxy {proxy} not found in {path}. Available columns: {list(df.columns)}")
    series = df[close_col].sort_index()
    return series


def load_or_compute_betas(
    prices: pd.DataFrame,
    proxy_close: pd.Series,
    window: int,
    proxy: str,
) -> pd.DataFrame:
    cache_name = BETAS_TEMPLATE.format(proxy=proxy.upper(), window=window)
    cache_path = DATA_DIR / cache_name
    if cache_path.exists():
        try:
            betas = pd.read_parquet(cache_path)
        except (ImportError, ValueError, OSError):
            betas = pd.read_pickle(cache_path)
        betas = betas.reindex(prices.index).reindex(columns=prices.columns)
        if not betas.isna().all().all():
            return betas

    returns = prices.pct_change()
    market_ret = proxy_close.pct_change().reindex(prices.index).fillna(0.0)
    var_mkt = market_ret.rolling(window, min_periods=window).var()
    betas = pd.DataFrame(index=prices.index, columns=prices.columns, dtype=float)
    for col in prices.columns:
        cov = returns[col].rolling(window, min_periods=window).cov(market_ret)
        betas[col] = cov / var_mkt
    betas = betas.replace([pd.NA, pd.NaT, float("inf"), -float("inf")], pd.NA)

    try:
        betas.to_parquet(cache_path)
    except Exception:
        betas.to_pickle(cache_path)

    betas = betas.reindex(prices.index).reindex(columns=prices.columns)
    return betas


def maybe_warn_short_sample(px: pd.DataFrame) -> None:
    if px.empty:
        return
    span_years = (px.index[-1] - px.index[0]).days / 365.25
    if span_years < 2:
        print("动量窗口不足，结果仅供演示。", file=sys.stderr)


def build_liquidity_mask(
    prices: pd.DataFrame,
    volume: pd.DataFrame | None,
    min_price: float,
    min_dollar_vol: float,
    dv_window: int,
) -> pd.DataFrame:
    mask = pd.DataFrame(True, index=prices.index, columns=prices.columns)
    if min_price > 0:
        mask &= prices >= min_price
    if min_dollar_vol > 0:
        if volume is None:
            raise ValueError("Dollar-volume filter requested but volume data is unavailable.")
        dollar = (prices * volume).rolling(window=dv_window, min_periods=1).mean()
        mask &= dollar >= min_dollar_vol
    return mask.fillna(False)


def write_run_config(payload: dict, report_dir: Path) -> Path:
    report_dir.mkdir(parents=True, exist_ok=True)
    path = report_dir / "run_config.json"
    with path.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
    return path


def main(argv: Optional[list[str]] = None) -> None:
    args = parse_args(argv)
    data_path = Path(args.data)

    if args.cap <= 0 or args.cap > 1:
        raise ValueError("--cap must be in the range (0, 1].")
    if args.long_short and args.bottom <= 0:
        raise ValueError("--long_short 1 requires --bottom > 0.")
    dv_window = max(1, int(args.dv_window))
    beta_window = max(126, int(args.beta_window))

    try:
        px = load_prices(data_path)
    except Exception as exc:  # pragma: no cover - CLI user feedback
        print(f"Failed to load prices: {exc}")
        sys.exit(1)

    px = px.sort_index()
    if args.start or args.end:
        px = px.loc[args.start:args.end]

    px = px.ffill().dropna(how="all")
    px = px.dropna(axis=1, how="all")

    if px.empty or px.shape[1] == 0:
        print("Price data is empty after filtering. Run src.fetch_prices.py first.")
        sys.exit(1)

    maybe_warn_short_sample(px)

    volume = None
    if args.min_dollar_vol > 0:
        try:
            volume = load_volume(VOLUME_PATH, px.index, px.columns)
        except FileNotFoundError as exc:
            print(exc)
            sys.exit(1)

    liquidity_mask = None
    if args.min_price > 0 or args.min_dollar_vol > 0:
        liquidity_mask = build_liquidity_mask(
            px,
            volume,
            min_price=args.min_price,
            min_dollar_vol=args.min_dollar_vol,
            dv_window=dv_window,
        )

    long_short_mode = bool(args.long_short)
    long_only = False if long_short_mode else bool(args.long_only)
    signal = indicators.momentum_custom(px, lookback_months=args.lookback_months)
    cap = float(args.cap)
    sector_neutral = bool(args.sector_neutral)
    sector_series = load_sector_map(SECTOR_MAP_PATH, px.columns)

    liquidity_monthly = None
    if liquidity_mask is not None:
        signal = signal.where(liquidity_mask)
        liquidity_monthly = (
            liquidity_mask.resample("ME").last().reindex(columns=px.columns).fillna(False)
        )
        filtered_counts = liquidity_monthly.shape[1] - liquidity_monthly.sum(axis=1)
        print(
            f"Liquidity filter: average filtered {filtered_counts.mean():.1f} "
            f"of {liquidity_monthly.shape[1]} names per rebalance."
        )
    beta_neutral = bool(args.beta_neutral)
    betas = None
    if beta_neutral:
        proxy_close = load_market_proxy(MARKET_PROXY_PATH, args.beta_proxy)
        betas = load_or_compute_betas(px, proxy_close, beta_window, args.beta_proxy)

    if long_short_mode:
        weights_m = portfolio.ranks_to_weights_longshort(
            signal,
            top_n=args.top,
            bottom_n=args.bottom,
            gross=args.gross,
            cap=cap,
            sector_series=sector_series if sector_neutral else None,
        )
    else:
        weights_m = portfolio.ranks_to_weights(
            signal,
            top_n=args.top,
            long_only=long_only,
            cap=cap,
            sector_series=sector_series if sector_neutral else None,
        )

    if weights_m.empty:
        print("Generated weights are empty. Check if momentum window has enough data.")
        sys.exit(1)

    borrow_bps = args.borrow_bps if long_short_mode else 0.0
    gross_target = args.gross if long_short_mode else None
    results = backtest.vector_bt(
        px,
        weights_m,
        costs_bps=args.costs_bps,
        borrow_cost_bps=borrow_bps,
        cap=cap,
        gross_max=args.gross_max,
        lookback_vol=args.lookback_vol,
        target_vol=args.target_vol,
        max_leverage=args.max_leverage,
        loss_limit_bps=args.loss_limit_bps,
        beta_neutral=beta_neutral,
        betas=betas,
        gross_target=gross_target,
    )
    report_dir = Path(args.report_dir) if args.report_dir else report.REPORT_DIR
    report_dir.mkdir(parents=True, exist_ok=True)

    stats = metrics.summary(results["net"], turnover=results["turnover"])
    loss_trips = results.get("loss_limit_trips", 0)
    stats["TripsLossLimit"] = loss_trips
    beta_series = results.get("portfolio_beta")
    if beta_series is not None and beta_series.notna().any():
        stats["AvgBeta"] = float(beta_series.mean(skipna=True))
        stats["StdBeta"] = float(beta_series.std(skipna=True))
    eff_weights = results["weights_effective"]
    avg_gross = float(eff_weights.abs().sum(axis=1).mean())
    avg_net = float(eff_weights.sum(axis=1).mean())
    exposures_path = report_dir / "exposures.csv"
    exposures_df = pd.DataFrame(index=eff_weights.index)
    exposures_df["net_exposure"] = eff_weights.sum(axis=1)
    exposures_df["gross_exposure"] = eff_weights.abs().sum(axis=1)
    if sector_neutral:
        sector_exposures = eff_weights.T.groupby(sector_series).sum().T
        renamed = sector_exposures.add_prefix("sector_")
        exposures_df = pd.concat([exposures_df, renamed], axis=1)
        avg_sector_abs = sector_exposures.abs().mean()
        print(
            "Avg sector net exposures: "
            + ", ".join(f"{sec}={val:.3f}" for sec, val in avg_sector_abs.items())
        )
    portfolio_beta_series = results.get("portfolio_beta")
    if portfolio_beta_series is not None:
        exposures_df["beta"] = portfolio_beta_series
    exposures_df.to_csv(exposures_path)
    report_paths = report.generate_report_assets(
        results,
        stats,
        top_n=args.top,
        costs_bps=args.costs_bps,
        output_dir=report_dir,
    )

    run_details = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "data_file": str(data_path),
        "start": args.start or str(px.index[0].date()),
        "end": args.end or str(px.index[-1].date()),
        "lookback_months": args.lookback_months,
        "top_n": args.top,
        "bottom_n": args.bottom if long_short_mode else None,
        "costs_bps": args.costs_bps,
        "borrow_cost_bps": args.borrow_bps if long_short_mode else 0.0,
        "long_only": long_only,
        "long_short": long_short_mode,
        "cap": cap,
        "gross": args.gross if long_short_mode else None,
        "gross_max": args.gross_max,
        "risk": {
            "loss_limit_bps": args.loss_limit_bps,
            "lookback_vol": args.lookback_vol,
            "target_vol": args.target_vol,
            "max_leverage": args.max_leverage,
        },
        "liquidity_filter": {
            "min_price": args.min_price,
            "min_dollar_vol": args.min_dollar_vol,
            "dv_window": dv_window,
        },
        "beta_neutral": beta_neutral,
        "beta_proxy": args.beta_proxy if beta_neutral else None,
        "beta_window": beta_window if beta_neutral else None,
        "rows": int(px.shape[0]),
        "assets": int(px.shape[1]),
        "stats": stats,
        "avg_gross": avg_gross,
        "avg_net": avg_net,
        "sector_neutral": sector_neutral,
        "exposures_csv": str(exposures_path) if sector_neutral else None,
    }
    run_config_path = write_run_config(run_details, report_dir)

    msg_parts = [
        f"Sample {px.index[0].date()} -> {px.index[-1].date()}",
        f"Assets: {px.shape[1]}",
        f"Top-N: {args.top}",
    ]
    if long_short_mode:
        msg_parts.append(f"Bottom-N: {args.bottom}")
        msg_parts.append(f"Gross: {args.gross:.2f}")
        msg_parts.append(f"Borrow: {borrow_bps:.1f} bps")
    msg_parts.extend(
        [
            f"Cost: {args.costs_bps:.1f} bps",
            f"Cap: {cap:.3f}",
            f"Lookback: {args.lookback_months}m",
        ]
    )
    sample_msg = " | ".join(msg_parts)
    metrics_msg = (
        f"Sharpe {stats['Sharpe']:.2f} | MaxDD {stats['MaxDD']:.2%} | CAGR {stats['CAGR']:.2%}"
    )
    if "AvgBeta" in stats:
        metrics_msg += f" | AvgBeta {stats['AvgBeta']:.4f}"
    if "StdBeta" in stats:
        metrics_msg += f" | StdBeta {stats['StdBeta']:.4f}"
    print(sample_msg)
    print(metrics_msg)
    beta_print = ""
    if "AvgBeta" in stats:
        beta_print += f" | AvgBeta {stats['AvgBeta']:.4f}"
    if "StdBeta" in stats:
        beta_print += f" | StdBeta {stats['StdBeta']:.4f}"
    print(
        f"AvgGross {avg_gross:.4f} | AvgNet {avg_net:.4f}{beta_print} | LossLimit trips {loss_trips}"
    )
    print(f"Reports saved to {report_paths['equity'].parent}")
    print(f"Run configuration recorded at {run_config_path}")


if __name__ == "__main__":
    main()
