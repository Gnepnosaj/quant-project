from __future__ import annotations

import numpy as np
import pandas as pd


def momentum_custom(
    px: pd.DataFrame,
    lookback_months: int = 12,
    short_months: int = 1,
) -> pd.DataFrame:
    """
    Generalized (lookback - short) momentum signal in daily frequency.

    Parameters
    ----------
    px : pd.DataFrame
        Forward-filled price series (index=dates, columns=tickers).
    lookback_months : int, default 12
        Long window expressed in trading months (~21 business days per month).
    short_months : int, default 1
        Short window in trading months.
    """

    if px.empty:
        return px.copy()

    px = px.sort_index()
    returns = px.pct_change()
    growth = 1.0 + returns

    long_window = max(int(round(21 * lookback_months)), 22)
    short_window = max(int(round(21 * short_months)), 1)

    def _rolling_prod_minus_one(arr: np.ndarray) -> float:
        return float(np.prod(arr) - 1.0)

    r_long = growth.rolling(window=long_window, min_periods=long_window).apply(
        _rolling_prod_minus_one,
        raw=True,
    )
    r_short = growth.rolling(window=short_window, min_periods=short_window).apply(
        _rolling_prod_minus_one,
        raw=True,
    )

    momentum = r_long - r_short
    return momentum


def momentum_12_1(px: pd.DataFrame) -> pd.DataFrame:
    """Backward compatibility wrapper for the classic 12-1 momentum."""
    return momentum_custom(px, lookback_months=12, short_months=1)
