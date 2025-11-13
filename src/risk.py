from __future__ import annotations

import math
from typing import Optional

import numpy as np
import pandas as pd


def apply_vol_target(
    weights_d: pd.DataFrame,
    returns_d: pd.DataFrame,
    lookback: int = 21,
    target_vol: float = 0.15,
    max_leverage: float = 2.0,
) -> pd.DataFrame:
    """
    Scale daily weights so that realized volatility approximates the target.
    """

    if weights_d.empty:
        return weights_d.copy()

    weights = weights_d.sort_index().copy()
    returns = returns_d.reindex(weights.index).fillna(0.0)
    aligned_returns = returns[weights.columns]

    portfolio_ret = (weights.shift(1).fillna(0.0) * aligned_returns).sum(axis=1)
    realized = (
        portfolio_ret.rolling(window=max(1, lookback), min_periods=1).std(ddof=0)
        * math.sqrt(252)
    )

    scale = pd.Series(target_vol, index=weights.index) / realized.replace(0, np.nan)
    scale = scale.clip(lower=0.0, upper=max_leverage)
    scale = scale.replace([np.inf, -np.inf], max_leverage).fillna(1.0)

    scaled = weights.mul(scale, axis=0)
    return scaled


def clamp_limits(
    weights_d: pd.DataFrame,
    cap: Optional[float] = 0.05,
    gross_max: Optional[float] = 1.5,
) -> pd.DataFrame:
    """
    Enforce single-name caps and gross exposure limits on a daily weight matrix.
    """

    if weights_d.empty:
        return weights_d.copy()

    weights = weights_d.copy()
    if cap is not None and cap > 0:
        weights = weights.clip(lower=-cap, upper=cap)

    if gross_max is None or gross_max <= 0:
        return weights

    gross = weights.abs().sum(axis=1)
    factors = pd.Series(1.0, index=weights.index)
    mask = gross > gross_max
    factors.loc[mask] = gross_max / gross.loc[mask]

    limited = weights.mul(factors, axis=0)
    return limited
