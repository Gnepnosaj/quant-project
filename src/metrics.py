from __future__ import annotations

import math
from typing import Dict, Optional

import numpy as np
import pandas as pd


def summary(
    net: pd.Series,
    freq: int = 252,
    turnover: Optional[pd.Series] = None,
) -> Dict[str, float]:
    """
    Compute performance statistics from a net return series.
    """

    if net is None or net.empty:
        return {
            "CAGR": float("nan"),
            "Vol": float("nan"),
            "Sharpe": float("nan"),
            "MaxDD": float("nan"),
            "Calmar": float("nan"),
            "WinRate": float("nan"),
            "AvgTurnover": float("nan"),
        }

    net = net.dropna()
    if net.empty:
        return {
            "CAGR": float("nan"),
            "Vol": float("nan"),
            "Sharpe": float("nan"),
            "MaxDD": float("nan"),
            "Calmar": float("nan"),
            "WinRate": float("nan"),
            "AvgTurnover": float("nan"),
        }

    equity = (1.0 + net).cumprod()
    periods = len(net)
    years = periods / freq if freq else math.nan
    total_return = equity.iloc[-1] if not equity.empty else math.nan

    if years and years > 0 and total_return > 0:
        cagr = total_return ** (1.0 / years) - 1.0
    else:
        cagr = math.nan

    ann_vol = net.std(ddof=0) * math.sqrt(freq)
    ann_return = net.mean() * freq
    sharpe = ann_return / ann_vol if ann_vol and ann_vol != 0 else math.nan

    drawdown = equity / equity.cummax() - 1.0
    max_dd = drawdown.min() if not drawdown.empty else math.nan
    calmar = cagr / abs(max_dd) if max_dd is not None and max_dd < 0 else math.nan

    win_rate = float((net > 0).mean()) if periods else math.nan
    avg_turnover = float(turnover.mean()) if turnover is not None and not turnover.empty else math.nan

    return {
        "CAGR": float(cagr) if cagr == cagr else math.nan,
        "Vol": float(ann_vol) if ann_vol == ann_vol else math.nan,
        "Sharpe": float(sharpe) if sharpe == sharpe else math.nan,
        "MaxDD": float(max_dd) if max_dd == max_dd else math.nan,
        "Calmar": float(calmar) if calmar == calmar else math.nan,
        "WinRate": win_rate,
        "AvgTurnover": avg_turnover,
    }
