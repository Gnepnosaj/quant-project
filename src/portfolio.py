from __future__ import annotations

from collections import defaultdict
from typing import Dict, Iterable, List, Tuple

import pandas as pd


def ranks_to_weights(
    signal: pd.DataFrame,
    top_n: int = 20,
    long_only: bool = True,
    cap: float = 0.05,
    sector_series: pd.Series | None = None,
) -> pd.DataFrame:
    """
    Convert momentum ranks into monthly target weights.

    Parameters
    ----------
    signal : pd.DataFrame
        Momentum scores at daily frequency.
    top_n : int, default 20
        Number of names to hold each month.
    long_only : bool, default True
        Currently only long-only portfolios are supported.
    cap : float, default 0.05
        Maximum allocation per name before normalization.

    Returns
    -------
    pd.DataFrame
        Monthly weights sampled at month end (index = month end timestamp).
    """

    if signal.empty:
        return pd.DataFrame(columns=signal.columns, dtype=float)

    if not long_only:
        raise NotImplementedError("long_only=False is not supported yet.")

    # pandas >=3.0 prefers explicit 'ME' (month end) to avoid deprecation warnings.
    monthly = signal.resample("ME").last()
    monthly = monthly.dropna(how="all")
    if monthly.empty:
        return pd.DataFrame(columns=signal.columns, dtype=float)

    weight_frames: list[pd.Series] = []
    columns = signal.columns
    max_cap = float(cap) if cap is not None else None

    sector_series = _coerce_sector_series(sector_series, columns)

    for ts, row in monthly.iterrows():
        row = row.dropna()
        weights = pd.Series(0.0, index=columns, name=ts)
        if row.empty:
            weight_frames.append(weights)
            continue

        take = min(top_n, len(row))
        if sector_series is not None:
            selected = _select_by_sector(row, sector_series, take, highest=True)
        else:
            selected = row.nlargest(take)
        base_weight = 1.0 / len(selected) if len(selected) else 0.0
        weights.loc[selected.index] = base_weight

        if max_cap is not None:
            weights = weights.clip(upper=max_cap)

        total = weights.sum()
        if total > 0:
            weights /= total

        weight_frames.append(weights)

    weights_df = pd.DataFrame(weight_frames)
    return weights_df


def ranks_to_weights_longshort(
    signal: pd.DataFrame,
    top_n: int = 10,
    bottom_n: int = 10,
    gross: float = 1.0,
    cap: float = 0.05,
    sector_series: pd.Series | None = None,
) -> pd.DataFrame:
    """
    Convert momentum ranks into long/short weights with approximately zero net exposure.

    Parameters
    ----------
    signal : pd.DataFrame
        Momentum scores at daily frequency.
    top_n : int
        Number of long positions (highest ranks).
    bottom_n : int
        Number of short positions (lowest ranks).
    gross : float
        Target gross exposure (sum of abs weights).
    cap : float
        Absolute cap per name.
    """

    if signal.empty:
        return pd.DataFrame(columns=signal.columns, dtype=float)

    monthly = signal.resample("ME").last().dropna(how="all")
    if monthly.empty:
        return pd.DataFrame(columns=signal.columns, dtype=float)

    columns = signal.columns
    gross = float(max(gross, 0.0))
    half_gross = gross / 2.0
    max_cap = float(cap) if cap is not None else None
    frames: list[pd.Series] = []

    sector_series = _coerce_sector_series(sector_series, columns)

    for ts, row in monthly.iterrows():
        row = row.dropna()
        weights = pd.Series(0.0, index=columns, name=ts)
        if row.empty or gross == 0:
            frames.append(weights)
            continue

        if sector_series is not None:
            long_candidates = _select_by_sector(row, sector_series, min(top_n, len(row)), highest=True)
            temp_row = row.drop(long_candidates.index, errors="ignore")
            short_candidates = _select_by_sector(temp_row, sector_series, min(bottom_n, len(temp_row)), highest=False)
        else:
            long_candidates = row.nlargest(min(top_n, len(row))) if top_n > 0 else pd.Series(dtype=float)
            rem = row.drop(long_candidates.index, errors="ignore")
            short_candidates = rem.nsmallest(min(bottom_n, len(rem))) if bottom_n > 0 else pd.Series(dtype=float)

        if long_candidates.empty and short_candidates.empty:
            frames.append(weights)
            continue

        if not long_candidates.empty and half_gross > 0:
            long_weight = half_gross / len(long_candidates)
            weights.loc[long_candidates.index] = long_weight

        if not short_candidates.empty and half_gross > 0:
            short_weight = half_gross / len(short_candidates)
            weights.loc[short_candidates.index] = -short_weight

        if max_cap is not None:
            weights = weights.clip(lower=-max_cap, upper=max_cap)

        pos_mask = weights > 0
        pos_sum = weights[pos_mask].sum()
        if pos_sum > 0 and half_gross > 0:
            weights.loc[pos_mask] = weights[pos_mask] * (half_gross / pos_sum)

        neg_mask = weights < 0
        neg_sum = weights[neg_mask].abs().sum()
        if neg_sum > 0 and half_gross > 0:
            weights.loc[neg_mask] = weights[neg_mask] * (half_gross / neg_sum)

        frames.append(weights)

    return pd.DataFrame(frames)


def _coerce_sector_series(sector_series: pd.Series | None, columns: Iterable[str]) -> pd.Series | None:
    if sector_series is None:
        return None
    return pd.Series([sector_series.get(col, "Other") for col in columns], index=columns)


def _select_by_sector(
    row: pd.Series,
    sector_series: pd.Series,
    slots: int,
    highest: bool = True,
) -> pd.Series:
    if slots <= 0 or row.empty:
        return row.iloc[0:0]

    sectors = sector_series.loc[row.index].fillna("Other")
    sector_counts = sectors.value_counts()

    quotas = _compute_sector_quotas(sector_counts, slots)
    order = row.sort_values(ascending=not highest)

    picks: List[Tuple[str, float]] = []
    used = defaultdict(int)
    for ticker, value in order.items():
        sector = sectors[ticker]
        if used[sector] >= quotas.get(sector, 0):
            continue
        picks.append((ticker, value))
        used[sector] += 1
        if len(picks) >= slots:
            break

    if len(picks) < slots:
        needed = slots - len(picks)
        remaining = order.drop(index=[t for t, _ in picks], errors="ignore")
        for ticker, value in remaining.items():
            picks.append((ticker, value))
            if len(picks) >= slots:
                break

    if not picks:
        return row.iloc[0:0]
    return pd.Series(dict(picks))


def _compute_sector_quotas(sector_counts: pd.Series, total_slots: int) -> Dict[str, int]:
    if total_slots <= 0 or sector_counts.empty:
        return {sec: 0 for sec in sector_counts.index}

    total = sector_counts.sum()
    raw = sector_counts / total * total_slots
    quotas = raw.astype(int)
    remainder = total_slots - quotas.sum()
    if remainder > 0:
        frac = (raw - quotas).sort_values(ascending=False)
        for sector in frac.index:
            if remainder == 0:
                break
            quotas[sector] += 1
            remainder -= 1
    quotas = quotas.clip(upper=sector_counts)
    return quotas.to_dict()
