from __future__ import annotations

from typing import Dict

import pandas as pd

from . import risk


def _expand_monthly_weights(w_m: pd.DataFrame, target_index: pd.DatetimeIndex) -> pd.DataFrame:
    if w_m.empty:
        return pd.DataFrame(0.0, index=target_index, columns=w_m.columns)

    combined_index = target_index.union(w_m.index)
    expanded = (
        w_m.reindex(combined_index)
        .sort_index()
        .ffill()
        .fillna(0.0)
    )
    aligned = expanded.reindex(target_index).fillna(0.0)
    return aligned


def vector_bt(
    px: pd.DataFrame,
    w_m: pd.DataFrame,
    costs_bps: float = 10.0,
    borrow_cost_bps: float = 0.0,
    cap: float = 0.05,
    gross_max: float = 1.5,
    lookback_vol: int = 21,
    target_vol: float = 0.15,
    max_leverage: float = 2.0,
    loss_limit_bps: float = 100.0,
    beta_neutral: bool = False,
    betas: pd.DataFrame | None = None,
    gross_target: float | None = None,
) -> Dict[str, pd.Series]:
    """
    Vectorized backtest with optional long-short and risk overlays.
    """

    if px.empty:
        raise ValueError("Price DataFrame is empty.")

    px = px.sort_index()
    px = px.ffill().dropna(how="all")
    if px.empty:
        raise ValueError("Price data becomes empty after forward filling.")

    gross_target = gross_target if gross_target and gross_target > 0 else None

    aligned_weights = w_m.reindex(columns=px.columns, fill_value=0.0)
    daily_weights = _expand_monthly_weights(aligned_weights, px.index).fillna(0.0)

    daily_weights = daily_weights.clip(lower=-cap, upper=cap)
    daily_weights = _enforce_long_short_constraints(daily_weights, gross_target)

    returns = px.pct_change().fillna(0.0)

    if beta_neutral:
        if betas is None:
            raise ValueError("Beta neutral mode requires betas data.")
        betas = betas.reindex(px.index).reindex(columns=px.columns).shift(1)
        daily_weights = _apply_beta_neutral(daily_weights, betas, gross_target, cap)

    clamped = daily_weights

    if target_vol and target_vol > 0:
        scaled = risk.apply_vol_target(
            clamped,
            returns,
            lookback=lookback_vol,
            target_vol=target_vol,
            max_leverage=max_leverage,
        ).reindex(px.index).fillna(0.0)
    else:
        scaled = daily_weights

    scaled = _enforce_long_short_constraints(scaled, gross_target)
    scaled = _recentre_net_exposure(scaled, gross_target)
    scaled = risk.clamp_limits(scaled, cap=None, gross_max=gross_max).reindex(px.index).fillna(0.0)
    scaled = scaled.clip(lower=-cap, upper=cap)
    scaled = _enforce_long_short_constraints(scaled, gross_target)
    scaled = _recentre_net_exposure(scaled, gross_target)

    index = px.index
    columns = px.columns
    prev_weights = pd.Series(0.0, index=columns)

    effective_records = []
    gross_vals = []
    turnover_vals = []
    short_exposure_vals = []
    borrow_cost_vals = []
    net_vals = []
    loss_trips = 0
    loss_threshold = loss_limit_bps / 1e4
    beta_vals = []

    for date in index:
        target = scaled.loc[date].fillna(0.0)
        effective_records.append(prev_weights.copy())

        rets_row = returns.loc[date].fillna(0.0)
        gross_ret = float((prev_weights * rets_row).sum())
        gross_vals.append(gross_ret)

        turn = float((target - prev_weights).abs().sum())
        turnover_vals.append(turn)

        short_exp = float(prev_weights.clip(upper=0).abs().sum())
        short_exposure_vals.append(short_exp)

        borrow_cost = short_exp * (borrow_cost_bps / 1e4 / 252.0)
        borrow_cost_vals.append(borrow_cost)

        turnover_cost = turn * (costs_bps / 1e4)
        net_ret = gross_ret - turnover_cost - borrow_cost
        net_vals.append(net_ret)
        if beta_neutral and betas is not None:
            beta_row = betas.loc[date].fillna(0.0)
            beta_vals.append(float((prev_weights * beta_row).sum()))
        else:
            beta_vals.append(float("nan"))

        if net_ret < -loss_threshold:
            loss_trips += 1
            prev_weights = prev_weights * 0.0
        else:
            prev_weights = target

    effective_weights = pd.DataFrame(effective_records, index=index, columns=columns)
    gross = pd.Series(gross_vals, index=index)
    turnover = pd.Series(turnover_vals, index=index)
    short_exposure = pd.Series(short_exposure_vals, index=index)
    borrow_cost = pd.Series(borrow_cost_vals, index=index)
    net = pd.Series(net_vals, index=index)
    beta_series = pd.Series(beta_vals, index=index)

    equity = (1.0 + net).cumprod()
    drawdown = equity / equity.cummax() - 1.0

    return {
        "weights_daily": scaled,
        "weights_effective": effective_weights,
        "gross": gross,
        "net": net,
        "equity": equity,
        "drawdown": drawdown,
        "turnover": turnover,
        "short_exposure": short_exposure,
        "borrow_cost": borrow_cost,
        "loss_limit_trips": loss_trips,
        "portfolio_beta": beta_series,
    }


def _enforce_long_short_constraints(weights: pd.DataFrame, gross_target: float | None) -> pd.DataFrame:
    if gross_target is None:
        return weights
    adjusted = weights.copy()
    for date in adjusted.index:
        adjusted.loc[date] = _renormalize_row(adjusted.loc[date], gross_target)
    return adjusted


def _renormalize_row(row: pd.Series, gross_target: float) -> pd.Series:
    result = row.copy()
    half = gross_target / 2.0
    long_mask = result > 0
    short_mask = result < 0
    long_sum = result[long_mask].sum()
    short_sum = -result[short_mask].sum()
    if long_sum > 0:
        result.loc[long_mask] = result[long_mask] * (half / long_sum)
    if short_sum > 0:
        result.loc[short_mask] = result[short_mask] * (half / short_sum)
    return result


def _recentre_net_exposure(weights: pd.DataFrame, gross_target: float | None) -> pd.DataFrame:
    if gross_target is None:
        return weights
    adjusted = weights.copy()
    tol = 1e-9
    for date in adjusted.index:
        row = adjusted.loc[date]
        net = row.sum()
        if abs(net) <= tol:
            continue
        if net > 0:
            mask = row > 0
            total = row[mask].sum()
            if total > 0:
                adjusted.loc[date, mask] = row[mask] - net * (row[mask] / total)
        else:
            mask = row < 0
            total = (-row[mask]).sum()
            if total > 0:
                adjusted.loc[date, mask] = row[mask] - net * (row[mask] / (-total))
        adjusted.loc[date] = _renormalize_row(adjusted.loc[date], gross_target)
    return adjusted


def _apply_beta_neutral(
    weights: pd.DataFrame,
    betas: pd.DataFrame,
    gross_target: float | None,
    cap: float,
) -> pd.DataFrame:
    if gross_target is None:
        return weights
    adjusted = weights.copy()
    betas = betas.reindex(weights.index).reindex(columns=weights.columns)
    for date in adjusted.index:
        beta_row = betas.loc[date]
        adjusted.loc[date] = _beta_neutral_row(adjusted.loc[date], beta_row, gross_target)
        adjusted.loc[date] = adjusted.loc[date].clip(lower=-cap, upper=cap)
        adjusted.loc[date] = _renormalize_row(adjusted.loc[date], gross_target)
    return adjusted


def _beta_neutral_row(row: pd.Series, beta_row: pd.Series, gross_target: float) -> pd.Series:
    result = row.copy()
    long_mask = result > 0
    short_mask = result < 0
    if not (long_mask.any() and short_mask.any()):
        return result

    beta_valid = beta_row.notna()
    long_valid = long_mask & beta_valid
    short_valid = short_mask & beta_valid
    if not (long_valid.any() and short_valid.any()):
        return result

    long_weights = result[long_valid]
    short_weights = result[short_valid].abs()
    beta_long = (long_weights * beta_row[long_valid]).sum() / long_weights.sum()
    beta_short = (short_weights * beta_row[short_valid]).sum() / short_weights.sum()

    denom = beta_short + beta_long
    if abs(denom) < 1e-8:
        return result

    a = 2 * beta_short / denom
    b = 2 * beta_long / denom

    result.loc[long_mask] = result[long_mask] * a
    result.loc[short_mask] = result[short_mask] * b
    result = _renormalize_row(result, gross_target)
    return result

