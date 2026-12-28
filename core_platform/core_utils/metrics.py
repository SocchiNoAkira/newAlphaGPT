"""Unified performance metrics calculation across all tracks and baselines."""
from __future__ import annotations

import numpy as np
import pandas as pd

from core_platform.contracts import BacktestMetrics


def compute_metrics(
    nav: pd.Series,
    label: str,
    turnovers: pd.Series | None = None,
    dominance_ratio: float = 0.0,
    total_trades: int = 0,
    rf_annual: float = 0.02,
) -> BacktestMetrics:
    nav = pd.Series(nav).dropna()
    if len(nav) < 2:
        return BacktestMetrics(
            label=label, start_date="", end_date="", days=len(nav),
            total_return=0.0, ann_return=0.0, ann_vol=0.0, sharpe=0.0,
            sortino=0.0, max_drawdown=0.0, calmar=0.0, daily_win_rate=0.0,
            ann_turnover=0.0, dominance_ratio=dominance_ratio, total_trades=total_trades,
            yearly_returns={},
        )

    nav_norm = nav / float(nav.iloc[0])
    rets = nav_norm.pct_change().dropna()
    days = int(len(nav_norm))
    total_ret = float(nav_norm.iloc[-1] - 1.0)
    years = max(days / 252.0, 1.0 / 252.0)
    ann_ret = float(nav_norm.iloc[-1] ** (1.0 / years) - 1.0) if nav_norm.iloc[-1] > 0 else -1.0
    ann_vol = float(rets.std(ddof=0) * np.sqrt(252.0)) if len(rets) else 0.0

    rf_daily = rf_annual / 252.0
    excess = rets - rf_daily
    sharpe = float((excess.mean() / (rets.std(ddof=0) + 1e-9)) * np.sqrt(252.0)) if ann_vol > 1e-8 else 0.0

    # Standard Sortino: downside deviation computed over ALL days (clipping excess > 0 to 0)
    downside = np.minimum(excess.values, 0.0)
    down_std = float(np.sqrt(np.mean(downside ** 2))) if len(downside) else 1e-9
    sortino = float((excess.mean() / (down_std + 1e-9)) * np.sqrt(252.0)) if down_std > 1e-8 else 0.0

    peak = nav_norm.cummax()
    dd = nav_norm / peak - 1.0
    max_dd = float(abs(dd.min()))
    calmar = float(ann_ret / max_dd) if max_dd > 1e-6 else 0.0
    win_rate = float((rets > 0).mean()) if len(rets) else 0.0

    ann_to = 0.0
    if turnovers is not None and len(turnovers) > 0:
        ann_to = float(pd.Series(turnovers).fillna(0.0).mean() * 252.0)

    # Yearly breakdown anchored to previous year's closing NAV (includes first trading day return!)
    yearly: dict[str, float] = {}
    idx_dt = pd.to_datetime(nav_norm.index)
    tmp = pd.DataFrame({"nav": nav_norm.values, "year": idx_dt.year})
    prev_end_nav: float | None = None
    for yr, grp in tmp.groupby("year", sort=True):
        anchor = prev_end_nav if (prev_end_nav is not None and prev_end_nav > 0) else float(grp["nav"].iloc[0])
        end_nav = float(grp["nav"].iloc[-1])
        yearly[str(int(yr))] = round(end_nav / anchor - 1.0, 4) if anchor > 0 else 0.0
        prev_end_nav = end_nav

    return BacktestMetrics(
        label=label,
        start_date=str(idx_dt.min().strftime("%Y-%m-%d")),
        end_date=str(idx_dt.max().strftime("%Y-%m-%d")),
        days=days,
        total_return=round(total_ret, 5),
        ann_return=round(ann_ret, 5),
        ann_vol=round(ann_vol, 5),
        sharpe=round(sharpe, 3),
        sortino=round(sortino, 3),
        max_drawdown=round(max_dd, 5),
        calmar=round(calmar, 3),
        daily_win_rate=round(win_rate, 4),
        ann_turnover=round(ann_to, 3),
        dominance_ratio=round(dominance_ratio, 4),
        total_trades=int(total_trades),
        yearly_returns=yearly,
    )


def fast_yearly_score(
    nav_arr: np.ndarray,
    years_arr: np.ndarray,
    turnovers: np.ndarray,
    dominance_ratio: float,
    dominance_limit: float = 0.85,
    to_limit: float = 25.0,
    to_coef: float = 0.04,
    dom_coef: float = 6.0,
    rf_annual: float = 0.02,
) -> float:
    """Ultra-fast pure-NumPy anti-cheating fitness scorer for RL inner loop (50x faster than pandas!)."""
    if len(nav_arr) < 10:
        return -5.0
    rets = np.diff(nav_arr) / np.maximum(nav_arr[:-1], 1e-9)
    total_final = float(nav_arr[-1] / max(nav_arr[0], 1e-9))
    years = max(len(nav_arr) / 252.0, 1.0 / 252.0)
    ann_ret = total_final ** (1.0 / years) - 1.0 if total_final > 0 else -1.0
    ann_vol = float(np.std(rets) * np.sqrt(252.0))
    if ann_vol < 0.02:
        return -2.5
    excess = rets - rf_annual / 252.0
    down = np.minimum(excess, 0.0)
    down_std = float(np.sqrt(np.mean(down * down))) if len(down) else 1e-6
    sortino = float(np.clip(excess.mean() / (down_std + 1e-6) * np.sqrt(252.0), -4.0, 5.0))
    peak = np.maximum.accumulate(nav_arr)
    max_dd = float(abs(np.min(nav_arr / np.maximum(peak, 1e-9) - 1.0)))
    calmar = float(np.clip(ann_ret / max(max_dd, 0.01), -4.0, 4.0))

    # Yearly bucket anti-overfitting (mean - worst year penalty)
    uniq_yrs = np.unique(years_arr)
    yr_rets = []
    for y in uniq_yrs:
        idx = np.where(years_arr == y)[0]
        if len(idx) >= 20:
            yr_rets.append(float(nav_arr[idx[-1]] / max(nav_arr[idx[0]], 1e-9) - 1.0))
    bucket = (float(np.mean(yr_rets)) * 2.0 + min(yr_rets) * 1.5) if len(yr_rets) >= 2 else 0.0

    sc = 0.5 * sortino + 0.5 * calmar + bucket
    ann_to = float(np.mean(turnovers) * 252.0) if len(turnovers) else 0.0
    if ann_to > to_limit:
        sc -= (ann_to - to_limit) * to_coef
    if dominance_ratio > dominance_limit:
        sc -= (dominance_ratio - dominance_limit) * dom_coef
    return float(np.clip(sc, -8.0, 12.0))
