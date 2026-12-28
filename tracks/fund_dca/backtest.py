"""Track 4C (Mutual Funds) 30-day locked slow-rotation + T+2 settle lag + sgzt/A-C fee simulator."""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from core_platform.core_utils.metrics import compute_metrics, fast_yearly_score


def _prepare_fund_cache(panel: dict[str, Any]) -> dict[str, Any]:
    if "_cache" in panel:
        return panel["_cache"]
    hc = panel["hfq_close"].values.T.astype(np.float64)
    n, t_len = hc.shape
    ret_cc = np.zeros((n, t_len), dtype=np.float64)
    ret_cc[:, 1:] = hc[:, 1:] / np.maximum(hc[:, :-1], 1e-9) - 1.0
    ret_cc = np.nan_to_num(ret_cc, nan=0.0, posinf=0.0, neginf=0.0)
    ret60 = np.zeros((n, t_len))
    vol60 = np.full((n, t_len), 0.10)
    rank250 = np.full((n, t_len), 0.5)
    for i in range(n):
        s = pd.Series(hc[i])
        ret60[i] = s.pct_change(60).fillna(0.0).values
        vol60[i] = (s.pct_change().rolling(60, min_periods=15).std().fillna(0.01) * np.sqrt(252.0)).values
        rank250[i] = s.rolling(250, min_periods=30).rank(pct=True).fillna(0.5).values
    years = np.array([int(d[:4]) for d in panel["dates"]], dtype=np.int32)
    cache = {"ret_cc": ret_cc, "ret60": ret60, "vol60": vol60, "rank250": rank250, "years": years}
    panel["_cache"] = cache
    return cache


def compute_target_weights_4c(
    score_col: np.ndarray,
    panel: dict[str, Any],
    sig_t: int,
    held_set: set[int] | None = None,
    top_k: int = 2,
    buffer_rank: int = 3,
    enforce_can_buy: bool = True,
) -> tuple[list[int], list[int]]:
    """Single source of truth for Track 4C desired targets (respects sgzt can_buy!)."""
    mask = panel["tradable_mask"]
    can_buy = panel.get("can_buy")
    held = set(held_set) if held_set else set()

    if enforce_can_buy and can_buy is not None:
        buyable = np.where(mask[:, sig_t] & can_buy[:, sig_t])[0]
    else:
        buyable = np.where(mask[:, sig_t])[0]
    # Also rank existing held funds so buffer_rank can keep them even if closed for new subscriptions
    rank_pool = np.where(mask[:, sig_t])[0]
    order_all = rank_pool[np.argsort(score_col[rank_pool])[::-1]] if len(rank_pool) else np.array([], dtype=int)
    rk_map = {int(idx): r for r, idx in enumerate(order_all, 1)}
    order_buy = buyable[np.argsort(score_col[buyable])[::-1]] if len(buyable) else np.array([], dtype=int)

    desired: list[int] = []
    for i in sorted(held):
        if len(desired) < top_k and rk_map.get(int(i), 999) <= buffer_rank:
            desired.append(int(i))
    for i in order_buy:
        if len(desired) >= top_k:
            break
        if int(i) not in desired:
            desired.append(int(i))
    return desired, [int(i) for i in order_all]


def simulate_fund_rotation(
    score_mat: np.ndarray,
    panel: dict[str, Any],
    start_idx: int,
    end_idx: int,
    top_k: int = 2,
    buffer_rank: int = 3,
    min_hold_days: int = 30,
    settle_lag: int = 2,
    weighting: str = "equal",
    record_trades: bool = False,
    label: str = "AlphaGPT专家团",
    fee_override: float | None = None,
) -> dict[str, Any]:
    """Enforces 30-day min hold lock, T+2 settle lag, sgzt/shzt, A/C tiered fees & Feb-28 lock deferral!"""
    cache = _prepare_fund_cache(panel)
    cfg = panel["cfg"]
    rules = cfg["rules"]
    codes, names, dates = panel["codes"], panel["names"], panel["dates"]
    mask = panel["tradable_mask"]
    can_buy = panel.get("can_buy", np.ones_like(mask, dtype=bool))
    buy_limited = panel.get("buy_limited", np.zeros_like(mask, dtype=bool))
    can_sell = panel.get("can_sell", np.ones_like(mask, dtype=bool))
    buy_fee_map = panel.get("buy_fee_by_code", {})
    sell_fee_map = panel.get("sell_fee_lt_1y_by_code", {})
    lim_cap = float(rules.get("limited_buy_weight_cap", 0.05))
    default_buy_fee = float(rules["buy_fee_rate"])
    raw_c = panel["raw_close"].values.T.astype(np.float64)
    ret_cc = cache["ret_cc"]
    init_cap = float(rules["initial_capital"])
    dt_arr = pd.to_datetime(dates)

    n = len(codes)
    n_days = end_idx - start_idx + 1
    buy_fees = np.array([fee_override if fee_override is not None else float(buy_fee_map.get(c, default_buy_fee)) for c in codes], dtype=np.float64)
    sell_fees_lt1y = np.array([0.0 if fee_override == 0.0 else float(sell_fee_map.get(c, 0.0)) for c in codes], dtype=np.float64)

    nav = np.ones(n_days)
    tos = np.zeros(n_days)
    trades: list[dict[str, Any]] = []
    cur_w = np.zeros(n)
    entry_dt: list[pd.Timestamp | None] = [None] * n
    pending_cash_queue: list[tuple[int, float, int]] = []  # (exec_idx, weight_amt, target_idx)
    hold_cnt = np.zeros(n)
    last_rebal_month = ""
    rebal_pending = False  # Fixes Feb 28-day lock bug: retries as soon as min_hold_days expires!

    for k in range(1, n_days):
        t = start_idx + k
        sig_t = t - 1  # Strictly causal: at 14:00 on day t, only published NAV from t-1 is known!
        cur_dt = dt_arr[t]
        ym = dates[t][:7]

        # Step A: EARN FIRST on PREVIOUS cur_w (from close[t-1] to close[t]) + natural drift!
        step_ret = float(np.dot(cur_w, ret_cc[:, t]))
        hold_cnt += cur_w
        if cur_w.sum() > 0:
            cash_w = max(0.0, 1.0 - cur_w.sum())
            wa = cur_w * (1.0 + ret_cc[:, t])
            tot_after = float(wa.sum() + cash_w)
            cur_w = wa / tot_after if tot_after > 1e-9 else cur_w

        # Step B: Release settled T+2 switches & respect sgzt on execution day
        day_fee, day_to = 0.0, 0.0
        still_pending: list[tuple[int, float, int]] = []
        eq_now = nav[k - 1] * init_cap
        for ready_t, amt_w, dst_i in pending_cash_queue:
            if t >= ready_t:
                if not can_buy[dst_i, sig_t]:
                    # Keep cash waiting in queue until fund reopens (never silently drop pending cash!)
                    still_pending.append((t + 1, amt_w, dst_i))
                    continue
                fill_w = min(amt_w, lim_cap) if buy_limited[dst_i, sig_t] else amt_w
                rem_w = amt_w - fill_w
                if fill_w > 0.001:
                    cur_w[dst_i] += fill_w
                    if entry_dt[dst_i] is None:
                        entry_dt[dst_i] = cur_dt
                    bf = float(buy_fees[dst_i])
                    day_fee += fill_w * bf
                    if record_trades:
                        trades.append({
                            "signal_date": dates[max(t - settle_lag, 0)], "exec_date": dates[t],
                            "code": codes[dst_i], "name": names[codes[dst_i]], "side": "BUY",
                            "exec_price": round(float(raw_c[dst_i, t]), 4),
                            "shares": int(fill_w * eq_now / max(raw_c[dst_i, t], 1e-4)),
                            "fee": round(float(fill_w * eq_now * bf), 2),
                            "reason": "T+2确认申购(限额)" if buy_limited[dst_i, sig_t] else "T+2确认申购",
                        })
                if rem_w > 0.005:
                    still_pending.append((t + 1, rem_w, dst_i))
            else:
                still_pending.append((ready_t, amt_w, dst_i))
        pending_cash_queue = still_pending

        new_month = (ym != last_rebal_month)
        if new_month:
            last_rebal_month = ym
            rebal_pending = True
            # Drop stale pending entries for funds that stayed closed across a full month so cash can re-route
            pending_cash_queue = [item for item in pending_cash_queue if can_buy[item[2], sig_t]]

        if rebal_pending or (k == 1 and cur_w.sum() < 0.01):
            held_set = {int(i) for i in np.where(cur_w > 0.01)[0]}
            desired, _ = compute_target_weights_4c(
                score_mat[:, sig_t], panel, sig_t, held_set=held_set,
                top_k=top_k, buffer_rank=buffer_rank, enforce_can_buy=True,
            )
            if desired:
                vol60 = cache["vol60"]
                if weighting == "inv_vol":
                    iv = np.array([1.0 / max(float(vol60[di, sig_t]), 0.03) for di in desired], dtype=np.float64)
                    tgt_shares = iv / max(float(iv.sum()), 1e-9)
                else:
                    tgt_shares = np.full(len(desired), 1.0 / len(desired), dtype=np.float64)
                if cur_w.sum() < 0.01 and not pending_cash_queue:
                    for idx_d, di in enumerate(desired):
                        each_w = float(tgt_shares[idx_d])
                        fill_w = min(each_w, lim_cap) if buy_limited[di, sig_t] else each_w
                        if fill_w > 0.001:
                            cur_w[di] = fill_w
                            entry_dt[di] = cur_dt
                            bf = float(buy_fees[di])
                            day_fee += fill_w * bf
                            day_to += fill_w * 0.5
                            if record_trades:
                                trades.append({
                                    "signal_date": dates[sig_t], "exec_date": dates[t],
                                    "code": codes[di], "name": names[codes[di]], "side": "BUY",
                                    "exec_price": round(float(raw_c[di, t]), 4),
                                    "shares": int(fill_w * eq_now / max(raw_c[di, t], 1e-4)),
                                    "fee": round(float(fill_w * eq_now * bf), 2),
                                    "reason": "初始建仓(限额分批)" if buy_limited[di, sig_t] else "初始建仓(14:00决策/当日净值确认)",
                                })
                        if each_w - fill_w > 0.005:
                            pending_cash_queue.append((t + 1, each_w - fill_w, di))
                    # pending_cash_queue handles any limited remainder cleanly without intra-month churn
                    rebal_pending = False
                else:
                    freed = 0.0
                    blocked_by_lock = False
                    for i in np.where(cur_w > 0.01)[0]:
                        if int(i) in desired:
                            continue
                        if not can_sell[i, sig_t]:
                            blocked_by_lock = True
                            continue
                        held_cal = (cur_dt - entry_dt[i]).days if entry_dt[i] is not None else 999
                        if held_cal < min_hold_days:
                            blocked_by_lock = True
                            continue
                        sf = float(sell_fees_lt1y[i]) if held_cal < 365 else 0.0
                        freed += cur_w[i] * (1.0 - sf)
                        day_fee += cur_w[i] * sf
                        day_to += cur_w[i] * 0.5
                        if record_trades:
                            trades.append({
                                "signal_date": dates[sig_t], "exec_date": dates[t],
                                "code": codes[i], "name": names[codes[i]], "side": "SELL",
                                "exec_price": round(float(raw_c[i, t]), 4),
                                "shares": int(cur_w[i] * eq_now / max(raw_c[i, t], 1e-4)),
                                "fee": round(float(cur_w[i] * eq_now * sf), 2),
                                "reason": f"满{held_cal}天赎回(A类<1年费{sf:.2%})" if sf > 0 else f"满{held_cal}天赎回(免赎回费)",
                            })
                        cur_w[i] = 0.0
                        entry_dt[i] = None
                    # Idle cash available to invest (excluding already queued pending cash)
                    queued_w = sum(x[1] for x in pending_cash_queue)
                    idle_cash = max(0.0, 1.0 - float(cur_w.sum()) - queued_w - freed)
                    alloc_cash = freed + (idle_cash if idle_cash > 0.05 else 0.0)
                    new_targets = [di for di in desired if cur_w[di] < 0.01 and can_buy[di, sig_t]]
                    if alloc_cash > 0.02 and new_targets:
                        lag = settle_lag if freed > 0.02 else 0
                        share_map = {int(di): float(tgt_shares[idx_d]) for idx_d, di in enumerate(desired)}
                        nt_raw = np.array([share_map.get(int(nt), 1.0) for nt in new_targets], dtype=np.float64)
                        nt_w = nt_raw / max(float(nt_raw.sum()), 1e-9)
                        for nt, nw in zip(new_targets, nt_w):
                            pending_cash_queue.append((t + lag, alloc_cash * float(nw), nt))
                    rebal_pending = blocked_by_lock

        tos[k] = day_to
        # Step C: UPDATE NAV
        nav[k] = nav[k - 1] * max(1.0 + step_ret - day_fee, 0.05)

    nav_s = pd.Series(nav, index=dates[start_idx : end_idx + 1])
    to_s = pd.Series(tos, index=dates[start_idx : end_idx + 1])
    dom = float(hold_cnt.max() / max(hold_cnt.sum(), 1e-9))
    m = compute_metrics(nav_s, label=label, turnovers=to_s, dominance_ratio=dom, total_trades=len(trades))
    return {"nav": nav_s, "turnovers": to_s, "metrics": m, "trades": trades, "dominance_ratio": dom}


def fast_score_fund(score_mat: np.ndarray, panel: dict[str, Any], start_idx: int, end_idx: int) -> float:
    sim = simulate_fund_rotation(score_mat, panel, start_idx, end_idx)
    return fast_yearly_score(sim["nav"].values, _prepare_fund_cache(panel)["years"][start_idx : end_idx + 1], sim["turnovers"].values, sim["dominance_ratio"], dominance_limit=0.85, to_limit=10.0)


def simulate_smart_dca_vs_fixed(panel: dict[str, Any], start_idx: int, end_idx: int, base_amount: float = 2000.0) -> dict[str, Any]:
    """Compare monthly fixed 1.0x DCA vs valuation/rank-aware 0.5x~2.0x Smart DCA on the equity index fund."""
    eq_idx = panel["codes"].index(panel["cfg"]["equity_ref_code"])
    nav_arr = panel["hfq_close"].values.T[eq_idx].astype(np.float64)
    rank250 = _prepare_fund_cache(panel)["rank250"][eq_idx]
    dates = panel["dates"]

    fixed_shares, fixed_cost = 0.0, 0.0
    smart_shares, smart_cost = 0.0, 0.0
    last_ym = ""
    for t in range(start_idx, end_idx + 1):
        ym = dates[t][:7]
        if ym != last_ym:
            last_ym = ym
            px = max(nav_arr[t], 1e-6)
            fixed_shares += base_amount / px
            fixed_cost += base_amount
            mult = float(np.clip(2.0 - 1.5 * rank250[max(t - 1, 0)], 0.5, 2.0))
            smart_amt = round(base_amount * mult, 2)
            smart_shares += smart_amt / px
            smart_cost += smart_amt

    final_px = nav_arr[end_idx]
    fixed_ret = (fixed_shares * final_px / max(fixed_cost, 1.0)) - 1.0
    smart_ret = (smart_shares * final_px / max(smart_cost, 1.0)) - 1.0
    return {
        "fixed_cost": round(fixed_cost, 2), "fixed_value": round(fixed_shares * final_px, 2), "fixed_ret": round(fixed_ret, 4),
        "smart_cost": round(smart_cost, 2), "smart_value": round(smart_shares * final_px, 2), "smart_ret": round(smart_ret, 4),
        "excess_ret": round(smart_ret - fixed_ret, 4),
    }


def compute_baselines(panel: dict[str, Any], start_idx: int, end_idx: int) -> dict[str, Any]:
    cache = _prepare_fund_cache(panel)
    codes, dates = panel["codes"], panel["dates"][start_idx : end_idx + 1]
    n_days = end_idx - start_idx + 1
    ew_nav, eq_nav, bd_nav = np.ones(n_days), np.ones(n_days), np.ones(n_days)
    eq_i = codes.index(panel["cfg"]["equity_ref_code"])
    bd_i = codes.index(panel["cfg"]["bond_ref_code"])
    mask = panel["tradable_mask"]
    for k in range(1, n_days):
        t = start_idx + k
        v = np.where(mask[:, t - 1])[0]
        ew_nav[k] = ew_nav[k - 1] * (1.0 + (float(np.mean(cache["ret_cc"][v, t])) if len(v) else 0.0))
        eq_nav[k] = eq_nav[k - 1] * (1.0 + cache["ret_cc"][eq_i, t])
        bd_nav[k] = bd_nav[k - 1] * (1.0 + cache["ret_cc"][bd_i, t])
    return {
        "ew": {"nav": pd.Series(ew_nav, index=dates), "metrics": compute_metrics(pd.Series(ew_nav, index=dates), "6只场外基金等权")},
        "hs300": {"nav": pd.Series(eq_nav, index=dates), "metrics": compute_metrics(pd.Series(eq_nav, index=dates), "沪深300联接一直拿着")},
        "bond": {"nav": pd.Series(bd_nav, index=dates), "metrics": compute_metrics(pd.Series(bd_nav, index=dates), "易方达稳健债基")},
        "mom60": simulate_fund_rotation(cache["ret60"], panel, start_idx, end_idx, label="简单60日动量月频Top2"),
    }
