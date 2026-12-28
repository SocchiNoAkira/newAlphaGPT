"""Track 4C (Mutual Funds) 30-day locked slow-rotation + T+2 settle lag + sgzt/A-C fee simulator."""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import torch

from core_platform.core_utils.metrics import (
    compute_metrics,
    fast_yearly_score_batch_tensor,
    precompute_year_bounds,
)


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
    ym_arr = [d[:7] for d in panel["dates"]]
    dt_ordinals = np.array([int(ts.toordinal()) for ts in pd.to_datetime(panel["dates"])], dtype=np.int32)
    cache = {
        "ret_cc": ret_cc, "ret60": ret60, "vol60": vol60, "rank250": rank250,
        "years": years, "ym_arr": ym_arr, "dt_ordinals": dt_ordinals,
    }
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


def compute_core_tilt_weights_4c(
    score_col: np.ndarray,
    panel: dict[str, Any],
    sig_t: int,
    tilt_strength: float = 0.50,
    vol_floor: float = 0.08,
) -> tuple[np.ndarray, list[int]]:
    """Diversified core-satellite target weights across all tradable funds (strictly causal, tie-safe)."""
    cache = _prepare_fund_cache(panel)
    mask = panel["tradable_mask"]
    n = len(panel["codes"])
    tgt = np.zeros(n, dtype=np.float64)
    act = np.where(mask[:, sig_t])[0]
    if len(act) == 0:
        return tgt, []
    sc = np.nan_to_num(np.asarray(score_col[act], dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    order_all = act[np.argsort(-sc, kind="mergesort")]
    if len(act) == 1:
        tgt[act[0]] = 1.0
        return tgt, [int(act[0])]
    rk = (pd.Series(sc).rank(method="average").values - 1.0) / max(len(act) - 1, 1)
    base = 1.0 / np.maximum(cache["vol60"][act, sig_t], float(vol_floor))
    tilt = (1.0 - float(tilt_strength)) + 2.0 * float(tilt_strength) * rk
    raw_w = base * tilt
    tgt[act] = raw_w / max(float(raw_w.sum()), 1e-9)
    return tgt, [int(i) for i in order_all]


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
    dt_ord = cache["dt_ordinals"]
    ym_arr = cache["ym_arr"]

    n = len(codes)
    n_days = end_idx - start_idx + 1
    buy_fees = np.array([fee_override if fee_override is not None else float(buy_fee_map.get(c, default_buy_fee)) for c in codes], dtype=np.float64)
    sell_fees_lt1y = np.array([0.0 if fee_override == 0.0 else float(sell_fee_map.get(c, 0.0)) for c in codes], dtype=np.float64)

    nav = np.ones(n_days)
    tos = np.zeros(n_days)
    trades: list[dict[str, Any]] = []
    cur_w = np.zeros(n)
    entry_ord: list[int | None] = [None] * n
    pending_cash_queue: list[tuple[int, float, int]] = []  # (exec_idx, weight_amt, target_idx)
    hold_cnt = np.zeros(n)
    last_rebal_month = ""
    rebal_pending = False  # Fixes Feb 28-day lock bug: retries as soon as min_hold_days expires!

    for k in range(1, n_days):
        t = start_idx + k
        sig_t = t - 1  # Strictly causal: at 14:00 on day t, only published NAV from t-1 is known!
        cur_ord = int(dt_ord[t])
        ym = ym_arr[t]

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
                    if entry_ord[dst_i] is None:
                        entry_ord[dst_i] = cur_ord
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
            if weighting == "core_tilt":
                tgt, _ = compute_core_tilt_weights_4c(score_mat[:, sig_t], panel, sig_t)
                if float(tgt.sum()) > 1e-6:
                    if cur_w.sum() < 0.01 and not pending_cash_queue:
                        for i in range(n):
                            each_w = float(tgt[i])
                            if each_w <= 0.005:
                                continue
                            if not can_buy[i, sig_t]:
                                pending_cash_queue.append((t + 1, each_w, i))
                                continue
                            fill_w = min(each_w, lim_cap) if buy_limited[i, sig_t] else each_w
                            if fill_w > 0.001:
                                cur_w[i] = fill_w
                                entry_ord[i] = cur_ord
                                bf = float(buy_fees[i])
                                day_fee += fill_w * bf
                                day_to += fill_w * 0.5
                                if record_trades:
                                    trades.append({
                                        "signal_date": dates[sig_t], "exec_date": dates[t],
                                        "code": codes[i], "name": names[codes[i]], "side": "BUY",
                                        "exec_price": round(float(raw_c[i, t]), 4),
                                        "shares": int(fill_w * eq_now / max(raw_c[i, t], 1e-4)),
                                        "fee": round(float(fill_w * eq_now * bf), 2),
                                        "reason": "底仓倾斜建仓(限额分批)" if buy_limited[i, sig_t] else "底仓倾斜建仓(14:00决策/当日净值确认)",
                                    })
                            if each_w - fill_w > 0.005:
                                pending_cash_queue.append((t + 1, each_w - fill_w, i))
                        rebal_pending = False
                    else:
                        freed = 0.0
                        blocked_by_lock = False
                        for i in np.where(cur_w > 0.01)[0]:
                            excess = float(cur_w[i] - tgt[i])
                            if excess <= 0.0:
                                continue
                            held_cal = (cur_ord - entry_ord[i]) if entry_ord[i] is not None else 999
                            band = 0.14 if (sell_fees_lt1y[i] > 0.0 and held_cal < 365) else 0.06
                            if excess <= band:
                                continue
                            if not can_sell[i, sig_t] or held_cal < min_hold_days:
                                blocked_by_lock = True
                                continue
                            sell_w = float(cur_w[i]) if (cur_w[i] - excess) < 0.01 else excess
                            sf = float(sell_fees_lt1y[i]) if held_cal < 365 else 0.0
                            freed += sell_w * (1.0 - sf)
                            day_fee += sell_w * sf
                            day_to += sell_w * 0.5
                            if record_trades:
                                trades.append({
                                    "signal_date": dates[sig_t], "exec_date": dates[t],
                                    "code": codes[i], "name": names[codes[i]], "side": "SELL",
                                    "exec_price": round(float(raw_c[i, t]), 4),
                                    "shares": int(sell_w * eq_now / max(raw_c[i, t], 1e-4)),
                                    "fee": round(float(sell_w * eq_now * sf), 2),
                                    "reason": f"满{held_cal}天减仓倾斜(A类<1年费{sf:.2%})" if sf > 0 else f"满{held_cal}天减仓倾斜(免赎回费)",
                                })
                            cur_w[i] = max(0.0, float(cur_w[i] - sell_w))
                            if cur_w[i] < 0.005:
                                cur_w[i] = 0.0
                                entry_ord[i] = None
                        queued_w = sum(x[1] for x in pending_cash_queue)
                        idle_cash = max(0.0, 1.0 - float(cur_w.sum()) - queued_w - freed)
                        alloc_cash = freed + (idle_cash if idle_cash > 0.02 else 0.0)
                        need = np.array([max(0.0, float(tgt[i] - cur_w[i])) if can_buy[i, sig_t] else 0.0 for i in range(n)], dtype=np.float64)
                        if alloc_cash > 0.01 and float(need.sum()) > 0.01:
                            lag = settle_lag if freed > 0.01 else 0
                            add_w = alloc_cash * (need / float(need.sum()))
                            for i in range(n):
                                if add_w[i] > 0.002:
                                    pending_cash_queue.append((t + lag, float(add_w[i]), i))
                        rebal_pending = blocked_by_lock
            else:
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
                                entry_ord[di] = cur_ord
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
                            held_cal = (cur_ord - entry_ord[i]) if entry_ord[i] is not None else 999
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
                            entry_ord[i] = None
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


def batch_score_fund_tensor(
    scores_b: torch.Tensor,
    panel: dict[str, Any],
    start_idx: int,
    end_idx: int,
    top_k: int = 2,
    buffer_rank: int = 3,
    min_hold_days: int = 30,
    weighting: str = "equal",
) -> torch.Tensor:
    """Pure-PyTorch batched GPU monthly mutual-fund scorer ([U, N, T] -> [U], zero syncs!)."""
    u = scores_b.shape[0]
    dev = scores_b.device
    if u == 0:
        return torch.empty(0, device=dev, dtype=torch.float32)
    n_days = end_idx - start_idx + 1
    if n_days < 15:
        return torch.full((u,), -5.0, device=dev, dtype=torch.float32)

    cache = _prepare_fund_cache(panel)
    cfg = panel["cfg"]
    rules = cfg["rules"]
    codes = panel["codes"]
    mask_np = panel["tradable_mask"]
    n = len(codes)

    g_cache = panel.setdefault("_gpu_cache", {})
    g_key = ("4c", str(dev), int(start_idx), int(end_idx))
    gc = g_cache.get(g_key)
    if gc is None:
        ym_arr = cache["ym_arr"]
        m_ks: list[int] = []
        last_ym = ""
        for k in range(1, n_days):
            ym = ym_arr[start_idx + k]
            if ym != last_ym:
                last_ym = ym
                m_ks.append(k)
        m_ends = m_ks[1:] + [n_days]
        m_sig_ts = np.array([start_idx + k - 1 for k in m_ks], dtype=np.int64)
        lengths_np = np.array([e - s for s, e in zip(m_ks, m_ends)], dtype=np.int64)

        ret_sub = cache["ret_cc"][:, start_idx : end_idx + 1].copy()
        ret_sub[:, 0] = 0.0
        g_cum_np = np.cumprod(np.maximum(1.0 + ret_sub, 1e-3), axis=1).T  # [n_days, N]
        seg_g_np = np.stack([g_cum_np[e - 1] / np.maximum(g_cum_np[s - 1], 1e-6) for s, e in zip(m_ks, m_ends)], axis=0)
        rel_g_np = np.ones((n_days, n), dtype=np.float64)
        for s, e in zip(m_ks, m_ends):
            rel_g_np[s:e] = g_cum_np[s:e] / np.maximum(g_cum_np[s - 1], 1e-6)

        can_buy_np = panel.get("can_buy", np.ones_like(mask_np, dtype=bool))
        can_sell_np = panel.get("can_sell", np.ones_like(mask_np, dtype=bool))
        buy_fee_map = panel.get("buy_fee_by_code", {})
        sell_fee_map = panel.get("sell_fee_lt_1y_by_code", {})
        def_bf = float(rules["buy_fee_rate"])
        bf_t = torch.tensor([float(buy_fee_map.get(c, def_bf)) for c in codes], dtype=torch.float32, device=dev)
        sf_t = torch.tensor([float(sell_fee_map.get(c, 0.0)) for c in codes], dtype=torch.float32, device=dev)

        trad_r = torch.tensor(mask_np[:, m_sig_ts], dtype=torch.bool, device=dev)
        cbuy_r = torch.tensor(can_buy_np[:, m_sig_ts], dtype=torch.bool, device=dev)
        csell_r = torch.tensor(can_sell_np[:, m_sig_ts], dtype=torch.bool, device=dev)
        vol60_r = torch.tensor(cache["vol60"][:, m_sig_ts], dtype=torch.float32, device=dev)
        dt_ord_r = [int(x) for x in cache["dt_ordinals"][start_idx + np.array(m_ks, dtype=np.int64)]]
        m_sig_t = torch.tensor(m_sig_ts, dtype=torch.long, device=dev)
        lengths_t = torch.tensor(lengths_np, dtype=torch.long, device=dev)
        seg_g_t = torch.tensor(seg_g_np, dtype=torch.float32, device=dev)
        rel_g_t = torch.tensor(rel_g_np, dtype=torch.float32, device=dev)
        ys, ye = precompute_year_bounds(cache["years"][start_idx : end_idx + 1], dev)
        gc = (trad_r, cbuy_r, csell_r, vol60_r, bf_t, sf_t, dt_ord_r, m_sig_t, lengths_t, seg_g_t, rel_g_t, ys, ye)
        g_cache[g_key] = gc

    trad_r, cbuy_r, csell_r, vol60_r, bf_t, sf_t, dt_ord_r, m_sig_t, lengths_t, seg_g_t, rel_g_t, ys, ye = gc
    r_cnt = int(m_sig_t.numel())
    lengths_f = lengths_t.to(torch.float32)

    scores_r = torch.nan_to_num(scores_b.index_select(2, m_sig_t).to(torch.float32), nan=0.0, posinf=0.0, neginf=0.0)
    sc_all = torch.where(trad_r.unsqueeze(0), scores_r, torch.full_like(scores_r, -1e9))
    sorted_all = torch.argsort(sc_all, dim=1, descending=True, stable=True)
    pos_vals = torch.arange(1, n + 1, dtype=torch.long, device=dev).view(1, n, 1).expand(u, n, r_cnt)
    rank_pos = torch.empty((u, n, r_cnt), dtype=torch.long, device=dev)
    rank_pos.scatter_(1, sorted_all, pos_vals)

    cur_w = torch.zeros((u, n), dtype=torch.float32, device=dev)
    entry_ord = torch.full((u, n), -1, dtype=torch.long, device=dev)
    nav_cur = torch.ones(u, dtype=torch.float32, device=dev)
    hold_cnt = torch.zeros((u, n), dtype=torch.float32, device=dev)
    w_seg = torch.zeros((u, r_cnt, n), dtype=torch.float32, device=dev)
    nav_seg_anchor = torch.ones((u, r_cnt), dtype=torch.float32, device=dev)
    fee_r = torch.zeros((u, r_cnt), dtype=torch.float32, device=dev)
    to_r = torch.zeros((u, r_cnt), dtype=torch.float32, device=dev)

    for r in range(r_cnt):
        ord_now = dt_ord_r[r]
        held = cur_w > 0.01
        vj = trad_r[:, r].unsqueeze(0)
        cb_j = cbuy_r[:, r].unsqueeze(0)
        cs_j = csell_r[:, r].unsqueeze(0)

        if weighting == "core_tilt":
            vj_f = vj.to(torch.float32)
            n_act = vj_f.sum(dim=1, keepdim=True).clamp(min=1.0)
            rk = ((n_act - rank_pos[:, :, r].to(torch.float32)).clamp(min=0.0)) / (n_act - 1.0).clamp(min=1.0)
            base = vj_f / vol60_r[:, r].clamp(min=0.08).unsqueeze(0)
            tilt = 0.50 + 1.00 * rk
            raw_t = base * tilt
            tgt = raw_t / raw_t.sum(dim=1, keepdim=True).clamp(min=1e-9)

            is_init = (cur_w.sum(dim=1, keepdim=True) < 0.01)
            init_buy = torch.where((tgt > 0.005) & cb_j, tgt, torch.zeros_like(tgt))

            held_cal = torch.where(entry_ord >= 0, ord_now - entry_ord, torch.full_like(entry_ord, 999))
            band = torch.where((sf_t.unsqueeze(0) > 0.0) & (held_cal < 365), torch.full_like(cur_w, 0.14), torch.full_like(cur_w, 0.06))
            excess = (cur_w - tgt).clamp(min=0.0)
            do_trim = (~is_init) & held & cs_j & (held_cal >= min_hold_days) & (excess > band)
            sell_raw = torch.where((cur_w - excess) < 0.01, cur_w, excess)
            sell_amt = torch.where(do_trim, sell_raw, torch.zeros_like(cur_w))
            sf_eff = torch.where(held_cal < 365, sf_t.unsqueeze(0), torch.zeros_like(cur_w))
            sell_fee = (sell_amt * sf_eff).sum(dim=1)
            freed = (sell_amt * (1.0 - sf_eff)).sum(dim=1)
            after_w = cur_w - sell_amt
            clear_m = after_w < 0.005
            after_w = torch.where(clear_m, torch.zeros_like(after_w), after_w)
            entry_ord = torch.where(clear_m & do_trim, torch.full_like(entry_ord, -1), entry_ord)

            idle_cash = (1.0 - after_w.sum(dim=1) - freed).clamp(min=0.0)
            alloc_cash = freed + torch.where(idle_cash > 0.02, idle_cash, torch.zeros_like(idle_cash))
            need = torch.where(cb_j, (tgt - after_w).clamp(min=0.0), torch.zeros_like(cur_w))
            need_sum = need.sum(dim=1, keepdim=True)
            can_alloc = (~is_init.squeeze(1)) & (alloc_cash > 0.01) & (need_sum.squeeze(1) > 0.01)
            reb_buy = torch.where(can_alloc.unsqueeze(1), need * (alloc_cash.unsqueeze(1) / need_sum.clamp(min=1e-9)), torch.zeros_like(cur_w))

            buy_amt = torch.where(is_init, init_buy, reb_buy)
            buy_fee = (buy_amt * bf_t.unsqueeze(0)).sum(dim=1)
            new_w = torch.where(is_init, init_buy, after_w + reb_buy)
            entry_ord = torch.where((buy_amt > 0.002) & (entry_ord < 0), torch.full_like(entry_ord, ord_now), entry_ord)

            day_to = 0.5 * (sell_amt.sum(dim=1) + buy_amt.sum(dim=1))
            day_fee = sell_fee + buy_fee
        else:
            kept = held & (rank_pos[:, :, r] <= buffer_rank) & vj
            slots_rem = (top_k - kept.sum(dim=1)).clamp(min=0)
            cand_ok = (~kept) & vj & cb_j
            s_idx_j = sorted_all[:, :, r]
            cand_s = torch.gather(cand_ok, 1, s_idx_j)
            pick_s = cand_s & (torch.cumsum(cand_s.to(torch.long), dim=1) <= slots_rem.unsqueeze(1))
            pick_orig = torch.zeros_like(kept)
            pick_orig.scatter_(1, s_idx_j, pick_s)
            desired = kept | pick_orig

            held_cal = torch.where(entry_ord >= 0, ord_now - entry_ord, torch.full_like(entry_ord, 999))
            do_sell = held & (~desired) & cs_j & (held_cal >= min_hold_days)
            sf_eff = torch.where(held_cal < 365, sf_t.unsqueeze(0), torch.zeros_like(cur_w))
            sell_amt = torch.where(do_sell, cur_w, torch.zeros_like(cur_w))
            sell_fee = (sell_amt * sf_eff).sum(dim=1)
            freed = (sell_amt * (1.0 - sf_eff)).sum(dim=1)
            after_w = torch.where(do_sell, torch.zeros_like(cur_w), cur_w)
            entry_ord = torch.where(do_sell, torch.full_like(entry_ord, -1), entry_ord)

            idle_cash = (1.0 - after_w.sum(dim=1) - sell_amt.sum(dim=1)).clamp(min=0.0)
            alloc_cash = freed + torch.where(idle_cash > 0.05, idle_cash, torch.zeros_like(idle_cash))
            buy_tgt = desired & (after_w < 0.01) & cb_j
            bt_f = buy_tgt.to(torch.float32)
            bt_cnt = bt_f.sum(dim=1, keepdim=True).clamp(min=1.0)
            buy_amt = bt_f * (alloc_cash.unsqueeze(1) / bt_cnt)
            buy_fee = (buy_amt * bf_t.unsqueeze(0)).sum(dim=1)
            new_w = after_w + buy_amt
            entry_ord = torch.where(buy_amt > 0.001, torch.full_like(entry_ord, ord_now), entry_ord)

            day_to = 0.5 * (sell_amt.sum(dim=1) + buy_amt.sum(dim=1))
            day_fee = sell_fee + buy_fee
        to_r[:, r] = day_to
        fee_r[:, r] = day_fee
        nav_seg_anchor[:, r] = nav_cur
        w_seg[:, r, :] = new_w
        hold_cnt = hold_cnt + new_w * lengths_f[r]

        sg = seg_g_t[r]
        cash_w = (1.0 - new_w.sum(dim=1)).clamp(min=0.0)
        port_mult = (new_w * sg.unsqueeze(0)).sum(dim=1) + cash_w
        nav_cur = (nav_cur * (port_mult - day_fee).clamp(min=0.05)).clamp(min=1e-4)
        cur_w = new_w * sg.unsqueeze(0) / port_mult.clamp(min=1e-6).unsqueeze(1)

    w_daily = torch.repeat_interleave(w_seg, lengths_t, dim=1)
    cash_daily = (1.0 - w_daily.sum(dim=2)).clamp(min=0.0)
    anc_daily = torch.repeat_interleave(nav_seg_anchor, lengths_t, dim=1)
    fee_daily = torch.repeat_interleave(fee_r, lengths_t, dim=1)
    rel_sub = rel_g_t[1:].unsqueeze(0)
    mult_daily = (w_daily * rel_sub).sum(dim=2) + cash_daily
    nav_rest = (anc_daily * (mult_daily - fee_daily).clamp(min=0.05)).clamp(min=1e-4)
    nav_arr = torch.cat([torch.ones((u, 1), dtype=torch.float32, device=dev), nav_rest], dim=1)

    mean_to = to_r.sum(dim=1) / max(n_days, 1)
    dom = hold_cnt.max(dim=1).values / hold_cnt.sum(dim=1).clamp(min=1e-9)
    return fast_yearly_score_batch_tensor(
        nav_arr, ys, ye, mean_to, dom,
        dominance_limit=0.85, to_limit=10.0,
    )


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
