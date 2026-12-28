"""Track 4B (Convertible Bonds) fast RankICIR & weekly diversified Top-8 backtester."""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import torch

from core_platform.core_utils.causal import cs_rank
from core_platform.core_utils.metrics import compute_metrics


def _prepare_cb_cache(panel: dict[str, Any]) -> dict[str, Any]:
    if "_cache" in panel:
        return panel["_cache"]
    co = panel["cb_open"]
    n, t_len = co.shape
    ret_oo = np.zeros((n, t_len), dtype=np.float64)
    ret_oo[:, 1:] = np.where((co[:, :-1] > 0) & (co[:, 1:] > 0), co[:, 1:] / np.maximum(co[:, :-1], 1e-9) - 1.0, 0.0)
    ret_oo = np.clip(ret_oo, -0.35, 0.35)
    fwd_5 = np.zeros((n, t_len), dtype=np.float64)
    fwd_5[:, :-6] = np.where((co[:, 1:-5] > 0) & (co[:, 6:] > 0), co[:, 6:] / np.maximum(co[:, 1:-5], 1e-9) - 1.0, 0.0)
    fwd_5 = np.clip(fwd_5, -0.45, 0.45)
    fwd_15 = np.zeros((n, t_len), dtype=np.float64)
    fwd_15[:, :-16] = np.where((co[:, 1:-15] > 0) & (co[:, 16:] > 0), co[:, 16:] / np.maximum(co[:, 1:-15], 1e-9) - 1.0, 0.0)
    fwd_15 = np.clip(fwd_15, -0.50, 0.60)

    mask = panel["tradable_mask"]
    fwd_rank = np.zeros((n, t_len))
    fwd_15_rank = np.zeros((n, t_len))
    for t in range(t_len - 6):
        m = mask[:, t]
        if m.sum() >= 8:
            v = fwd_5[m, t]
            rk = np.argsort(np.argsort(v)).astype(np.float64)
            fwd_rank[m, t] = (rk - rk.mean()) / (rk.std() + 1e-8)
            if t < t_len - 16:
                v15 = fwd_15[m, t]
                rk15 = np.argsort(np.argsort(v15)).astype(np.float64)
                fwd_15_rank[m, t] = (rk15 - rk15.mean()) / (rk15.std() + 1e-8)

    cc = panel["cash_hfq_close"]
    cash_ret = np.zeros(t_len)
    cash_ret[1:] = cc[1:] / np.maximum(cc[:-1], 1e-9) - 1.0
    iso_cal = pd.to_datetime(panel["dates"]).isocalendar()
    iso_weeks = (iso_cal.year.values.astype(np.int32) * 100 + iso_cal.week.values.astype(np.int32))
    cache = {"ret_oo": ret_oo, "fwd_rank": fwd_rank, "fwd_15_rank": fwd_15_rank, "cash_ret": cash_ret, "iso_weeks": iso_weeks}
    panel["_cache"] = cache
    return cache


def batch_score_4b_tensor(
    scores_b: torch.Tensor,
    panel: dict[str, Any],
    tr_s: int,
    tr_e: int,
) -> torch.Tensor:
    """100% loop-free batched GPU/CPU 0.35*5D + 0.65*15D RankICIR + rank autocorrelation ([U, N, T] -> [U])."""
    u = scores_b.shape[0]
    dev = scores_b.device
    if u == 0:
        return torch.empty(0, device=dev, dtype=torch.float32)

    cache = _prepare_cb_cache(panel)
    end_safe = max(tr_s + 20, tr_e - 16)
    g_cache = panel.setdefault("_gpu_cache", {})
    tkey = ("4b", str(dev), int(tr_s), int(end_safe))
    tc = g_cache.get(tkey)
    if tc is None:
        sl = slice(tr_s, end_safe, 2)
        m_np = panel["tradable_mask"][:, sl]
        m_sub = torch.tensor(m_np, dtype=torch.bool, device=dev)
        m_f = m_sub.to(torch.float32)
        cnt = m_f.sum(dim=0)
        cnt_ok = cnt >= 8.0
        f5 = torch.tensor(cache["fwd_rank"][:, sl], dtype=torch.float32, device=dev) * m_f
        f15 = torch.tensor(cache["fwd_15_rank"][:, sl], dtype=torch.float32, device=dev) * m_f
        both = (m_sub[:, 1:] & m_sub[:, :-1]).to(torch.float32)
        both_cnt = both.sum(dim=0)
        tc = (m_sub, m_f, cnt, cnt.clamp(min=1.0), cnt_ok, f5, f15, both, both_cnt, both_cnt.clamp(min=1.0))
        g_cache[tkey] = tc

    m_sub, m_f, cnt, cnt_safe, cnt_ok, f5, f15, both, both_cnt, both_safe = tc
    m_f3 = m_f.unsqueeze(0)
    cnt_s3 = cnt_safe.view(1, 1, -1)

    s = torch.nan_to_num(scores_b[:, :, tr_s:end_safe:2].to(torch.float32), nan=0.0, posinf=0.0, neginf=0.0)
    s_mean = (s * m_f3).sum(dim=1, keepdim=True) / cnt_s3
    s_var = (((s - s_mean) * m_f3) ** 2).sum(dim=1) / cnt_safe.unsqueeze(0)
    day_ok = cnt_ok.unsqueeze(0) & (s_var > 1e-12)
    day_ok_f = day_ok.to(torch.float32)
    day_cnt = day_ok_f.sum(dim=1)

    rk = cs_rank(s, m_sub)
    rk_mean = (rk * m_f3).sum(dim=1, keepdim=True) / cnt_s3
    rk_std = torch.sqrt((((rk - rk_mean) * m_f3) ** 2).sum(dim=1, keepdim=True) / cnt_s3 + 1e-12)
    srk = ((rk - rk_mean) / (rk_std + 1e-8)) * m_f3

    ic5 = (srk * f5.unsqueeze(0)).sum(dim=1) / cnt_safe.unsqueeze(0)
    ic15 = (srk * f15.unsqueeze(0)).sum(dim=1) / cnt_safe.unsqueeze(0)
    ics = (0.35 * ic5 + 0.65 * ic15) * day_ok_f
    denom = day_cnt.clamp(min=1.0)
    mean_ic = ics.sum(dim=1) / denom
    var_ic = (((ics - mean_ic.unsqueeze(1)) * day_ok_f) ** 2).sum(dim=1) / denom
    std_ic = torch.sqrt(var_ic.clamp(min=0.0))

    pair_ok = day_ok[:, 1:] & day_ok[:, :-1] & (both_cnt.unsqueeze(0) >= 6.0)
    pair_ok_f = pair_ok.to(torch.float32)
    ac_all = (srk[:, :, 1:] * srk[:, :, :-1] * both.unsqueeze(0)).sum(dim=1) / both_safe.unsqueeze(0)
    ac_bonus = (ac_all * pair_ok_f).sum(dim=1) / pair_ok_f.sum(dim=1).clamp(min=1.0) * 0.6
    ac_bonus = torch.where(pair_ok_f.sum(dim=1) > 0.0, ac_bonus, torch.zeros_like(ac_bonus))

    icir = mean_ic / (std_ic + 1e-6)
    # Worst-segment IC stability penalty (3 contiguous segments, pure GPU, zero loops)
    n_cols = int(ics.shape[1])
    if n_cols >= 30:
        seg_l = n_cols // 3
        seg_ics = []
        for si in range(3):
            s0_i = si * seg_l
            s1_i = n_cols if si == 2 else (si + 1) * seg_l
            d_si = day_ok_f[:, s0_i:s1_i].sum(dim=1)
            m_si = ics[:, s0_i:s1_i].sum(dim=1) / d_si.clamp(min=1.0)
            seg_ics.append(torch.where(d_si >= 8.0, m_si, mean_ic))
        min_seg_ic = torch.stack(seg_ics, dim=1).min(dim=1).values
        stab_term = min_seg_ic.clamp(max=0.05) * 8.0
    else:
        stab_term = torch.zeros_like(mean_ic)
    sc = (mean_ic * 30.0 + icir * 2.5 + ac_bonus + stab_term).clamp(-8.0, 12.0)
    sc = torch.where(day_cnt >= 25.0, sc, torch.full_like(sc, -5.0))
    return torch.nan_to_num(sc, nan=-5.0, posinf=12.0, neginf=-8.0)


def compute_target_weights_4b(
    score_col: np.ndarray,
    panel: dict[str, Any],
    sig_t: int,
    held_set: set[int] | None = None,
    top_k: int = 8,
    buffer_rank: int = 12,
    exec_t: int | None = None,
) -> tuple[np.ndarray, list[int]]:
    """Single source of truth for Track 4B target weights (shared by backtest AND signal_generator)."""
    codes = panel["codes"]
    mask, blocked = panel["tradable_mask"], panel["risk_blocked"]
    co = panel["cb_open"]
    n = len(codes)
    held = set(held_set) if held_set else set()

    if exec_t is not None:
        valid = np.where(mask[:, sig_t] & (co[:, exec_t] > 0))[0]
    else:
        valid = np.where(mask[:, sig_t])[0]

    order = valid[np.argsort(score_col[valid])[::-1]] if len(valid) else np.array([], dtype=int)
    rk_map = {int(idx): r for r, idx in enumerate(order, 1)}

    chosen: list[int] = []
    for i in sorted(held):
        if len(chosen) < top_k and (not blocked[i, sig_t]) and rk_map.get(int(i), 999) <= buffer_rank:
            chosen.append(int(i))
    for i in order:
        if len(chosen) >= top_k:
            break
        if int(i) not in chosen:
            chosen.append(int(i))

    new_w = np.zeros(n, dtype=np.float64)
    if chosen:
        for ci in chosen:
            new_w[ci] = 1.0 / len(chosen)
    return new_w, chosen


def simulate_cb_portfolio(
    score_mat: np.ndarray,
    panel: dict[str, Any],
    start_idx: int,
    end_idx: int,
    top_k: int = 8,
    buffer_rank: int = 12,
    rebalance_freq: str = "weekly",
    record_trades: bool = False,
    label: str = "AlphaGPT专家团",
    fee_override: float | None = None,
    phase_offset: int = 0,
) -> dict[str, Any]:
    if rebalance_freq == "staggered_biweekly":
        s0 = simulate_cb_portfolio(
            score_mat, panel, start_idx, end_idx, top_k=top_k, buffer_rank=buffer_rank,
            rebalance_freq="biweekly", record_trades=record_trades, label=label,
            fee_override=fee_override, phase_offset=0,
        )
        s1 = simulate_cb_portfolio(
            score_mat, panel, start_idx, end_idx, top_k=top_k, buffer_rank=buffer_rank,
            rebalance_freq="biweekly", record_trades=record_trades, label=label,
            fee_override=fee_override, phase_offset=1,
        )
        r0 = s0["nav"].pct_change().fillna(0.0).values
        r1 = s1["nav"].pct_change().fillna(0.0).values
        nav_comb = np.cumprod(1.0 + 0.5 * (r0 + r1))
        nav_comb[0] = 1.0
        nav_s = pd.Series(nav_comb, index=s0["nav"].index)
        to_s = 0.5 * (s0["turnovers"] + s1["turnovers"])
        dom = 0.5 * (s0["dominance_ratio"] + s1["dominance_ratio"])
        trades = sorted(
            [{**tr, "reason": f"{tr.get('reason', '')}[批A]"} for tr in s0["trades"]]
            + [{**tr, "reason": f"{tr.get('reason', '')}[批B]"} for tr in s1["trades"]],
            key=lambda x: (x["exec_date"], x["code"]),
        ) if record_trades else []
        m = compute_metrics(nav_s, label=label, turnovers=to_s, dominance_ratio=dom, total_trades=len(trades))
        return {"nav": nav_s, "turnovers": to_s, "metrics": m, "trades": trades, "dominance_ratio": dom}

    cache = _prepare_cb_cache(panel)
    cfg = panel["cfg"]
    rules = cfg["rules"]
    codes, names, dates = panel["codes"], panel["names"], panel["dates"]
    mask, blocked = panel["tradable_mask"], panel["risk_blocked"]
    co, ret_oo, cash_ret = panel["cb_open"], cache["ret_oo"], cache["cash_ret"]
    cost = fee_override if fee_override is not None else float(rules["buy_fee_rate"]) + float(rules["slippage_rate"])
    init_cap = float(rules["initial_capital"])
    lot = int(rules["lot_size"])

    n, n_days = len(codes), end_idx - start_idx + 1
    nav = np.ones(n_days)
    tos = np.zeros(n_days)
    trades: list[dict[str, Any]] = []
    cur_w = np.zeros(n)
    hold_cnt = np.zeros(n)
    last_wk = -1
    wk_cnt = 0

    # Strictly causal tracking of last valid open price & consecutive untradable bars (prevents 0.0-price ghost trades!)
    last_valid_open = np.zeros(n, dtype=np.float64)
    stale_days = np.zeros(n, dtype=np.int32)
    for t0 in range(start_idx + 1):
        pos = co[:, t0] > 0
        last_valid_open[pos] = co[pos, t0]

    for k in range(1, n_days):
        t = start_idx + k
        sig_t = t - 1

        # Update causal price memory
        pos_now = co[:, t] > 0
        last_valid_open[pos_now] = co[pos_now, t]
        stale_days[pos_now] = 0
        stale_days[~pos_now] += 1

        # Step A: EARN FIRST on PREVIOUS cur_w (held from open[t-1] to open[t]) + natural drift!
        cash_w = max(0.0, 1.0 - cur_w.sum())
        step_ret = float(np.dot(cur_w, ret_oo[:, t])) + cash_w * cash_ret[t]
        hold_cnt += cur_w
        wa = cur_w * (1.0 + ret_oo[:, t])
        ca = cash_w * (1.0 + cash_ret[t])
        tot_after = float(wa.sum() + ca)
        cur_w = wa / tot_after if tot_after > 1e-9 else cur_w

        # Step B: Check delisted/halted settlement (>=5 bars with co<=0 -> cash at last valid open, never 0.0!)
        day_fee, day_to = 0.0, 0.0
        eq_now = nav[k - 1] * init_cap
        for i in np.where(cur_w > 0.01)[0]:
            if co[i, t] <= 0 and stale_days[i] >= 5:
                settle_px = float(last_valid_open[i])
                if record_trades and settle_px > 0:
                    sh = max((int(cur_w[i] * eq_now / settle_px) // lot) * lot, 0)
                    trades.append({
                        "signal_date": dates[sig_t], "exec_date": dates[t],
                        "code": codes[i], "name": names[codes[i]], "side": "SELL",
                        "exec_price": round(settle_px, 3), "shares": sh,
                        "fee": round(float(cur_w[i] * eq_now * cost), 2),
                        "reason": "退市/停牌按最后有效价清算",
                    })
                day_to += float(cur_w[i] * 0.5)
                day_fee += float(cur_w[i] * cost)
                cur_w[i] = 0.0

        # Rebalance AT open[t] using sig_t = t - 1 close (precomputed iso_weeks!)
        dt_w = int(cache["iso_weeks"][t])
        is_new_week = (dt_w != last_wk)
        if is_new_week:
            last_wk = dt_w
            wk_cnt += 1
        force_exit = any(blocked[i, sig_t] and co[i, t] > 0 for i in np.where(cur_w > 0.01)[0])
        if k == 1 or force_exit:
            do_rebal = True
        elif rebalance_freq == "biweekly":
            do_rebal = is_new_week and ((wk_cnt + phase_offset) % 2 == 1)
        else:
            do_rebal = is_new_week

        if do_rebal:
            held_set = {int(i) for i in np.where(cur_w > 0.01)[0]}
            # Lock any currently held CB whose open[t] <= 0 (never sell at 0.0!)
            frozen_idxs = {i for i in held_set if co[i, t] <= 0}
            active_held = held_set - frozen_idxs
            free_budget = max(0.0, 1.0 - sum(cur_w[i] for i in frozen_idxs))
            slots_left = max(top_k - len(frozen_idxs), 0)

            tgt_free_w, _ = compute_target_weights_4b(
                score_mat[:, sig_t], panel, sig_t,
                held_set=active_held, top_k=slots_left, buffer_rank=buffer_rank, exec_t=t,
            )
            new_w = np.zeros(n, dtype=np.float64)
            for fi in frozen_idxs:
                new_w[fi] = cur_w[fi]
            if free_budget > 0:
                new_w += tgt_free_w * free_budget

            diff = new_w - cur_w
            # Final hard guard: never allow any trade on a bar with co[i, t] <= 0
            for i in range(n):
                if abs(diff[i]) > 1e-8 and co[i, t] <= 0:
                    new_w[i] = cur_w[i]
                    diff[i] = 0.0

            to_inc = float(np.abs(diff).sum() * 0.5)
            day_to += to_inc
            day_fee += float(np.abs(diff).sum() * cost)
            if record_trades and to_inc > 0.02:
                for i in range(n):
                    if abs(diff[i]) > 0.02 and co[i, t] > 0:
                        px = float(co[i, t])
                        sh = max((int(abs(diff[i]) * eq_now / px) // lot) * lot, 0)
                        rsn = "强赎/双高硬拦截强平" if (diff[i] < 0 and blocked[i, sig_t]) else "周频双低轮动"
                        trades.append({
                            "signal_date": dates[sig_t], "exec_date": dates[t],
                            "code": codes[i], "name": names[codes[i]],
                            "side": "BUY" if diff[i] > 0 else "SELL",
                            "exec_price": round(px, 3), "shares": sh,
                            "fee": round(float(abs(diff[i]) * eq_now * cost), 2),
                            "reason": rsn,
                        })
            cur_w = new_w

        tos[k] = day_to
        # Step C: UPDATE NAV
        nav[k] = nav[k - 1] * max(1.0 + step_ret - day_fee, 0.05)

    nav_s = pd.Series(nav, index=dates[start_idx : end_idx + 1])
    to_s = pd.Series(tos, index=dates[start_idx : end_idx + 1])
    dom = float(hold_cnt.max() / max(hold_cnt.sum(), 1e-9))
    m = compute_metrics(nav_s, label=label, turnovers=to_s, dominance_ratio=dom, total_trades=len(trades))
    return {"nav": nav_s, "turnovers": to_s, "metrics": m, "trades": trades, "dominance_ratio": dom}


def compute_baselines(panel: dict[str, Any], start_idx: int, end_idx: int) -> dict[str, Any]:
    cache = _prepare_cb_cache(panel)
    dates = panel["dates"][start_idx : end_idx + 1]
    n_days = end_idx - start_idx + 1
    ew_nav, cash_nav = np.ones(n_days), np.ones(n_days)
    mask = panel["tradable_mask"]
    for k in range(1, n_days):
        t = start_idx + k
        v = np.where(mask[:, t - 1])[0]
        ew_nav[k] = ew_nav[k - 1] * (1.0 + (float(np.mean(cache["ret_oo"][v, t])) if len(v) else 0.0))
        cash_nav[k] = cash_nav[k - 1] * (1.0 + cache["cash_ret"][t])
    return {
        "ew": {"nav": pd.Series(ew_nav, index=dates), "metrics": compute_metrics(pd.Series(ew_nav, index=dates), "转债全池等权")},
        "double_low": simulate_cb_portfolio(-panel["double_low"], panel, start_idx, end_idx, label="经典双低Top8"),
        "low_px": simulate_cb_portfolio(-panel["cb_close"], panel, start_idx, end_idx, label="低价防守Top8"),
        "cash": {"nav": pd.Series(cash_nav, index=dates), "metrics": compute_metrics(pd.Series(cash_nav, index=dates), "银华日利现金")},
    }
