"""Track 3 (A-Share Stocks) fast RankICIR scorer + realistic T+1/limit/lot/stamp-duty portfolio backtester."""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import torch

from core_platform.core_utils.causal import cs_rank
from core_platform.core_utils.metrics import compute_metrics


def _limit_pct_for_code(code: str) -> float:
    return 0.20 if code.startswith(("300", "301", "688")) else 0.10


def _prepare_ashare_cache(panel: dict[str, Any]) -> dict[str, Any]:
    if "_cache" in panel:
        return panel["_cache"]
    ho = panel["hfq_open"]
    hc = panel["hfq_close"]
    ro = panel["raw_open"]
    rc = panel["raw_close"]
    n, t_len = hc.shape
    ret_oo = np.zeros((n, t_len), dtype=np.float64)
    ret_oo[:, 1:] = np.where(ho[:, :-1] > 0, ho[:, 1:] / np.maximum(ho[:, :-1], 1e-9) - 1.0, 0.0)
    ret_oo = np.clip(ret_oo, -0.35, 0.35)

    # 5-day & 20-day forward returns for blended RankICIR strictly inside train split!
    fwd_5 = np.zeros((n, t_len), dtype=np.float64)
    fwd_5[:, :-6] = np.where(ho[:, 1:-5] > 0, ho[:, 6:] / np.maximum(ho[:, 1:-5], 1e-9) - 1.0, 0.0)
    fwd_5 = np.clip(fwd_5, -0.5, 0.5)
    fwd_20 = np.zeros((n, t_len), dtype=np.float64)
    fwd_20[:, :-21] = np.where(ho[:, 1:-20] > 0, ho[:, 21:] / np.maximum(ho[:, 1:-20], 1e-9) - 1.0, 0.0)
    fwd_20 = np.clip(fwd_20, -0.6, 0.8)

    # Limit-up / limit-down open unfillable masks on ADJUSTED prices (no false locks on ex-dividend/split days!)
    lim_arr = np.array([_limit_pct_for_code(c) for c in panel["codes"]], dtype=np.float64)[:, None]
    prev_hc = np.zeros_like(hc)
    prev_hc[:, 1:] = hc[:, :-1]
    open_chg = np.where((prev_hc > 0) & (ho > 0), ho / np.maximum(prev_hc, 1e-9) - 1.0, 0.0)
    limit_up = open_chg >= (lim_arr - 0.005)
    limit_down = open_chg <= -(lim_arr - 0.005)

    # Baseline features: reversal+lowvol & value EP+BP
    ret5 = np.zeros((n, t_len))
    vol20 = np.zeros((n, t_len))
    for i in range(n):
        sc = pd.Series(hc[i]).replace(0, np.nan).ffill()
        ret5[i] = sc.pct_change(5).fillna(0.0).values
        vol20[i] = sc.pct_change().rolling(20, min_periods=5).std().fillna(0.02).values
    bm = panel["bm_hfq_close"]
    bm_o = panel["bm_hfq_open"]
    bm_ret_oo = np.zeros(t_len)
    bm_ret_oo[1:] = bm_o[1:] / np.maximum(bm_o[:-1], 1e-9) - 1.0
    bm_ma60 = pd.Series(bm).rolling(60, min_periods=10).mean().values
    cc = panel["cash_hfq_close"]
    cash_ret = np.zeros(t_len)
    cash_ret[1:] = cc[1:] / np.maximum(cc[:-1], 1e-9) - 1.0

    # Precompute cross-sectional ranks of fwd_5 & fwd_20 on mask for fast blended RankIC
    fwd_rank = np.zeros((n, t_len), dtype=np.float64)
    fwd_20_rank = np.zeros((n, t_len), dtype=np.float64)
    mask = panel["tradable_mask"]
    for t in range(t_len - 6):
        m = mask[:, t]
        if m.sum() >= 10:
            v = fwd_5[m, t]
            rk = np.argsort(np.argsort(v)).astype(np.float64)
            fwd_rank[m, t] = (rk - rk.mean()) / (rk.std() + 1e-8)
            if t < t_len - 21:
                v20 = fwd_20[m, t]
                rk20 = np.argsort(np.argsort(v20)).astype(np.float64)
                fwd_20_rank[m, t] = (rk20 - rk20.mean()) / (rk20.std() + 1e-8)

    dt_idx = pd.to_datetime(panel["dates"])
    iso_cal = dt_idx.isocalendar()
    iso_weeks = (iso_cal.year.values.astype(np.int32) * 100 + iso_cal.week.values.astype(np.int32))
    ym_arr = [d[:7] for d in panel["dates"]]

    cache = {
        "ret_oo": ret_oo, "fwd_5": fwd_5, "fwd_rank": fwd_rank, "fwd_20_rank": fwd_20_rank,
        "limit_up": limit_up, "limit_down": limit_down,
        "bm_ret_oo": bm_ret_oo, "bm_ma60": bm_ma60, "cash_ret": cash_ret,
        "iso_weeks": iso_weeks, "ym_arr": ym_arr,
        "rev_lowvol": -ret5 - vol20 * 10.0,
        "val_score": np.where(panel["pe"] > 0, 1.0 / np.clip(panel["pe"], 2, 300), 0.0) * 50.0 + np.where(panel["pb"] > 0, 1.0 / np.clip(panel["pb"], 0.2, 50), 0.0) * 10.0,
    }
    panel["_cache"] = cache
    return cache


def batch_score_3_tensor(
    scores_b: torch.Tensor,
    panel: dict[str, Any],
    train_s: int,
    train_e: int,
) -> torch.Tensor:
    """100% loop-free batched GPU/CPU 0.30*5D + 0.70*20D RankICIR + rank autocorrelation ([U, N, T] -> [U])."""
    u = scores_b.shape[0]
    dev = scores_b.device
    if u == 0:
        return torch.empty(0, device=dev, dtype=torch.float32)

    cache = _prepare_ashare_cache(panel)
    end_safe = max(train_s + 25, train_e - 21)
    g_cache = panel.setdefault("_gpu_cache", {})
    tkey = ("3", str(dev), int(train_s), int(end_safe))
    tc = g_cache.get(tkey)
    if tc is None:
        sl = slice(train_s, end_safe, 2)
        m_np = panel["tradable_mask"][:, sl]
        m_sub = torch.tensor(m_np, dtype=torch.bool, device=dev)
        m_f = m_sub.to(torch.float32)
        cnt = m_f.sum(dim=0)
        cnt_ok = cnt >= 12.0
        f5 = torch.tensor(cache["fwd_rank"][:, sl], dtype=torch.float32, device=dev) * m_f
        f20 = torch.tensor(cache["fwd_20_rank"][:, sl], dtype=torch.float32, device=dev) * m_f
        both = (m_sub[:, 1:] & m_sub[:, :-1]).to(torch.float32)
        both_cnt = both.sum(dim=0)
        tc = (m_sub, m_f, cnt, cnt.clamp(min=1.0), cnt_ok, f5, f20, both, both_cnt, both_cnt.clamp(min=1.0))
        g_cache[tkey] = tc

    m_sub, m_f, cnt, cnt_safe, cnt_ok, f5, f20, both, both_cnt, both_safe = tc
    m_f3 = m_f.unsqueeze(0)
    cnt_s3 = cnt_safe.view(1, 1, -1)

    s = torch.nan_to_num(scores_b[:, :, train_s:end_safe:2].to(torch.float32), nan=0.0, posinf=0.0, neginf=0.0)
    s_mean = (s * m_f3).sum(dim=1, keepdim=True) / cnt_s3
    s_var = (((s - s_mean) * m_f3) ** 2).sum(dim=1) / cnt_safe.unsqueeze(0)  # [U, L]
    day_ok = cnt_ok.unsqueeze(0) & (s_var > 1e-12)
    day_ok_f = day_ok.to(torch.float32)
    day_cnt = day_ok_f.sum(dim=1)

    rk = cs_rank(s, m_sub)
    rk_mean = (rk * m_f3).sum(dim=1, keepdim=True) / cnt_s3
    rk_std = torch.sqrt((((rk - rk_mean) * m_f3) ** 2).sum(dim=1, keepdim=True) / cnt_s3 + 1e-12)
    srk = ((rk - rk_mean) / (rk_std + 1e-8)) * m_f3

    ic5 = (srk * f5.unsqueeze(0)).sum(dim=1) / cnt_safe.unsqueeze(0)
    ic20 = (srk * f20.unsqueeze(0)).sum(dim=1) / cnt_safe.unsqueeze(0)
    ics = (0.30 * ic5 + 0.70 * ic20) * day_ok_f
    denom = day_cnt.clamp(min=1.0)
    mean_ic = ics.sum(dim=1) / denom
    var_ic = (((ics - mean_ic.unsqueeze(1)) * day_ok_f) ** 2).sum(dim=1) / denom
    std_ic = torch.sqrt(var_ic.clamp(min=0.0))

    pair_ok = day_ok[:, 1:] & day_ok[:, :-1] & (both_cnt.unsqueeze(0) >= 10.0)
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
    sc = torch.where(day_cnt >= 30.0, sc, torch.full_like(sc, -5.0))
    return torch.nan_to_num(sc, nan=-5.0, posinf=12.0, neginf=-8.0)


def compute_target_weights_3(
    score_col: np.ndarray,
    panel: dict[str, Any],
    sig_t: int,
    held_set: set[int] | None = None,
    top_k: int = 8,
    buffer_rank: int = 14,
    max_per_industry: int = 3,
    use_regime: bool = False,
    eq_now: float | None = None,
    exec_prices: np.ndarray | None = None,
) -> tuple[np.ndarray, list[int], np.ndarray, float]:
    """Single source of truth for Track 3 target weights (shared by backtest AND signal_generator)."""
    cfg = panel["cfg"]
    codes = panel["codes"]
    inds = panel["industries"]
    mask = panel["tradable_mask"]
    bm_c = panel["bm_hfq_close"]
    bm_ma60 = _prepare_ashare_cache(panel)["bm_ma60"]
    lot = int(cfg["rules"]["lot_size"])
    if eq_now is None:
        eq_now = float(cfg["rules"]["initial_capital"])
    px_arr = exec_prices if exec_prices is not None else panel["raw_close"][:, sig_t]
    held = set(held_set) if held_set else set()

    target_gross = 1.0
    if use_regime and np.isfinite(bm_ma60[sig_t]) and bm_c[sig_t] < bm_ma60[sig_t]:
        target_gross = 0.50

    valid = np.where(mask[:, sig_t])[0]
    order = valid[np.argsort(score_col[valid])[::-1]] if len(valid) else np.array([], dtype=int)
    rank_map = {int(idx): r for r, idx in enumerate(order, 1)}
    slot_budget = eq_now * (target_gross / max(top_k, 1))

    chosen: list[int] = []
    ind_cnt: dict[str, int] = {}
    for i in sorted(held):
        if len(chosen) >= top_k:
            break
        if rank_map.get(int(i), 999) <= buffer_rank and ind_cnt.get(inds[codes[i]], 0) < max_per_industry:
            chosen.append(int(i))
            ind_cnt[inds[codes[i]]] = ind_cnt.get(inds[codes[i]], 0) + 1

    for i in order:
        if len(chosen) >= top_k:
            break
        ii = int(i)
        if ii in chosen or ind_cnt.get(inds[codes[ii]], 0) >= max_per_industry:
            continue
        if px_arr[ii] <= 0 or px_arr[ii] * lot > slot_budget * 1.15:
            continue
        chosen.append(ii)
        ind_cnt[inds[codes[ii]]] = ind_cnt.get(inds[codes[ii]], 0) + 1

    desired_w = np.zeros(len(codes), dtype=np.float64)
    if chosen:
        each_w = target_gross / len(chosen)
        for ii in chosen:
            desired_w[ii] = each_w
    return desired_w, chosen, order, target_gross


def simulate_ashare_portfolio(
    score_mat: np.ndarray,
    panel: dict[str, Any],
    start_idx: int,
    end_idx: int,
    top_k: int = 8,
    buffer_rank: int = 14,
    max_per_industry: int = 3,
    use_regime: bool = False,
    rebalance_freq: str = "weekly",
    record_trades: bool = False,
    label: str = "AlphaGPT专家团",
    fee_override: float | None = None,
    phase_offset: int = 0,
) -> dict[str, Any]:
    cache = _prepare_ashare_cache(panel)
    cfg = panel["cfg"]
    rules = cfg["rules"]
    codes = panel["codes"]
    names = panel["names"]
    inds = panel["industries"]
    dates = panel["dates"]
    mask = panel["tradable_mask"]
    ro = panel["raw_open"]
    vol_lots = panel["volume_lots"]
    ret_oo = cache["ret_oo"]
    lim_up = cache["limit_up"]
    lim_down = cache["limit_down"]
    cash_ret = cache["cash_ret"]
    bm_c = panel["bm_hfq_close"]
    bm_ma60 = cache["bm_ma60"]

    buy_cost = fee_override if fee_override is not None else float(rules["buy_fee_rate"]) + float(rules["slippage_rate"])
    sell_cost = fee_override if fee_override is not None else float(rules["sell_fee_rate"]) + float(rules["slippage_rate"])
    init_cap = float(rules["initial_capital"])
    lot = int(rules["lot_size"])

    n, n_days = len(codes), end_idx - start_idx + 1
    nav = np.ones(n_days, dtype=np.float64)
    tos = np.zeros(n_days, dtype=np.float64)
    trades: list[dict[str, Any]] = []
    cur_w = np.zeros(n, dtype=np.float64)
    w_tr0 = np.zeros(n, dtype=np.float64)
    w_tr1 = np.zeros(n, dtype=np.float64)
    held_tr0: set[int] = set()
    held_tr1: set[int] = set()
    hold_cnt = np.zeros(n, dtype=np.float64)
    last_week = -1
    last_ym = ""
    wk_cnt = 0

    for k in range(1, n_days):
        t = start_idx + k
        sig_t = t - 1
        # Step A: EARN FIRST on PREVIOUS cur_w (held from open[t-1] to open[t]) + natural weight drift!
        cash_w = max(0.0, 1.0 - cur_w.sum())
        port_ret = float(np.dot(cur_w, ret_oo[:, t])) + cash_w * cash_ret[t]
        hold_cnt += cur_w
        w_after = cur_w * (1.0 + ret_oo[:, t])
        c_after = cash_w * (1.0 + cash_ret[t])
        tot_after = float(w_after.sum()) + c_after
        if tot_after > 1e-9:
            cur_w = w_after / tot_after
        if rebalance_freq == "staggered_biweekly":
            for wt_arr in (w_tr0, w_tr1):
                cw = max(0.0, 1.0 - float(wt_arr.sum()))
                wa = wt_arr * (1.0 + ret_oo[:, t])
                ca = cw * (1.0 + cash_ret[t])
                ta = float(wa.sum()) + ca
                if ta > 1e-9:
                    wt_arr[:] = wa / ta

        # Step B: REBALANCE AT open[t] using sig_t = t - 1 close (precomputed iso_weeks & ym_arr!)
        dt_w = int(cache["iso_weeks"][t])
        ym = cache["ym_arr"][t]
        is_new_week = (dt_w != last_week)
        is_new_month = (ym != last_ym)
        if is_new_week:
            last_week = dt_w
            wk_cnt += 1
        if is_new_month:
            last_ym = ym

        if k == 1:
            do_rebal = True
        elif rebalance_freq == "monthly":
            do_rebal = is_new_month
        elif rebalance_freq == "biweekly":
            do_rebal = is_new_week and ((wk_cnt + phase_offset) % 2 == 1)
        elif rebalance_freq == "staggered_biweekly":
            do_rebal = is_new_week
        else:
            do_rebal = is_new_week
        new_w = cur_w.copy()
        day_fee = 0.0
        day_to = 0.0

        if do_rebal:
            eq_now = nav[k - 1] * init_cap
            if rebalance_freq == "staggered_biweekly":
                if k == 1:
                    d0, c0, _, _ = compute_target_weights_3(
                        score_mat[:, sig_t], panel, sig_t, held_set=set(),
                        top_k=top_k, buffer_rank=buffer_rank, max_per_industry=max_per_industry,
                        use_regime=use_regime, eq_now=eq_now, exec_prices=ro[:, t],
                    )
                    w_tr0[:] = d0
                    w_tr1[:] = d0
                    held_tr0 = set(int(i) for i in c0)
                    held_tr1 = set(int(i) for i in c0)
                elif (wk_cnt + phase_offset) % 2 == 1:
                    d0, c0, _, _ = compute_target_weights_3(
                        score_mat[:, sig_t], panel, sig_t, held_set=held_tr0,
                        top_k=top_k, buffer_rank=buffer_rank, max_per_industry=max_per_industry,
                        use_regime=use_regime, eq_now=eq_now, exec_prices=ro[:, t],
                    )
                    w_tr0[:] = d0
                    held_tr0 = set(int(i) for i in c0)
                else:
                    d1, c1, _, _ = compute_target_weights_3(
                        score_mat[:, sig_t], panel, sig_t, held_set=held_tr1,
                        top_k=top_k, buffer_rank=buffer_rank, max_per_industry=max_per_industry,
                        use_regime=use_regime, eq_now=eq_now, exec_prices=ro[:, t],
                    )
                    w_tr1[:] = d1
                    held_tr1 = set(int(i) for i in c1)
                desired_w = 0.5 * (w_tr0 + w_tr1)
            else:
                held_set = {int(i) for i in np.where(cur_w > 0.01)[0]}
                desired_w, _, _, _ = compute_target_weights_3(
                    score_mat[:, sig_t], panel, sig_t, held_set=held_set,
                    top_k=top_k, buffer_rank=buffer_rank, max_per_industry=max_per_industry,
                    use_regime=use_regime, eq_now=eq_now, exec_prices=ro[:, t],
                )

            # Pass 1: SELLS first to free cash before evaluating BUYS (fixes 196 dropped buy orders!)
            for i in range(n):
                if desired_w[i] < cur_w[i] - 0.005:
                    if vol_lots[i, t] <= 0 or lim_down[i, t]:
                        continue  # Stuck! Cannot sell limit-down or suspended
                    diff = cur_w[i] - desired_w[i]
                    new_w[i] = desired_w[i]
                    day_fee += diff * sell_cost
                    day_to += diff * 0.5
                    if record_trades:
                        sh = max((int(diff * eq_now / max(ro[i, t], 1e-4)) // lot) * lot, 0)
                        trades.append({"signal_date": dates[sig_t], "exec_date": dates[t], "code": codes[i], "name": names[codes[i]], "side": "SELL", "exec_price": round(float(ro[i, t]), 2), "shares": sh, "fee": round(float(diff * eq_now * sell_cost), 2), "reason": "周频调仓卖出"})

            # Pass 2: BUYS using freed cash
            for i in range(n):
                if desired_w[i] > cur_w[i] + 0.005:
                    if vol_lots[i, t] <= 0 or lim_up[i, t]:
                        continue  # Cannot buy limit-up or suspended
                    avail_buy = min(desired_w[i] - cur_w[i], max(0.0, 1.0 - float(new_w.sum())))
                    if avail_buy <= 0.005:
                        continue
                    new_w[i] = cur_w[i] + avail_buy
                    day_fee += avail_buy * buy_cost
                    day_to += avail_buy * 0.5
                    if record_trades:
                        sh = max((int(avail_buy * eq_now / max(ro[i, t], 1e-4)) // lot) * lot, 0)
                        trades.append({"signal_date": dates[sig_t], "exec_date": dates[t], "code": codes[i], "name": names[codes[i]], "side": "BUY", "exec_price": round(float(ro[i, t]), 2), "shares": sh, "fee": round(float(avail_buy * eq_now * buy_cost), 2), "reason": "周频调仓买入"})

        cur_w = new_w
        tos[k] = day_to
        # Step C: UPDATE NAV
        nav[k] = nav[k - 1] * max(1.0 + port_ret - day_fee, 0.05)

    nav_s = pd.Series(nav, index=dates[start_idx : end_idx + 1])
    to_s = pd.Series(tos, index=dates[start_idx : end_idx + 1])
    dom = float(hold_cnt.max() / max(hold_cnt.sum(), 1e-9))
    m = compute_metrics(nav_s, label=label, turnovers=to_s, dominance_ratio=dom, total_trades=len(trades))
    return {"nav": nav_s, "turnovers": to_s, "metrics": m, "trades": trades, "dominance_ratio": dom}


def compute_baselines(
    panel: dict[str, Any],
    start_idx: int,
    end_idx: int,
    rebalance_freq: str = "weekly",
    use_regime: bool = False,
) -> dict[str, Any]:
    cache = _prepare_ashare_cache(panel)
    dates = panel["dates"][start_idx : end_idx + 1]
    n_days = end_idx - start_idx + 1
    bm_nav = np.ones(n_days)
    ew_nav = np.ones(n_days)
    mask = panel["tradable_mask"]
    for k in range(1, n_days):
        t = start_idx + k
        bm_nav[k] = bm_nav[k - 1] * (1.0 + cache["bm_ret_oo"][t])
        v = np.where(mask[:, t - 1])[0]
        ew_nav[k] = ew_nav[k - 1] * (1.0 + (float(np.mean(cache["ret_oo"][v, t])) if len(v) else 0.0))
    bm_s = pd.Series(bm_nav, index=dates)
    ew_s = pd.Series(ew_nav, index=dates)
    return {
        "csi300": {"nav": bm_s, "metrics": compute_metrics(bm_s, "沪深300ETF(510300)")},
        "ew": {"nav": ew_s, "metrics": compute_metrics(ew_s, "36蓝筹等权持有")},
        "rev_lv": simulate_ashare_portfolio(cache["rev_lowvol"], panel, start_idx, end_idx, use_regime=use_regime, rebalance_freq=rebalance_freq, label="反转+低波手工Top8(同壳)"),
        "value": simulate_ashare_portfolio(cache["val_score"], panel, start_idx, end_idx, use_regime=use_regime, rebalance_freq=rebalance_freq, label="低估值EP+BP手工Top8(同壳)"),
    }
