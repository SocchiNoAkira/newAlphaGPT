"""High-fidelity rotation backtester & 5 anti-cheating safeguards for Track 1A (etf_global_macro)."""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from core_platform.core_utils.metrics import compute_metrics, fast_yearly_score


def _compute_ma_array(arr: np.ndarray, window: int) -> np.ndarray:
    """Fast vectorized strictly causal rolling mean for numpy [N, T] (cached on panel)."""
    df = pd.DataFrame(arr.T)
    return df.rolling(window=window, min_periods=1).mean().values.T


def _prepare_panel_cache(panel: dict[str, Any], shield_ma_window: int = 60) -> dict[str, Any]:
    cache_key = f"_cached_{shield_ma_window}"
    if cache_key in panel:
        return panel[cache_key]
    hfq_close = panel["hfq_close"].values.T.astype(np.float64)
    hfq_open = panel["hfq_open"].values.T.astype(np.float64)
    raw_open = panel["raw_open"].values.T.astype(np.float64)
    prem = panel["premium_rate"].values.T.astype(np.float64)
    ma_shield = _compute_ma_array(hfq_close, shield_ma_window)
    close_rets = np.zeros_like(hfq_close)
    with np.errstate(all="ignore"):
        close_rets[:, 1:] = np.where(hfq_close[:, :-1] > 0, hfq_close[:, 1:] / hfq_close[:, :-1] - 1.0, 0.0)
    close_rets = np.nan_to_num(close_rets, nan=0.0)
    vol20 = pd.DataFrame(close_rets.T).rolling(window=20, min_periods=1).std(ddof=0).fillna(0.0).values.T + 1e-4
    oto_rets = compute_open_to_open_rets(hfq_open)
    iso_weeks = [int(d.isocalendar()[0]) * 100 + int(d.isocalendar()[1]) for d in pd.to_datetime(panel["dates"])]
    week_end = np.array([True if t == len(iso_weeks) - 1 else (iso_weeks[t] != iso_weeks[t + 1]) for t in range(len(iso_weeks))], dtype=bool)
    years_arr = np.array([int(d[:4]) for d in panel["dates"]], dtype=np.int32)
    codes = panel["codes"]
    risky_idxs = [codes.index(c) for c in panel["cfg"]["risky_codes"]]
    bond_idx = codes.index(panel["cfg"]["harbor_bond_code"])
    cash_idx = codes.index(panel["cfg"]["harbor_cash_code"])
    qdii_flags = [bool(panel["is_qdii"].get(c, False)) for c in codes]
    tradable = panel["tradable_mask"]
    bond_ok_arr = tradable[bond_idx] & np.isfinite(ma_shield[bond_idx]) & (hfq_close[bond_idx] >= ma_shield[bond_idx])
    risky_ok_mat = np.isfinite(ma_shield) & (hfq_close >= ma_shield)
    cached = {
        "hfq_close": hfq_close, "hfq_open": hfq_open, "raw_open": raw_open,
        "prem": prem, "ma_shield": ma_shield, "vol20": vol20,
        "oto_rets": oto_rets, "week_end": week_end, "years_arr": years_arr,
        "risky_idxs": risky_idxs, "bond_idx": bond_idx, "cash_idx": cash_idx,
        "qdii_flags": qdii_flags, "bond_ok_arr": bond_ok_arr, "risky_ok_mat": risky_ok_mat,
    }
    panel[cache_key] = cached
    return cached


def compute_open_to_open_rets(hfq_open: np.ndarray) -> np.ndarray:
    """ret[t] = (open[t+2] - open[t+1]) / open[t+1], strictly aligned to signal generated at close of t."""
    n, t_len = hfq_open.shape
    rets = np.zeros((n, t_len), dtype=np.float64)
    valid = (hfq_open[:, 1:-1] > 0) & (hfq_open[:, 2:] > 0) & np.isfinite(hfq_open[:, 1:-1]) & np.isfinite(hfq_open[:, 2:])
    diff = np.zeros((n, t_len - 2), dtype=np.float64)
    diff[valid] = (hfq_open[:, 2:][valid] - hfq_open[:, 1:-1][valid]) / hfq_open[:, 1:-1][valid]
    rets[:, :-2] = np.clip(diff, -0.25, 0.25)
    return rets


def compute_target_weights_1a(
    score_col: np.ndarray,
    panel: dict[str, Any],
    t: int,
    held_set: set[int] | None = None,
    top_k: int = 2,
    buffer_rank: int = 3,
    use_shield: bool = True,
    shield_ma_window: int = 60,
    weighting: str = "equal",
    apply_qdii_filter: bool = True,
    dropout_indices: set[int] | None = None,
    overheat_z_col: np.ndarray | None = None,
    overheat_z_cap: float | None = None,
) -> tuple[np.ndarray, set[int], dict[str, Any]]:
    """Single source of truth for Track 1A target weights (shared by backtest AND signal_generator!)."""
    cfg = panel["cfg"]
    rules = cfg["rules"]
    codes = panel["codes"]
    is_qdii = panel["is_qdii"]
    max_prem = panel["max_prem"]
    c_data = _prepare_panel_cache(panel, shield_ma_window)
    hfq_close, prem, ma_shield, vol20 = c_data["hfq_close"], c_data["prem"], c_data["ma_shield"], c_data["vol20"]
    tradable = panel["tradable_mask"]
    risky_idxs = [i for i, c in enumerate(codes) if c in set(cfg["risky_codes"]) and (not dropout_indices or i not in dropout_indices)]
    cash_idx = codes.index(cfg["harbor_cash_code"])
    bond_idx = codes.index(cfg["harbor_bond_code"])
    max_prem_limit = float(rules.get("max_qdii_premium", 0.03)) if apply_qdii_filter else 999.0
    held = set(held_set) if held_set else set()

    cand_scores = [(idx, float(score_col[idx])) for idx in risky_idxs if tradable[idx, t] and np.isfinite(score_col[idx])]
    cand_scores.sort(key=lambda x: x[1], reverse=True)
    ranked_idxs = [x[0] for x in cand_scores]
    rank_pos = {idx: r + 1 for r, idx in enumerate(ranked_idxs)}

    blocked_map: dict[int, str] = {}
    def entry_allowed(idx: int) -> bool:
        c = codes[idx]
        if apply_qdii_filter and is_qdii.get(c, False):
            lim = max_prem.get(c) if max_prem.get(c) is not None else max_prem_limit
            if idx not in held and prem[idx, t] > lim:
                blocked_map[idx] = f"QDII溢价{prem[idx, t]:+.2%}超红线{lim:.0%}"
                return False
        return True

    kept = sorted([idx for idx in held if idx in rank_pos and rank_pos[idx] <= buffer_rank], key=lambda i: rank_pos[i])
    chosen = kept[:top_k]
    for idx in ranked_idxs:
        if len(chosen) >= top_k:
            break
        if idx not in chosen and entry_allowed(idx):
            chosen.append(idx)

    new_w = np.zeros(len(codes), dtype=np.float64)
    active_chosen = []
    shielded: set[int] = set()
    for idx in chosen:
        if use_shield and np.isfinite(ma_shield[idx, t]) and hfq_close[idx, t] < ma_shield[idx, t]:
            shielded.add(idx)
        else:
            active_chosen.append(idx)

    if active_chosen:
        if weighting == "inv_vol":
            inv_v = np.array([1.0 / vol20[i, t] for i in active_chosen], dtype=np.float64)
            risky_budget = len(active_chosen) / max(top_k, 1)
            for i, a in zip(active_chosen, inv_v / inv_v.sum() * risky_budget):
                new_w[i] = a
        else:
            slot_w = 1.0 / max(top_k, 1)
            for i in active_chosen:
                new_w[i] = slot_w
        if overheat_z_col is not None and overheat_z_cap is not None:
            for i in active_chosen:
                if np.isfinite(overheat_z_col[i]) and overheat_z_col[i] > overheat_z_cap:
                    new_w[i] *= 0.70

    harbor_weight = max(0.0, 1.0 - new_w.sum())
    if harbor_weight > 1e-6:
        if tradable[bond_idx, t] and np.isfinite(ma_shield[bond_idx, t]) and hfq_close[bond_idx, t] >= ma_shield[bond_idx, t]:
            new_w[bond_idx] += harbor_weight
        else:
            new_w[cash_idx] += harbor_weight

    return new_w, set(active_chosen), {"ranked": cand_scores, "blocked": blocked_map, "shielded": shielded}


def simulate_rotation_weights(
    score_mat: np.ndarray,
    panel: dict[str, Any],
    start_idx: int,
    end_idx: int,
    top_k: int = 2,
    buffer_rank: int = 3,
    rebalance_freq: str = "daily",
    use_shield: bool = True,
    shield_ma_window: int = 60,
    weighting: str = "equal",
    apply_qdii_filter: bool = True,
    dropout_indices: set[int] | None = None,
    record_trades: bool = False,
    phase_offset: int = 0,
    overheat_z_mat: np.ndarray | None = None,
    overheat_z_cap: float | None = None,
) -> dict[str, Any]:
    """Exact day-by-day rotation simulator with natural weight drift, staggered biweekly tranching & shared decision helper."""
    cfg = panel["cfg"]
    rules = cfg["rules"]
    codes: list[str] = panel["codes"]
    names: dict[str, str] = panel["names"]
    dates: list[str] = panel["dates"]

    c_data = _prepare_panel_cache(panel, shield_ma_window)
    raw_open = c_data["raw_open"]
    risky_idxs = [i for i, c in enumerate(codes) if c in set(cfg["risky_codes"])]
    cash_idx = codes.index(cfg["harbor_cash_code"])
    bond_idx = codes.index(cfg["harbor_bond_code"])
    oto_rets = c_data["oto_rets"]
    week_end = c_data["week_end"]
    one_way_cost = float(rules["buy_fee_rate"] + rules["slippage_rate"])
    week_cnt = 0

    prev_w = np.zeros(len(codes), dtype=np.float64)
    prev_w[cash_idx] = 1.0
    w_tr0 = np.zeros(len(codes), dtype=np.float64); w_tr0[cash_idx] = 1.0
    w_tr1 = np.zeros(len(codes), dtype=np.float64); w_tr1[cash_idx] = 1.0
    held_tr0: set[int] = set()
    held_tr1: set[int] = set()
    held_set: set[int] = set()

    nav_vals = [1.0]
    nav_dates = [dates[start_idx]]
    turnovers = []
    weights_hist = []
    trades: list[dict[str, Any]] = []
    capital = float(rules.get("initial_capital", 100_000.0))

    for t in range(start_idx, end_idx):
        oh_col = overheat_z_mat[:, t] if overheat_z_mat is not None else None
        if rebalance_freq == "staggered_biweekly":
            if t == start_idx:
                w0, h0, _ = compute_target_weights_1a(
                    score_mat[:, t], panel, t, held_set=set(),
                    top_k=top_k, buffer_rank=buffer_rank, use_shield=use_shield,
                    shield_ma_window=shield_ma_window, weighting=weighting,
                    apply_qdii_filter=apply_qdii_filter, dropout_indices=dropout_indices,
                    overheat_z_col=oh_col, overheat_z_cap=overheat_z_cap,
                )
                w_tr0 = w0.copy()
                w_tr1 = w0.copy()
                held_tr0 = set(h0)
                held_tr1 = set(h0)
                new_w = 0.5 * (w_tr0 + w_tr1)
            elif week_end[t]:
                week_cnt += 1
                if (week_cnt + phase_offset) % 2 == 1:
                    w_tr0, held_tr0, _ = compute_target_weights_1a(
                        score_mat[:, t], panel, t, held_set=held_tr0,
                        top_k=top_k, buffer_rank=buffer_rank, use_shield=use_shield,
                        shield_ma_window=shield_ma_window, weighting=weighting,
                        apply_qdii_filter=apply_qdii_filter, dropout_indices=dropout_indices,
                        overheat_z_col=oh_col, overheat_z_cap=overheat_z_cap,
                    )
                else:
                    w_tr1, held_tr1, _ = compute_target_weights_1a(
                        score_mat[:, t], panel, t, held_set=held_tr1,
                        top_k=top_k, buffer_rank=buffer_rank, use_shield=use_shield,
                        shield_ma_window=shield_ma_window, weighting=weighting,
                        apply_qdii_filter=apply_qdii_filter, dropout_indices=dropout_indices,
                        overheat_z_col=oh_col, overheat_z_cap=overheat_z_cap,
                    )
                new_w = 0.5 * (w_tr0 + w_tr1)
            else:
                new_w = 0.5 * (w_tr0 + w_tr1)
        else:
            do_rebal = True
            if rebalance_freq == "weekly" and t > start_idx and not week_end[t]:
                do_rebal = False
            elif rebalance_freq == "biweekly" and t > start_idx:
                if not week_end[t]:
                    do_rebal = False
                else:
                    week_cnt += 1
                    if (week_cnt + phase_offset) % 2 != 0:
                        do_rebal = False

            if do_rebal:
                new_w, held_set, _ = compute_target_weights_1a(
                    score_mat[:, t], panel, t, held_set=held_set,
                    top_k=top_k, buffer_rank=buffer_rank, use_shield=use_shield,
                    shield_ma_window=shield_ma_window, weighting=weighting,
                    apply_qdii_filter=apply_qdii_filter, dropout_indices=dropout_indices,
                    overheat_z_col=oh_col, overheat_z_cap=overheat_z_cap,
                )
            else:
                new_w = prev_w.copy()

        delta_w = new_w - prev_w
        turnover = float(np.abs(delta_w).sum() / 2.0)
        tx_cost = float(np.abs(delta_w).sum() * one_way_cost)
        r_vec = np.nan_to_num(oto_rets[:, t], nan=0.0)
        gross_ret = float(np.dot(new_w, r_vec))
        net_ret = gross_ret - tx_cost

        if record_trades and turnover > 1e-4 and t + 1 < len(dates):
            exec_date = dates[t + 1]
            for idx in range(len(codes)):
                dw = delta_w[idx]
                if abs(dw) < 0.02:
                    continue
                px = float(raw_open[idx, t + 1]) if np.isfinite(raw_open[idx, t + 1]) and raw_open[idx, t + 1] > 0 else 0.0
                if px <= 0:
                    continue
                sh = (int(abs(dw) * capital / px) // 100) * 100
                if sh <= 0:
                    continue
                trades.append({
                    "signal_date": dates[t], "exec_date": exec_date,
                    "side": "BUY" if dw > 0 else "SELL",
                    "code": codes[idx], "name": names[codes[idx]],
                    "exec_price": round(px, 4), "shares": sh,
                    "gross_amount": round(sh * px, 2),
                    "fee": round(sh * px * one_way_cost, 2),
                    "target_weight": round(float(new_w[idx]), 4),
                    "reason": "绝对避险切入" if (dw > 0 and idx in (bond_idx, cash_idx)) else ("轮动买入" if dw > 0 else "轮动卖出"),
                })

        capital *= (1.0 + net_ret)
        nav_vals.append(nav_vals[-1] * (1.0 + net_ret))
        nav_dates.append(dates[min(t + 1, len(dates) - 1)])
        turnovers.append(turnover)
        weights_hist.append(new_w.copy())
        # Natural market drift on held weights (fixes free daily rebalancing bias!)
        w_after = new_w * (1.0 + r_vec)
        w_sum = float(w_after.sum())
        prev_w = w_after / w_sum if w_sum > 1e-9 else new_w
        if rebalance_freq == "staggered_biweekly":
            for wt_arr in (w_tr0, w_tr1):
                wa = wt_arr * (1.0 + r_vec)
                ws = float(wa.sum())
                if ws > 1e-9:
                    wt_arr[:] = wa / ws

    nav_s = pd.Series(nav_vals[1:], index=nav_dates[1:])
    to_s = pd.Series(turnovers, index=nav_dates[1:])
    w_mat = np.vstack(weights_hist) if weights_hist else np.zeros((1, len(codes)))
    # Dominance ratio: max share of days any single risky ETF holds > 10% weight
    risky_dom = float(np.max((w_mat[:, risky_idxs] > 0.10).mean(axis=0))) if len(w_mat) else 0.0

    metrics = compute_metrics(
        nav_s,
        label="AlphaGPT专家团",
        turnovers=to_s,
        dominance_ratio=risky_dom,
        total_trades=len(trades),
    )
    return {
        "nav": nav_s,
        "turnover": to_s,
        "weights": w_mat,
        "metrics": metrics,
        "trades": trades,
        "dominance_ratio": risky_dom,
    }


def compute_baselines(
    panel: dict[str, Any],
    start_idx: int,
    end_idx: int,
    win_freq: str = "weekly",
    win_wt: str = "equal",
) -> dict[str, dict[str, Any]]:
    """Compute all 5 mandatory foolproof baselines across the exact same date range."""
    codes = panel["codes"]
    dates = panel["dates"]
    hfq_open = panel["hfq_open"].values.T.astype(np.float64)
    hfq_close = panel["hfq_close"].values.T.astype(np.float64)
    tradable = panel["tradable_mask"]
    oto_rets = compute_open_to_open_rets(hfq_open)
    one_way_cost = float(panel["cfg"]["rules"]["buy_fee_rate"] + panel["cfg"]["rules"]["slippage_rate"])
    idx_dates = dates[start_idx + 1 : end_idx + 1] if end_idx < len(dates) else dates[start_idx + 1 :]
    n_steps = end_idx - start_idx

    def _run_drift_bh(w_init: np.ndarray, label: str):
        """True zero-trade natural-drift buy-and-hold baseline (NO free daily rebalancing!)."""
        nav = [1.0]
        cur_w = w_init.copy()
        tos = []
        for k in range(n_steps):
            t = start_idx + k
            r_vec = np.nan_to_num(oto_rets[:, t], nan=0.0)
            if k == 0:
                to = float(np.abs(cur_w).sum() / 2.0)
                tx = float(np.abs(cur_w).sum() * one_way_cost)
            else:
                to, tx = 0.0, 0.0
            nav.append(nav[-1] * (1.0 + float(np.dot(cur_w, r_vec)) - tx))
            tos.append(to)
            wa = cur_w * (1.0 + r_vec)
            ws = float(wa.sum())
            cur_w = wa / ws if ws > 1e-9 else cur_w
        s_nav = pd.Series(nav[1:], index=idx_dates[: len(nav) - 1])
        s_to = pd.Series(tos, index=idx_dates[: len(tos)])
        return {"nav": s_nav, "metrics": compute_metrics(s_nav, label=label, turnovers=s_to)}

    def _run_static_weights(w_vec_fn, label: str):
        nav = [1.0]
        prev_w = np.zeros(len(codes))
        tos = []
        for k in range(n_steps):
            t = start_idx + k
            w = w_vec_fn(t)
            r_vec = np.nan_to_num(oto_rets[:, t], nan=0.0)
            to = float(np.abs(w - prev_w).sum() / 2.0)
            net_r = float(np.dot(w, r_vec)) - float(np.abs(w - prev_w).sum() * one_way_cost)
            nav.append(nav[-1] * (1.0 + net_r))
            tos.append(to)
            wa = w * (1.0 + r_vec)
            ws = float(wa.sum())
            prev_w = wa / ws if ws > 1e-9 else w
        s_nav = pd.Series(nav[1:], index=idx_dates[: len(nav) - 1])
        s_to = pd.Series(tos, index=idx_dates[: len(tos)])
        return {"nav": s_nav, "metrics": compute_metrics(s_nav, label=label, turnovers=s_to)}

    # 1) CSI300 B&H (true zero-trade drift)
    i_300 = codes.index("510300.SH")
    w_300 = np.zeros(len(codes)); w_300[i_300] = 1.0
    b_csi300 = _run_drift_bh(w_300, "基线1:沪深300持有")

    # 2) Equal-weight all tradable risky ETFs (monthly-ish? no, natural drift unless new ETF enters)
    risky_idxs = [codes.index(c) for c in panel["cfg"]["risky_codes"]]
    def w_eq(t):
        act = [i for i in risky_idxs if tradable[i, t]]
        w = np.zeros(len(codes))
        if act:
            for i in act:
                w[i] = 1.0 / len(act)
        return w
    b_eq = _run_static_weights(w_eq, "基线2:全池等权持有")

    # 3) 50% Nasdaq + 50% Gold B&H (TRUE zero-trade drift — no free daily rebalancing!)
    i_ndx = codes.index("513100.SH")
    i_gld = codes.index("518880.SH")
    w_ng = np.zeros(len(codes)); w_ng[i_ndx] = 0.5; w_ng[i_gld] = 0.5
    b_ng = _run_drift_bh(w_ng, "基线3:纳指+黄金躺平")

    # 4) Handcrafted 20D smooth momentum (slope * R^2) Top-2 (same shell!)
    from core_platform.core_utils.causal import rolling_slope_r2
    import torch
    ts20 = rolling_slope_r2(torch.tensor(np.nan_to_num(hfq_close, nan=1.0), dtype=torch.float32), window=20).numpy()
    r_hand = simulate_rotation_weights(ts20, panel, start_idx, end_idx, top_k=2, buffer_rank=3, rebalance_freq=win_freq, weighting=win_wt, use_shield=True, apply_qdii_filter=True)
    r_hand["metrics"].label = "基线4:手工20日斜率Top2(同壳)"

    # 5) Handcrafted CSI300 60D MA timing
    ma60 = _compute_ma_array(hfq_close, 60)
    i_cash = codes.index(panel["cfg"]["harbor_cash_code"])
    def w_ma60(t):
        w = np.zeros(len(codes))
        if np.isfinite(ma60[i_300, t]) and hfq_close[i_300, t] >= ma60[i_300, t]:
            w[i_300] = 1.0
        else:
            w[i_cash] = 1.0
        return w
    b_ma = _run_static_weights(w_ma60, "基线5:沪深300-60日均线")

    return {
        "csi300": b_csi300,
        "equal_weight": b_eq,
        "nasdaq_gold": b_ng,
        "handcrafted_slope": r_hand,
        "csi300_ma60": b_ma,
    }


def score_formula_anti_cheat(
    score_mat: np.ndarray,
    panel: dict[str, Any],
    start_idx: int,
    end_idx: int,
    rebalance_freq: str = "daily",
    weighting: str = "equal",
    dropout_count: int = 1,
    dominance_limit: float = 0.85,
    rng: np.random.Generator | None = None,
    phase_offset: int = 0,
) -> float:
    """Ultra-fast anti-cheating RL reward: Universe Dropout + Yearly Bucket Worst-Year + Dominance Penalty."""
    if rebalance_freq == "staggered_biweekly":
        s0 = score_formula_anti_cheat(
            score_mat, panel, start_idx, end_idx, rebalance_freq="biweekly", weighting=weighting,
            dropout_count=dropout_count, dominance_limit=dominance_limit, rng=rng, phase_offset=0,
        )
        s1 = score_formula_anti_cheat(
            score_mat, panel, start_idx, end_idx, rebalance_freq="biweekly", weighting=weighting,
            dropout_count=0, dominance_limit=dominance_limit, rng=None, phase_offset=1,
        )
        return float(0.5 * (s0 + s1))
    c_data = _prepare_panel_cache(panel, int(panel["cfg"]["rules"]["shield_ma_window"]))
    codes = panel["codes"]
    risky_idxs = c_data["risky_idxs"]
    bond_idx = c_data["bond_idx"]
    cash_idx = c_data["cash_idx"]
    prem = c_data["prem"]
    oto_rets = c_data["oto_rets"]
    week_end = c_data["week_end"]
    years_arr = c_data["years_arr"][start_idx:end_idx]
    tradable = panel["tradable_mask"]
    qdii_flags = c_data["qdii_flags"]
    bond_ok_arr = c_data["bond_ok_arr"]
    risky_ok_mat = c_data["risky_ok_mat"]

    drop_set: set[int] = set()
    if dropout_count > 0 and rng is not None:
        pool = [i for i in risky_idxs if codes[i] != panel["cfg"]["harbor_bond_code"]]
        picked = rng.choice(pool, size=min(dropout_count, len(pool) - 3), replace=False)
        drop_set = set(int(x) for x in picked)

    active_risky = [i for i in risky_idxs if i not in drop_set]
    rules = panel["cfg"]["rules"]
    top_k = int(rules["top_k"])
    buffer_rank = int(rules["buffer_rank"])
    use_shield = bool(rules["abs_momentum_shield"])
    max_prem_lim = float(rules.get("max_qdii_premium", 0.03))
    one_way_cost = float(rules["buy_fee_rate"] + rules["slippage_rate"])

    n_codes = len(codes)
    n_days = end_idx - start_idx
    if n_days <= 0:
        return -5.0

    # Precompute rebalance day offsets (cacheable per frequency, phase & slice)
    rk_key = ("_rebal_ks", rebalance_freq, int(phase_offset), start_idx, end_idx)
    rk_cached = c_data.get(rk_key)
    if rk_cached is None:
        if rebalance_freq == "weekly":
            rebal_ks = [k for k in range(n_days) if k == 0 or week_end[start_idx + k]]
        elif rebalance_freq == "biweekly":
            rebal_ks = [0]
            wk_cnt = 0
            for k in range(1, n_days):
                if week_end[start_idx + k]:
                    wk_cnt += 1
                    if (wk_cnt + phase_offset) % 2 == 0:
                        rebal_ks.append(k)
        else:
            rebal_ks = list(range(n_days))
        rebal_arr = np.array(rebal_ks, dtype=np.int32)
        lengths = np.diff(np.append(rebal_arr, n_days))
        rk_cached = (rebal_ks, lengths)
        c_data[rk_key] = rk_cached
    else:
        rebal_ks, lengths = rk_cached

    prev_w = np.zeros(n_codes, dtype=np.float64)
    prev_w[cash_idx] = 1.0
    held: set[int] = set()
    n_rebal = len(rebal_ks)
    w_period = np.zeros((n_rebal, n_codes), dtype=np.float64)
    tos = np.zeros(n_days, dtype=np.float64)
    tx_costs = np.zeros(n_days, dtype=np.float64)
    hold_days = np.zeros(n_codes, dtype=np.int32)
    slot_w = 1.0 / max(top_k, 1)

    for j, k in enumerate(rebal_ks):
        t = start_idx + k
        pairs = [(float(score_mat[i, t]), i) for i in active_risky if tradable[i, t]]
        pairs.sort(reverse=True)
        rank_pos = {i: r + 1 for r, (_, i) in enumerate(pairs)}
        kept = [i for i in held if i in rank_pos and rank_pos[i] <= buffer_rank]
        chosen = kept[:top_k]
        for _, i in pairs:
            if len(chosen) >= top_k:
                break
            if i in chosen:
                continue
            if qdii_flags[i] and i not in held and prem[i, t] > max_prem_lim:
                continue
            chosen.append(i)
        new_w = w_period[j]
        new_held = set()
        for i in chosen:
            if use_shield and not risky_ok_mat[i, t]:
                continue
            new_w[i] = slot_w
            new_held.add(i)
        rem = max(0.0, 1.0 - float(new_w.sum()))
        if rem > 1e-6:
            new_w[bond_idx if bond_ok_arr[t] else cash_idx] += rem
        held = new_held

        dw_abs = float(np.abs(new_w - prev_w).sum())
        tos[k] = dw_abs * 0.5
        tx_costs[k] = dw_abs * one_way_cost
        hold_days += (new_w > 0.10).astype(np.int32) * int(lengths[j])
        prev_w = new_w

    w_daily = np.repeat(w_period, lengths, axis=0)
    gross_rets = np.einsum("kn,nk->k", w_daily, oto_rets[:, start_idx:end_idx])
    nav_arr = np.cumprod(1.0 + gross_rets - tx_costs)

    dom = float(np.max(hold_days[risky_idxs]) / max(n_days, 1))
    return fast_yearly_score(nav_arr, years_arr, tos, dominance_ratio=dom, dominance_limit=dominance_limit, to_limit=10.0, to_coef=0.10, dom_coef=6.0)
