"""High-fidelity rotation backtester & 5 anti-cheating safeguards for Track 1A (etf_global_macro)."""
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


def batch_score_1a_tensor(
    scores_b: torch.Tensor,
    panel: dict[str, Any],
    start_idx: int,
    end_idx: int,
    rebalance_freq: str = "weekly",
    weighting: str = "equal",
    dropout_count: int = 1,
    dominance_limit: float = 0.85,
    use_dropout: bool = False,
    rng: np.random.Generator | None = None,
    phase_offset: int = 0,
) -> torch.Tensor:
    """Pure-PyTorch batched GPU anti-cheating scorer for Track 1A ([U, N, T] -> [U], zero syncs!)."""
    if rebalance_freq == "staggered_biweekly":
        s0 = batch_score_1a_tensor(
            scores_b, panel, start_idx, end_idx, rebalance_freq="biweekly", weighting=weighting,
            dropout_count=dropout_count, dominance_limit=dominance_limit,
            use_dropout=use_dropout, rng=rng, phase_offset=0,
        )
        s1 = batch_score_1a_tensor(
            scores_b, panel, start_idx, end_idx, rebalance_freq="biweekly", weighting=weighting,
            dropout_count=0, dominance_limit=dominance_limit,
            use_dropout=False, rng=None, phase_offset=1,
        )
        return 0.5 * (s0 + s1)

    u = scores_b.shape[0]
    dev = scores_b.device
    if u == 0:
        return torch.empty(0, device=dev, dtype=torch.float32)
    n_days = end_idx - start_idx
    if n_days <= 0:
        return torch.full((u,), -5.0, device=dev, dtype=torch.float32)

    rules = panel["cfg"]["rules"]
    ma_win = int(rules["shield_ma_window"])
    c_data = _prepare_panel_cache(panel, ma_win)
    codes = panel["codes"]
    risky_idxs = c_data["risky_idxs"]
    bond_idx = c_data["bond_idx"]
    cash_idx = c_data["cash_idx"]
    top_k = int(rules["top_k"])
    buffer_rank = int(rules["buffer_rank"])
    use_shield = bool(rules["abs_momentum_shield"])
    max_prem_lim = float(rules.get("max_qdii_premium", 0.03))
    one_way_cost = float(rules["buy_fee_rate"] + rules["slippage_rate"])
    n_codes = len(codes)

    g_cache = panel.setdefault("_gpu_cache", {})
    g_key = ("1a", str(dev), ma_win, int(start_idx), int(end_idx), rebalance_freq, int(phase_offset))
    gc = g_cache.get(g_key)
    if gc is None:
        week_end = c_data["week_end"]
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
        rebal_arr = np.array(rebal_ks, dtype=np.int64)
        lengths_np = np.diff(np.append(rebal_arr, n_days))
        rebal_ts_np = start_idx + rebal_arr

        trad_r = torch.tensor(panel["tradable_mask"][:, rebal_ts_np], dtype=torch.bool, device=dev)
        risky_ok_r = torch.tensor(c_data["risky_ok_mat"][:, rebal_ts_np], dtype=torch.bool, device=dev)
        bond_ok_r = torch.tensor(c_data["bond_ok_arr"][rebal_ts_np], dtype=torch.bool, device=dev)
        qdii_f = np.array(c_data["qdii_flags"], dtype=bool)[:, None]
        qdii_blk_r = torch.tensor(qdii_f & (c_data["prem"][:, rebal_ts_np] > max_prem_lim), dtype=torch.bool, device=dev)
        inv_vol_r = torch.tensor(1.0 / np.maximum(c_data["vol20"][:, rebal_ts_np], 1e-4), dtype=torch.float32, device=dev)
        oto_slice = torch.tensor(c_data["oto_rets"][:, start_idx:end_idx], dtype=torch.float32, device=dev)
        rebal_ts_t = torch.tensor(rebal_ts_np, dtype=torch.long, device=dev)
        rebal_ks_t = torch.tensor(rebal_arr, dtype=torch.long, device=dev)
        lengths_t = torch.tensor(lengths_np, dtype=torch.long, device=dev)
        ys, ye = precompute_year_bounds(c_data["years_arr"][start_idx:end_idx], dev)
        risky_t = torch.tensor(risky_idxs, dtype=torch.long, device=dev)
        harbor_py = [bond_idx if bool(x) else cash_idx for x in c_data["bond_ok_arr"][rebal_ts_np]]
        gc = (trad_r, risky_ok_r, harbor_py, qdii_blk_r, inv_vol_r, oto_slice, rebal_ts_t, rebal_ks_t, lengths_t, ys, ye, risky_t)
        g_cache[g_key] = gc

    trad_r, risky_ok_r, harbor_py, qdii_blk_r, inv_vol_r, oto_slice, rebal_ts_t, rebal_ks_t, lengths_t, ys, ye, risky_t = gc
    r_cnt = int(rebal_ts_t.numel())

    active_risky_mask = torch.zeros(n_codes, dtype=torch.bool, device=dev)
    active_risky_mask[risky_t] = True
    if use_dropout and dropout_count > 0 and rng is not None:
        pool = [i for i in risky_idxs if codes[i] != panel["cfg"]["harbor_bond_code"]]
        picked = rng.choice(pool, size=min(dropout_count, len(pool) - 3), replace=False)
        for pi in picked:
            active_risky_mask[int(pi)] = False

    valid_r = trad_r & active_risky_mask.unsqueeze(1)  # [N, R]
    scores_r = torch.nan_to_num(scores_b.index_select(2, rebal_ts_t).to(torch.float32), nan=0.0, posinf=0.0, neginf=0.0)
    sc_masked = torch.where(valid_r.unsqueeze(0), scores_r, torch.full_like(scores_r, -1e9))

    # One batched sort across all [U, N, R] rebalance dates
    sorted_idx = torch.argsort(sc_masked, dim=1, descending=True, stable=True)  # [U, N, R]
    pos_vals = torch.arange(1, n_codes + 1, dtype=torch.long, device=dev).view(1, n_codes, 1).expand(u, n_codes, r_cnt)
    rank_pos = torch.empty((u, n_codes, r_cnt), dtype=torch.long, device=dev)
    rank_pos.scatter_(1, sorted_idx, pos_vals)

    prev_w = torch.zeros((u, n_codes), dtype=torch.float32, device=dev)
    prev_w[:, cash_idx] = 1.0
    held = torch.zeros((u, n_codes), dtype=torch.bool, device=dev)
    w_period = torch.zeros((u, r_cnt, n_codes), dtype=torch.float32, device=dev)
    tx_r = torch.zeros((u, r_cnt), dtype=torch.float32, device=dev)
    to_r = torch.zeros((u, r_cnt), dtype=torch.float32, device=dev)
    hold_days = torch.zeros((u, n_codes), dtype=torch.float32, device=dev)
    lengths_f = lengths_t.to(torch.float32)
    slot_w = 1.0 / max(top_k, 1)

    for j in range(r_cnt):
        vj = valid_r[:, j].unsqueeze(0)
        kept = held & (rank_pos[:, :, j] <= buffer_rank) & vj
        slots_rem = (top_k - kept.sum(dim=1)).clamp(min=0)
        allow_entry = (~qdii_blk_r[:, j].unsqueeze(0)) | held
        cand_ok = (~kept) & vj & allow_entry
        s_idx_j = sorted_idx[:, :, j]
        cand_s = torch.gather(cand_ok, 1, s_idx_j)
        pick_s = cand_s & (torch.cumsum(cand_s.to(torch.long), dim=1) <= slots_rem.unsqueeze(1))
        pick_orig = torch.zeros_like(kept)
        pick_orig.scatter_(1, s_idx_j, pick_s)
        chosen = kept | pick_orig

        active = (chosen & risky_ok_r[:, j].unsqueeze(0)) if use_shield else chosen
        act_f = active.to(torch.float32)
        if weighting == "inv_vol":
            iv = act_f * inv_vol_r[:, j].unsqueeze(0)
            iv_sum = iv.sum(dim=1, keepdim=True).clamp(min=1e-9)
            risky_budget = act_f.sum(dim=1, keepdim=True) * slot_w
            new_w = iv / iv_sum * risky_budget
        else:
            new_w = act_f * slot_w

        rem = (1.0 - new_w.sum(dim=1)).clamp(min=0.0)
        harbor_col = harbor_py[j]
        new_w[:, harbor_col] = new_w[:, harbor_col] + rem

        held = active
        dw = (new_w - prev_w).abs().sum(dim=1)
        to_r[:, j] = dw * 0.5
        tx_r[:, j] = dw * one_way_cost
        w_period[:, j, :] = new_w
        hold_days = hold_days + (new_w > 0.10).to(torch.float32) * lengths_f[j]
        prev_w = new_w

    w_daily = torch.repeat_interleave(w_period, lengths_t, dim=1)  # [U, n_days, N]
    gross_rets = (w_daily * oto_slice.transpose(0, 1).unsqueeze(0)).sum(dim=2)  # [U, n_days]
    tx_daily = torch.zeros((u, n_days), dtype=torch.float32, device=dev)
    tx_daily.scatter_(1, rebal_ks_t.unsqueeze(0).expand(u, r_cnt), tx_r)
    nav_arr = torch.cumprod((1.0 + gross_rets - tx_daily).clamp(min=1e-4), dim=1)
    mean_to = to_r.sum(dim=1) / max(n_days, 1)
    dom = hold_days.index_select(1, risky_t).max(dim=1).values / max(n_days, 1)

    return fast_yearly_score_batch_tensor(
        nav_arr, ys, ye, mean_to, dom,
        dominance_limit=dominance_limit, to_limit=10.0, to_coef=0.10, dom_coef=6.0,
    )
