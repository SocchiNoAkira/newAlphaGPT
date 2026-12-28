"""CN Sector ETF rotation backtester with broad-market regime switch (CSI300 MA60 + Breadth)."""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import torch

from core_platform.core_utils.causal import rolling_slope_r2
from core_platform.core_utils.metrics import compute_metrics, fast_yearly_score


def _ma_np(arr: np.ndarray, window: int) -> np.ndarray:
    """Fast vectorized strictly causal rolling mean for numpy [N, T]."""
    return pd.DataFrame(arr.T).rolling(window=window, min_periods=1).mean().values.T


def _prepare_sector_cache(panel: dict[str, Any]) -> dict[str, Any]:
    if "_cached_sector" in panel:
        return panel["_cached_sector"]
    hfq_open = panel["hfq_open"].values.T.astype(np.float64)
    raw_open = panel["raw_open"].values.T.astype(np.float64)
    exposure_arr, breadth_arr = compute_market_exposure(panel)
    oto_rets = compute_open_to_open_rets(hfq_open)
    iso_weeks = [int(d.isocalendar()[0]) * 100 + int(d.isocalendar()[1]) for d in pd.to_datetime(panel["dates"])]
    week_end = np.array([True if t == len(iso_weeks) - 1 else (iso_weeks[t] != iso_weeks[t + 1]) for t in range(len(iso_weeks))], dtype=bool)
    years_arr = np.array([int(d[:4]) for d in panel["dates"]], dtype=np.int32)
    cached = {
        "hfq_open": hfq_open, "raw_open": raw_open,
        "exposure_arr": exposure_arr, "breadth_arr": breadth_arr,
        "oto_rets": oto_rets, "week_end": week_end, "years_arr": years_arr,
    }
    panel["_cached_sector"] = cached
    return cached


def compute_open_to_open_rets(hfq_open: np.ndarray) -> np.ndarray:
    n, t_len = hfq_open.shape
    rets = np.zeros((n, t_len), dtype=np.float64)
    valid = (hfq_open[:, 1:-1] > 0) & (hfq_open[:, 2:] > 0) & np.isfinite(hfq_open[:, 1:-1]) & np.isfinite(hfq_open[:, 2:])
    diff = np.zeros((n, t_len - 2), dtype=np.float64)
    diff[valid] = (hfq_open[:, 2:][valid] - hfq_open[:, 1:-1][valid]) / hfq_open[:, 1:-1][valid]
    rets[:, :-2] = np.clip(diff, -0.25, 0.25)
    return rets


def compute_market_exposure(panel: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    """Broad-market regime switch: returns (exposure_arr [T], breadth_arr [T]).
      - CSI300 >= MA60 AND breadth >= 45% -> 100% exposure
      - Either condition holds            -> 50% exposure (half cash harbor)
      - Neither holds (broad bear market) -> 0% exposure (100% cash harbor)
    """
    codes = panel["codes"]
    hfq_close = panel["hfq_close"].values.T.astype(np.float64)
    tradable = panel["tradable_mask"]
    b_idx = codes.index(panel["cfg"]["benchmark_code"])
    s_idxs = [codes.index(c) for c in panel["cfg"]["sector_codes"]]

    ma60 = _ma_np(hfq_close, int(panel["cfg"]["rules"]["regime_ma_window"]))
    ma20 = _ma_np(hfq_close, int(panel["cfg"]["rules"]["breadth_ma_window"]))
    t_len = hfq_close.shape[1]
    exposure = np.ones(t_len, dtype=np.float64)
    breadth = np.full(t_len, 0.5, dtype=np.float64)
    for t in range(t_len):
        act = [i for i in s_idxs if tradable[i, t] and np.isfinite(ma20[i, t])]
        if act:
            above = sum(1 for i in act if hfq_close[i, t] >= ma20[i, t])
            breadth[t] = above / len(act)
        b_ok = bool(np.isfinite(ma60[b_idx, t]) and hfq_close[b_idx, t] >= ma60[b_idx, t])
        br_ok = breadth[t] >= 0.45
        if b_ok and br_ok:
            exposure[t] = 1.0
        elif b_ok or br_ok:
            exposure[t] = 0.5
        else:
            exposure[t] = 0.0
    return exposure, breadth


def compute_target_weights_1b(
    score_col: np.ndarray,
    panel: dict[str, Any],
    t: int,
    held_set: set[int] | None = None,
    top_k: int = 3,
    buffer_rank: int = 5,
    use_market_switch: bool = True,
    dropout_indices: set[int] | None = None,
) -> tuple[np.ndarray, set[int], list[tuple[int, float]], float, float]:
    """Single source of truth for Track 1B target weights (shared by backtest AND signal_generator!)."""
    cfg = panel["cfg"]
    codes = panel["codes"]
    c_data = _prepare_sector_cache(panel)
    tradable = panel["tradable_mask"]
    s_idxs = [codes.index(c) for c in cfg["sector_codes"] if not dropout_indices or codes.index(c) not in dropout_indices]
    cash_idx = codes.index(cfg["harbor_cash_code"])
    exposure_arr, breadth_arr = c_data["exposure_arr"], c_data["breadth_arr"]
    held = set(held_set) if held_set else set()

    cand = [(i, float(score_col[i])) for i in s_idxs if tradable[i, t] and np.isfinite(score_col[i])]
    cand.sort(key=lambda x: x[1], reverse=True)
    ranked = [x[0] for x in cand]
    rank_pos = {i: r + 1 for r, i in enumerate(ranked)}

    kept = sorted([i for i in held if i in rank_pos and rank_pos[i] <= buffer_rank], key=lambda i: rank_pos[i])
    chosen = kept[:top_k]
    for i in ranked:
        if len(chosen) >= top_k:
            break
        if i not in chosen:
            chosen.append(i)

    exp = float(exposure_arr[t]) if use_market_switch else 1.0
    new_w = np.zeros(len(codes), dtype=np.float64)
    if chosen and exp > 0:
        per = exp / len(chosen)
        for i in chosen:
            new_w[i] = per
    new_w[cash_idx] = max(0.0, 1.0 - new_w.sum())
    return new_w, (set(chosen) if exp > 0 else set()), cand, exp, float(breadth_arr[t])


def simulate_sector_rotation(
    score_mat: np.ndarray,
    panel: dict[str, Any],
    start_idx: int,
    end_idx: int,
    top_k: int = 3,
    buffer_rank: int = 5,
    rebalance_freq: str = "weekly",
    use_market_switch: bool = True,
    dropout_indices: set[int] | None = None,
    record_trades: bool = False,
    phase_offset: int = 0,
) -> dict[str, Any]:
    if rebalance_freq == "staggered_biweekly":
        s0 = simulate_sector_rotation(
            score_mat, panel, start_idx, end_idx, top_k=top_k, buffer_rank=buffer_rank,
            rebalance_freq="biweekly", use_market_switch=use_market_switch,
            dropout_indices=dropout_indices, record_trades=record_trades, phase_offset=0,
        )
        s1 = simulate_sector_rotation(
            score_mat, panel, start_idx, end_idx, top_k=top_k, buffer_rank=buffer_rank,
            rebalance_freq="biweekly", use_market_switch=use_market_switch,
            dropout_indices=dropout_indices, record_trades=record_trades, phase_offset=1,
        )
        r0 = s0["nav"].pct_change().fillna(s0["nav"].iloc[0] - 1.0).values
        r1 = s1["nav"].pct_change().fillna(s1["nav"].iloc[0] - 1.0).values
        r_comb = 0.5 * (r0 + r1)
        nav_comb = np.cumprod(1.0 + r_comb)
        nav_s = pd.Series(nav_comb, index=s0["nav"].index)
        to_s = 0.5 * (s0["turnover"] + s1["turnover"])
        dom = 0.5 * (s0["dominance_ratio"] + s1["dominance_ratio"])
        trades = sorted(
            [{**tr, "reason": f"{tr.get('reason', '')}[批A]"} for tr in s0["trades"]]
            + [{**tr, "reason": f"{tr.get('reason', '')}[批B]"} for tr in s1["trades"]],
            key=lambda x: (x["exec_date"], x["code"]),
        ) if record_trades else []
        m = compute_metrics(nav_s, label="AlphaGPT行业专家团", turnovers=to_s, dominance_ratio=dom, total_trades=len(trades))
        return {"nav": nav_s, "turnover": to_s, "metrics": m, "trades": trades, "dominance_ratio": dom}

    cfg = panel["cfg"]
    rules = cfg["rules"]
    codes = panel["codes"]
    names = panel["names"]
    dates = panel["dates"]
    c_data = _prepare_sector_cache(panel)
    raw_open = c_data["raw_open"]
    s_idxs = [codes.index(c) for c in cfg["sector_codes"]]
    cash_idx = codes.index(cfg["harbor_cash_code"])
    oto_rets = c_data["oto_rets"]
    week_end = c_data["week_end"]
    one_way_cost = float(rules["buy_fee_rate"] + rules["slippage_rate"])

    prev_w = np.zeros(len(codes), dtype=np.float64)
    prev_w[cash_idx] = 1.0
    held_set: set[int] = set()
    capital = float(rules.get("initial_capital", 100_000.0))

    nav_vals = [1.0]
    nav_dates = [dates[start_idx]]
    turnovers = []
    weights_hist = []
    trades: list[dict[str, Any]] = []
    week_cnt = 0

    for t in range(start_idx, end_idx):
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
            new_w, held_set, _, _, _ = compute_target_weights_1b(
                score_mat[:, t], panel, t, held_set=held_set, top_k=top_k,
                buffer_rank=buffer_rank, use_market_switch=use_market_switch,
                dropout_indices=dropout_indices,
            )
        else:
            new_w = prev_w.copy()

        dw_vec = new_w - prev_w
        to = float(np.abs(dw_vec).sum() / 2.0)
        cost = float(np.abs(dw_vec).sum() * one_way_cost)
        r_vec = np.nan_to_num(oto_rets[:, t], nan=0.0)
        net_r = float(np.dot(new_w, r_vec)) - cost

        if record_trades and to > 1e-4 and t + 1 < len(dates):
            for i in range(len(codes)):
                dw = dw_vec[i]
                if abs(dw) < 0.02:
                    continue
                px = float(raw_open[i, t + 1]) if np.isfinite(raw_open[i, t + 1]) and raw_open[i, t + 1] > 0 else 0.0
                if px <= 0:
                    continue
                sh = (int(abs(dw) * capital / px) // 100) * 100
                if sh <= 0:
                    continue
                trades.append({
                    "signal_date": dates[t], "exec_date": dates[t + 1],
                    "side": "BUY" if dw > 0 else "SELL",
                    "code": codes[i], "name": names[codes[i]],
                    "exec_price": round(px, 4), "shares": sh,
                    "gross_amount": round(sh * px, 2),
                    "fee": round(sh * px * one_way_cost, 2),
                    "target_weight": round(float(new_w[i]), 4),
                    "reason": "大盘开关避险" if (dw > 0 and i == cash_idx) else ("行业轮动买入" if dw > 0 else "行业轮动卖出"),
                })

        capital *= (1.0 + net_r)
        nav_vals.append(nav_vals[-1] * (1.0 + net_r))
        nav_dates.append(dates[min(t + 1, len(dates) - 1)])
        turnovers.append(to)
        weights_hist.append(new_w.copy())
        wa = new_w * (1.0 + r_vec)
        ws = float(wa.sum())
        prev_w = wa / ws if ws > 1e-9 else new_w

    nav_s = pd.Series(nav_vals[1:], index=nav_dates[1:])
    to_s = pd.Series(turnovers, index=nav_dates[1:])
    w_mat = np.vstack(weights_hist) if weights_hist else np.zeros((1, len(codes)))
    dom = float(np.max((w_mat[:, s_idxs] > 0.10).mean(axis=0))) if len(w_mat) else 0.0
    m = compute_metrics(nav_s, label="AlphaGPT行业专家团", turnovers=to_s, dominance_ratio=dom, total_trades=len(trades))
    return {"nav": nav_s, "turnover": to_s, "metrics": m, "trades": trades, "dominance_ratio": dom}


def compute_sector_baselines(panel: dict[str, Any], start_idx: int, end_idx: int) -> dict[str, dict[str, Any]]:
    codes = panel["codes"]
    dates = panel["dates"]
    hfq_open = panel["hfq_open"].values.T.astype(np.float64)
    hfq_close = panel["hfq_close"].values.T.astype(np.float64)
    tradable = panel["tradable_mask"]
    s_idxs = [codes.index(c) for c in panel["cfg"]["sector_codes"]]
    b_idx = codes.index(panel["cfg"]["benchmark_code"])
    c_idx = codes.index(panel["cfg"]["harbor_cash_code"])
    oto_rets = compute_open_to_open_rets(hfq_open)
    one_way_cost = float(panel["cfg"]["rules"]["buy_fee_rate"] + panel["cfg"]["rules"]["slippage_rate"])
    idx_dates = dates[start_idx + 1 : end_idx + 1] if end_idx < len(dates) else dates[start_idx + 1 :]
    n_steps = end_idx - start_idx

    def run_w(fn, label):
        nav = [1.0]; prev_w = np.zeros(len(codes)); tos = []
        for k in range(n_steps):
            t = start_idx + k
            w = fn(t)
            to = float(np.abs(w - prev_w).sum() / 2.0)
            r_vec = np.nan_to_num(oto_rets[:, t], nan=0.0)
            r = float(np.dot(w, r_vec)) - float(np.abs(w - prev_w).sum() * one_way_cost)
            nav.append(nav[-1] * (1.0 + r)); tos.append(to)
            wa = w * (1.0 + r_vec)
            ws = float(wa.sum())
            prev_w = wa / ws if ws > 1e-9 else w
        sn = pd.Series(nav[1:], index=idx_dates[: len(nav) - 1])
        return {"nav": sn, "metrics": compute_metrics(sn, label=label, turnovers=pd.Series(tos, index=idx_dates[: len(tos)]))}

    w_300 = np.zeros(len(codes)); w_300[b_idx] = 1.0
    b_300 = run_w(lambda t: w_300, "基线1:沪深300持有")

    # Equal-weight valid sectors on start day, then natural drift (zero artificial daily churn!)
    nav_eq = [1.0]
    w_eq_cur = np.zeros(len(codes))
    act0 = [i for i in s_idxs if tradable[i, start_idx]]
    for i in act0:
        w_eq_cur[i] = 1.0 / len(act0)
    for k in range(n_steps):
        t = start_idx + k
        r_vec = np.nan_to_num(oto_rets[:, t], nan=0.0)
        nav_eq.append(nav_eq[-1] * (1.0 + float(np.dot(w_eq_cur, r_vec))))
        wa = w_eq_cur * (1.0 + r_vec)
        ws = float(wa.sum())
        w_eq_cur = wa / ws if ws > 1e-9 else w_eq_cur
    sn_eq = pd.Series(nav_eq[1:], index=idx_dates[: len(nav_eq) - 1])
    b_eq = {"nav": sn_eq, "metrics": compute_metrics(sn_eq, label="基线2:全行业等权持有")}

    # Handcrafted 20D slope*R^2 Top-3 weekly
    ts20 = rolling_slope_r2(torch.tensor(np.nan_to_num(hfq_close, nan=1.0), dtype=torch.float32), window=20).numpy()
    b_hand = simulate_sector_rotation(ts20, panel, start_idx, end_idx, top_k=3, buffer_rank=5, rebalance_freq="weekly", use_market_switch=True)
    b_hand["metrics"].label = "基线3:手工斜率Top3+开关"

    # Market switch only on CSI300
    exp_arr, _ = compute_market_exposure(panel)
    def w_sw(t):
        w = np.zeros(len(codes))
        w[b_idx] = exp_arr[t]
        w[c_idx] = 1.0 - exp_arr[t]
        return w
    b_sw = run_w(w_sw, "基线4:沪深300+大盘开关")

    return {"csi300": b_300, "equal_sector": b_eq, "hand_slope": b_hand, "csi300_switch": b_sw}


def score_sector_formula(
    score_mat: np.ndarray,
    panel: dict[str, Any],
    start_idx: int,
    end_idx: int,
    rng: np.random.Generator | None = None,
    rebalance_freq: str = "weekly",
) -> float:
    """Ultra-fast pure-NumPy anti-cheating scorer for Track 1B RL inner loop."""
    c_data = _prepare_sector_cache(panel)
    codes = panel["codes"]
    s_idxs = [codes.index(c) for c in panel["cfg"]["sector_codes"]]
    cash_idx = codes.index(panel["cfg"]["harbor_cash_code"])
    exposure_arr = c_data["exposure_arr"]
    oto_rets = c_data["oto_rets"]
    week_end = c_data["week_end"]
    years_arr = c_data["years_arr"][start_idx:end_idx]
    tradable = panel["tradable_mask"]

    drop_set: set[int] = set()
    if rng is not None:
        picked = rng.choice(s_idxs, size=2, replace=False)
        drop_set = set(int(x) for x in picked)
    active_sectors = [i for i in s_idxs if i not in drop_set]
    top_k = int(panel["cfg"]["rules"]["top_k"])
    buffer_rank = int(panel["cfg"]["rules"]["buffer_rank"])
    use_sw = bool(panel["cfg"]["rules"]["use_market_switch"])
    one_way_cost = float(panel["cfg"]["rules"]["buy_fee_rate"] + panel["cfg"]["rules"]["slippage_rate"])
    n_codes = len(codes)
    n_days = end_idx - start_idx

    prev_w = np.zeros(n_codes, dtype=np.float64)
    prev_w[cash_idx] = 1.0
    held: set[int] = set()
    nav_arr = np.empty(n_days, dtype=np.float64)
    tos = np.empty(n_days, dtype=np.float64)
    hold_days = np.zeros(n_codes, dtype=np.int32)
    cur_nav = 1.0
    wk_cnt = 0

    for k in range(n_days):
        t = start_idx + k
        do_rebal = (k == 0)
        if not do_rebal and week_end[t]:
            if rebalance_freq in ("biweekly", "staggered_biweekly"):
                wk_cnt += 1
                do_rebal = (wk_cnt % 2 == 1)
            else:
                do_rebal = True
        if do_rebal:
            pairs = [(float(score_mat[i, t]), i) for i in active_sectors if tradable[i, t]]
            pairs.sort(reverse=True)
            rank_pos = {i: r + 1 for r, (_, i) in enumerate(pairs)}
            kept = [i for i in held if i in rank_pos and rank_pos[i] <= buffer_rank]
            chosen = kept[:top_k]
            for _, i in pairs:
                if len(chosen) >= top_k:
                    break
                if i not in chosen:
                    chosen.append(i)
            exp = float(exposure_arr[t]) if use_sw else 1.0
            new_w = np.zeros(n_codes, dtype=np.float64)
            if chosen and exp > 0:
                per = exp / len(chosen)
                for i in chosen:
                    new_w[i] = per
            new_w[cash_idx] = max(0.0, 1.0 - new_w.sum())
            held = set(chosen) if exp > 0 else set()
        else:
            new_w = prev_w

        dw_abs = float(np.abs(new_w - prev_w).sum())
        tos[k] = dw_abs * 0.5
        cur_nav *= (1.0 + float(np.dot(new_w, oto_rets[:, t])) - dw_abs * one_way_cost)
        nav_arr[k] = cur_nav
        hold_days += (new_w > 0.10)
        prev_w = new_w

    dom = float(np.max(hold_days[s_idxs]) / max(n_days, 1))
    return fast_yearly_score(nav_arr, years_arr, tos, dominance_ratio=dom, dominance_limit=float(panel["cfg"]["training"]["dominance_limit"]), to_limit=12.0, to_coef=0.10, dom_coef=5.0)
