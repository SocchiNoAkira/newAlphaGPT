"""CN Sector ETF rotation backtester with broad-market regime switch (CSI300 MA60 + Breadth)."""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import torch

from core_platform.core_utils.causal import rolling_slope_r2
from core_platform.core_utils.metrics import (
    compute_metrics,
    fast_yearly_score_batch_tensor,
    precompute_year_bounds,
)


def _ma_np(arr: np.ndarray, window: int) -> np.ndarray:
    """Fast vectorized strictly causal rolling mean for numpy [N, T]."""
    return pd.DataFrame(arr.T).rolling(window=window, min_periods=1).mean().values.T


def _prepare_sector_cache(panel: dict[str, Any]) -> dict[str, Any]:
    if "_cached_sector" in panel:
        return panel["_cached_sector"]
    hfq_open = panel["hfq_open"].values.T.astype(np.float64)
    hfq_close = panel["hfq_close"].values.T.astype(np.float64)
    raw_open = panel["raw_open"].values.T.astype(np.float64)
    ma60 = _ma_np(hfq_close, 60)
    exposure_arr, breadth_arr = compute_market_exposure(panel)
    oto_rets = compute_open_to_open_rets(hfq_open)
    iso_weeks = [int(d.isocalendar()[0]) * 100 + int(d.isocalendar()[1]) for d in pd.to_datetime(panel["dates"])]
    week_end = np.array([True if t == len(iso_weeks) - 1 else (iso_weeks[t] != iso_weeks[t + 1]) for t in range(len(iso_weeks))], dtype=bool)
    years_arr = np.array([int(d[:4]) for d in panel["dates"]], dtype=np.int32)
    cached = {
        "hfq_open": hfq_open, "hfq_close": hfq_close, "ma60": ma60, "raw_open": raw_open,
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
    max_per_category: int | None = None,
    sector_ma60_shield: bool | None = None,
) -> tuple[np.ndarray, set[int], list[tuple[int, float]], float, float]:
    """Single source of truth for Track 1B target weights (shared by backtest AND signal_generator!)."""
    cfg = panel["cfg"]
    rules = cfg.get("rules", {})
    codes = panel["codes"]
    cats = panel.get("categories") or {}
    c_data = _prepare_sector_cache(panel)
    tradable = panel["tradable_mask"]
    s_idxs = [codes.index(c) for c in cfg["sector_codes"] if not dropout_indices or codes.index(c) not in dropout_indices]
    cash_idx = codes.index(cfg["harbor_cash_code"])
    exposure_arr, breadth_arr = c_data["exposure_arr"], c_data["breadth_arr"]
    hc, ma60 = c_data["hfq_close"], c_data["ma60"]
    held = set(held_set) if held_set else set()

    max_cat = int(rules.get("max_per_category", 0)) if max_per_category is None else int(max_per_category)
    use_ma60 = bool(rules.get("sector_ma60_shield", False)) if sector_ma60_shield is None else bool(sector_ma60_shield)

    cand = [(i, float(score_col[i])) for i in s_idxs if tradable[i, t] and np.isfinite(score_col[i])]
    cand.sort(key=lambda x: x[1], reverse=True)
    ranked = [x[0] for x in cand]
    rank_pos = {i: r + 1 for r, i in enumerate(ranked)}

    chosen: list[int] = []
    cat_cnt: dict[str, int] = {}

    def _can_pick(idx: int) -> bool:
        if max_cat <= 0 or not cats:
            return True
        cat = str(cats.get(codes[idx], ""))
        if not cat:
            return True
        return cat_cnt.get(cat, 0) < max_cat

    def _record_pick(idx: int) -> None:
        chosen.append(idx)
        if cats:
            cat = str(cats.get(codes[idx], ""))
            if cat:
                cat_cnt[cat] = cat_cnt.get(cat, 0) + 1

    kept = sorted([i for i in held if i in rank_pos and rank_pos[i] <= buffer_rank], key=lambda i: rank_pos[i])
    for i in kept:
        if len(chosen) >= top_k:
            break
        if _can_pick(i):
            _record_pick(i)
    for i in ranked:
        if len(chosen) >= top_k:
            break
        if i not in chosen and _can_pick(i):
            _record_pick(i)

    exp = float(exposure_arr[t]) if use_market_switch else 1.0
    new_w = np.zeros(len(codes), dtype=np.float64)
    active_held: set[int] = set()
    if chosen and exp > 0:
        per = exp / len(chosen)
        for i in chosen:
            below_ma60 = use_ma60 and np.isfinite(ma60[i, t]) and (hc[i, t] < ma60[i, t])
            if below_ma60:
                new_w[cash_idx] += per
            else:
                new_w[i] = per
                active_held.add(i)
    new_w[cash_idx] += max(0.0, 1.0 - new_w.sum())
    return new_w, active_held, cand, exp, float(breadth_arr[t])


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


def batch_score_1b_tensor(
    scores_b: torch.Tensor,
    panel: dict[str, Any],
    start_idx: int,
    end_idx: int,
    rebalance_freq: str = "weekly",
    use_dropout: bool = False,
    rng: np.random.Generator | None = None,
    phase_offset: int = 0,
    top_k: int | None = None,
    buffer_rank: int | None = None,
) -> torch.Tensor:
    """Pure-PyTorch batched GPU anti-cheating scorer for Track 1B ([U, N, T] -> [U], zero syncs!)."""
    if rebalance_freq == "staggered_biweekly":
        s0 = batch_score_1b_tensor(
            scores_b, panel, start_idx, end_idx, rebalance_freq="biweekly",
            use_dropout=use_dropout, rng=rng, phase_offset=0, top_k=top_k, buffer_rank=buffer_rank,
        )
        s1 = batch_score_1b_tensor(
            scores_b, panel, start_idx, end_idx, rebalance_freq="biweekly",
            use_dropout=False, rng=None, phase_offset=1, top_k=top_k, buffer_rank=buffer_rank,
        )
        return 0.5 * (s0 + s1)

    u = scores_b.shape[0]
    dev = scores_b.device
    if u == 0:
        return torch.empty(0, device=dev, dtype=torch.float32)
    n_days = end_idx - start_idx
    if n_days <= 0:
        return torch.full((u,), -5.0, device=dev, dtype=torch.float32)

    c_data = _prepare_sector_cache(panel)
    cfg = panel["cfg"]
    codes = panel["codes"]
    s_idxs = [codes.index(c) for c in cfg["sector_codes"]]
    cash_idx = codes.index(cfg["harbor_cash_code"])
    top_k = int(cfg["rules"]["top_k"]) if top_k is None else int(top_k)
    buffer_rank = int(cfg["rules"]["buffer_rank"]) if buffer_rank is None else int(buffer_rank)
    use_sw = bool(cfg["rules"]["use_market_switch"])
    use_ma60 = bool(cfg["rules"].get("sector_ma60_shield", False))
    max_cat = int(cfg["rules"].get("max_per_category", 0))
    one_way_cost = float(cfg["rules"]["buy_fee_rate"] + cfg["rules"]["slippage_rate"])
    dom_lim = float(cfg["training"]["dominance_limit"])
    n_codes = len(codes)

    g_cache = panel.setdefault("_gpu_cache", {})
    g_key = ("1b", str(dev), int(start_idx), int(end_idx), rebalance_freq, int(phase_offset), int(use_ma60), int(max_cat))
    gc = g_cache.get(g_key)
    if gc is None:
        week_end = c_data["week_end"]
        if rebalance_freq == "biweekly":
            rebal_ks = [0]
            wk_cnt = 0
            for k in range(1, n_days):
                if week_end[start_idx + k]:
                    wk_cnt += 1
                    if (wk_cnt + phase_offset) % 2 == 1:
                        rebal_ks.append(k)
        else:
            rebal_ks = [k for k in range(n_days) if k == 0 or week_end[start_idx + k]]
        rebal_arr = np.array(rebal_ks, dtype=np.int64)
        lengths_np = np.diff(np.append(rebal_arr, n_days))
        rebal_ts_np = start_idx + rebal_arr
        trad_r = torch.tensor(panel["tradable_mask"][:, rebal_ts_np], dtype=torch.bool, device=dev)
        hc_r = c_data["hfq_close"][:, rebal_ts_np]
        ma60_r = c_data["ma60"][:, rebal_ts_np]
        ma60_ok_r = torch.tensor(
            ~(use_ma60 & np.isfinite(ma60_r) & (hc_r < ma60_r)),
            dtype=torch.bool, device=dev,
        )
        cats_map = panel.get("categories") or {}
        uniq_cats = sorted({str(cats_map.get(c, "")) for c in codes if cats_map.get(c, "")})
        cat_to_id = {ct: idx for idx, ct in enumerate(uniq_cats)}
        cat_ids_np = np.array([cat_to_id.get(str(cats_map.get(c, "")), -1) for c in codes], dtype=np.int64)
        cat_ids_t = torch.tensor(cat_ids_np, dtype=torch.long, device=dev)
        n_cats = len(uniq_cats)
        exp_r = torch.tensor(
            c_data["exposure_arr"][rebal_ts_np] if use_sw else np.ones(len(rebal_ts_np)),
            dtype=torch.float32, device=dev,
        )
        oto_slice = torch.tensor(c_data["oto_rets"][:, start_idx:end_idx], dtype=torch.float32, device=dev)
        rebal_ts_t = torch.tensor(rebal_ts_np, dtype=torch.long, device=dev)
        rebal_ks_t = torch.tensor(rebal_arr, dtype=torch.long, device=dev)
        lengths_t = torch.tensor(lengths_np, dtype=torch.long, device=dev)
        ys, ye = precompute_year_bounds(c_data["years_arr"][start_idx:end_idx], dev)
        sec_t = torch.tensor(s_idxs, dtype=torch.long, device=dev)
        gc = (trad_r, ma60_ok_r, cat_ids_t, n_cats, exp_r, oto_slice, rebal_ts_t, rebal_ks_t, lengths_t, ys, ye, sec_t)
        g_cache[g_key] = gc

    trad_r, ma60_ok_r, cat_ids_t, n_cats, exp_r, oto_slice, rebal_ts_t, rebal_ks_t, lengths_t, ys, ye, sec_t = gc
    r_cnt = int(rebal_ts_t.numel())

    active_sec = torch.zeros(n_codes, dtype=torch.bool, device=dev)
    active_sec[sec_t] = True
    if use_dropout and rng is not None:
        picked = rng.choice(s_idxs, size=min(2, max(0, len(s_idxs) - top_k - 1)), replace=False)
        for pi in picked:
            active_sec[int(pi)] = False

    valid_r = trad_r & active_sec.unsqueeze(1)
    scores_r = torch.nan_to_num(scores_b.index_select(2, rebal_ts_t).to(torch.float32), nan=0.0, posinf=0.0, neginf=0.0)
    sc_masked = torch.where(valid_r.unsqueeze(0), scores_r, torch.full_like(scores_r, -1e9))

    sorted_idx = torch.argsort(sc_masked, dim=1, descending=True, stable=True)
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

    for j in range(r_cnt):
        vj = valid_r[:, j].unsqueeze(0)
        kept = held & (rank_pos[:, :, j] <= buffer_rank) & vj
        s_idx_j = sorted_idx[:, :, j]
        if max_cat > 0 and n_cats > 0:
            # Enforce max_per_category strictly in rank order across [U] formulas in parallel on GPU
            chosen = torch.zeros_like(kept)
            cat_cnt = torch.zeros((u, n_cats), dtype=torch.long, device=dev)
            tot_cnt = torch.zeros((u,), dtype=torch.long, device=dev)
            # First process kept (sorted by rank_pos via s_idx_j), then remaining ranked candidates
            for phase_kept in (True, False):
                for pos in range(n_codes):
                    idx_col = s_idx_j[:, pos]  # [U]
                    if phase_kept:
                        cand_now = kept.gather(1, idx_col.unsqueeze(1)).squeeze(1)
                    else:
                        cand_now = vj.expand(u, n_codes).gather(1, idx_col.unsqueeze(1)).squeeze(1) & (~chosen.gather(1, idx_col.unsqueeze(1)).squeeze(1))
                    cid = cat_ids_t[idx_col]  # [U]
                    has_cat = cid >= 0
                    safe_cid = cid.clamp(min=0)
                    cur_c = cat_cnt.gather(1, safe_cid.unsqueeze(1)).squeeze(1)
                    cat_ok = (~has_cat) | (cur_c < max_cat)
                    pick_now = cand_now & (tot_cnt < top_k) & cat_ok
                    chosen.scatter_(1, idx_col.unsqueeze(1), chosen.gather(1, idx_col.unsqueeze(1)) | pick_now.unsqueeze(1))
                    tot_cnt = tot_cnt + pick_now.to(torch.long)
                    inc_cat = (pick_now & has_cat).to(torch.long)
                    cat_cnt.scatter_add_(1, safe_cid.unsqueeze(1), inc_cat.unsqueeze(1))
        else:
            slots_rem = (top_k - kept.sum(dim=1)).clamp(min=0)
            cand_ok = (~kept) & vj
            cand_s = torch.gather(cand_ok, 1, s_idx_j)
            pick_s = cand_s & (torch.cumsum(cand_s.to(torch.long), dim=1) <= slots_rem.unsqueeze(1))
            pick_orig = torch.zeros_like(kept)
            pick_orig.scatter_(1, s_idx_j, pick_s)
            chosen = kept | pick_orig

        ch_f = chosen.to(torch.float32)
        ch_cnt = ch_f.sum(dim=1, keepdim=True).clamp(min=1.0)
        exp_j = exp_r[j]
        ok_ma = ma60_ok_r[:, j].unsqueeze(0).to(torch.float32)
        new_w = ch_f * (exp_j / ch_cnt) * ok_ma
        rem = (1.0 - new_w.sum(dim=1)).clamp(min=0.0)
        new_w[:, cash_idx] = new_w[:, cash_idx] + rem

        held = chosen & (exp_j > 0.0) & ma60_ok_r[:, j].unsqueeze(0)
        dw = (new_w - prev_w).abs().sum(dim=1)
        to_r[:, j] = dw * 0.5
        tx_r[:, j] = dw * one_way_cost
        w_period[:, j, :] = new_w
        hold_days = hold_days + (new_w > 0.10).to(torch.float32) * lengths_f[j]
        prev_w = new_w

    w_daily = torch.repeat_interleave(w_period, lengths_t, dim=1)
    gross_rets = (w_daily * oto_slice.transpose(0, 1).unsqueeze(0)).sum(dim=2)
    tx_daily = torch.zeros((u, n_days), dtype=torch.float32, device=dev)
    tx_daily.scatter_(1, rebal_ks_t.unsqueeze(0).expand(u, r_cnt), tx_r)
    nav_arr = torch.cumprod((1.0 + gross_rets - tx_daily).clamp(min=1e-4), dim=1)
    mean_to = to_r.sum(dim=1) / max(n_days, 1)
    dom = hold_days.index_select(1, sec_t).max(dim=1).values / max(n_days, 1)

    return fast_yearly_score_batch_tensor(
        nav_arr, ys, ye, mean_to, dom,
        dominance_limit=dom_lim, to_limit=12.0, to_coef=0.10, dom_coef=5.0,
    )
