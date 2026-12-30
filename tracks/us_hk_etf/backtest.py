"""Track 5A (US/Overseas ETFs) T+0 rotation backtester with MA60 shield & VIX panic throttle."""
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


def _prepare_us_cache(panel: dict[str, Any]) -> dict[str, Any]:
    if "_cache" in panel:
        return panel["_cache"]
    ho = panel["hfq_open"].values.T.astype(np.float64)
    hc = panel["hfq_close"].values.T.astype(np.float64)
    n, t_len = hc.shape
    ret_oo = np.zeros((n, t_len))
    ret_oo[:, 1:] = ho[:, 1:] / np.maximum(ho[:, :-1], 1e-9) - 1.0
    ma60 = np.full((n, t_len), np.nan)
    vol20 = np.full((n, t_len), 0.15)
    slope20 = np.zeros((n, t_len))
    x = np.arange(20) - 9.5
    xx = float(np.sum(x * x))
    for i in range(n):
        sc = pd.Series(hc[i])
        ma60[i] = sc.rolling(60, min_periods=15).mean().values
        vol20[i] = (sc.pct_change().rolling(20, min_periods=5).std().fillna(0.01) * np.sqrt(252.0)).values
        log_p = np.log(np.maximum(hc[i], 1e-6))
        for t in range(19, t_len):
            y = log_p[t - 19 : t + 1]
            yc = y - y.mean()
            xy = float(np.sum(yc * x))
            yy = float(np.sum(yc * yc)) + 1e-9
            slope20[i, t] = (xy / xx) * ((xy * xy) / (xx * yy)) * 20.0
    years = np.array([int(d[:4]) for d in panel["dates"]], dtype=np.int32)
    iso_cal = pd.to_datetime(panel["dates"]).isocalendar()
    iso_weeks = (iso_cal.year.values.astype(np.int32) * 100 + iso_cal.week.values.astype(np.int32))
    tnx_arr = np.asarray(panel["tnx"], dtype=np.float64) if "tnx" in panel else np.full(t_len, np.nan)
    tnx_ma60 = pd.Series(tnx_arr).rolling(60, min_periods=15).mean().values if "tnx" in panel else np.full(t_len, np.nan)
    cache = {
        "ret_oo": ret_oo, "hc": hc, "ma60": ma60, "vol20": vol20, "slope20": slope20,
        "years": years, "iso_weeks": iso_weeks, "tnx": tnx_arr, "tnx_ma60": tnx_ma60,
    }
    panel["_cache"] = cache
    return cache


def compute_target_weights_5a(
    score_col: np.ndarray,
    panel: dict[str, Any],
    sig_t: int,
    held_set: set[int] | None = None,
    top_k: int = 2,
    buffer_rank: int = 3,
    weighting: str = "equal",
) -> tuple[np.ndarray, list[tuple[int, float, bool]], float]:
    """Single source of truth for Track 5A target weights (shared by backtest AND signal_generator)."""
    cfg = panel["cfg"]
    codes = panel["codes"]
    cache = _prepare_us_cache(panel)
    risky_idxs = [codes.index(c) for c in cfg["risky_codes"]]
    cash_idx = codes.index(cfg["harbor_cash_code"])
    vix = panel["vix"]
    vix_thr = float(cfg["rules"]["vix_panic_threshold"])
    hc, ma60, vol20 = cache["hc"], cache["ma60"], cache["vol20"]
    tnx, tnx_ma60 = cache["tnx"], cache["tnx_ma60"]
    rules = cfg.get("rules", {})
    use_rate_shield = bool(rules.get("bond_rate_shield", False))
    rate_spike_thr = float(rules.get("bond_rate_spike_bps", 0.25))
    duration_bond_codes = {"TLT", "IEF"}
    held = set(held_set) if held_set else set()

    def _is_shielded(idx_i: int) -> bool:
        if np.isfinite(ma60[idx_i, sig_t]) and hc[idx_i, sig_t] < ma60[idx_i, sig_t]:
            return True
        if use_rate_shield and codes[idx_i] in duration_bond_codes:
            if np.isfinite(tnx[sig_t]) and np.isfinite(tnx_ma60[sig_t]) and (tnx[sig_t] > tnx_ma60[sig_t] + rate_spike_thr):
                return True
        return False

    order = sorted(risky_idxs, key=lambda i: float(score_col[i]), reverse=True)
    rk_map = {idx: r for r, idx in enumerate(order, 1)}
    chosen = [i for i in sorted(held) if i in risky_idxs and rk_map.get(int(i), 99) <= buffer_rank][:top_k]
    for i in order:
        if len(chosen) >= top_k:
            break
        if i not in chosen:
            chosen.append(i)

    w_raw = np.ones(len(chosen)) if weighting == "equal" else 1.0 / np.maximum(np.array([vol20[i, sig_t] for i in chosen]), 0.05)
    w_raw = w_raw / max(float(w_raw.sum()), 1e-9)
    gross = 0.50 if vix[sig_t] > vix_thr else 1.0
    new_w = np.zeros(len(codes), dtype=np.float64)
    for idx_c, i in enumerate(chosen):
        if _is_shielded(i):
            new_w[cash_idx] += w_raw[idx_c] * gross
        else:
            new_w[i] += w_raw[idx_c] * gross
    new_w[cash_idx] += (1.0 - gross)

    ranked_info = [
        (i, float(score_col[i]), _is_shielded(i))
        for i in order
    ]
    return new_w, ranked_info, gross


def simulate_us_rotation(
    score_mat: np.ndarray,
    panel: dict[str, Any],
    start_idx: int,
    end_idx: int,
    top_k: int = 2,
    buffer_rank: int = 3,
    rebalance_freq: str = "weekly",
    weighting: str = "equal",
    record_trades: bool = False,
    label: str = "AlphaGPT专家团",
    fee_override: float | None = None,
    phase_offset: int = 0,
) -> dict[str, Any]:
    if rebalance_freq == "staggered_biweekly":
        s0 = simulate_us_rotation(
            score_mat, panel, start_idx, end_idx, top_k=top_k, buffer_rank=buffer_rank,
            rebalance_freq="biweekly", weighting=weighting, record_trades=record_trades,
            label=label, fee_override=fee_override, phase_offset=0,
        )
        s1 = simulate_us_rotation(
            score_mat, panel, start_idx, end_idx, top_k=top_k, buffer_rank=buffer_rank,
            rebalance_freq="biweekly", weighting=weighting, record_trades=record_trades,
            label=label, fee_override=fee_override, phase_offset=1,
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
        m = compute_metrics(nav_s, label=label, turnovers=to_s, dominance_ratio=dom, total_trades=len(trades), rf_annual=0.03)
        return {"nav": nav_s, "turnovers": to_s, "metrics": m, "trades": trades, "dominance_ratio": dom}

    cache = _prepare_us_cache(panel)
    cfg = panel["cfg"]
    rules = cfg["rules"]
    codes, names, dates = panel["codes"], panel["names"], panel["dates"]
    cash_idx = codes.index(cfg["harbor_cash_code"])
    vix = panel["vix"]
    vix_thr = float(rules["vix_panic_threshold"])
    ret_oo = cache["ret_oo"]
    raw_open = panel["raw_open"].values.T.astype(np.float64)
    cost = fee_override if fee_override is not None else float(rules["buy_fee_rate"]) + float(rules["slippage_rate"])
    init_cap = float(rules["initial_capital"])

    n, n_days = len(codes), end_idx - start_idx + 1
    nav = np.ones(n_days)
    tos = np.zeros(n_days)
    trades = []
    cur_w = np.zeros(n)
    hold_cnt = np.zeros(n)
    last_wk = -1
    wk_cnt = 0

    for k in range(1, n_days):
        t = start_idx + k
        sig_t = t - 1
        # Step A: EARN FIRST on PREVIOUS cur_w (held from open[t-1] to open[t]) + natural drift!
        cash_w = max(0.0, 1.0 - cur_w.sum())
        step_ret = float(np.dot(cur_w, ret_oo[:, t])) + cash_w * ret_oo[cash_idx, t]
        hold_cnt += cur_w
        wa = cur_w * (1.0 + ret_oo[:, t])
        ca = cash_w * (1.0 + ret_oo[cash_idx, t])
        tot_after = float(wa.sum() + ca)
        cur_w = wa / tot_after if tot_after > 1e-9 else cur_w

        # Step B: REBALANCE AT open[t] using sig_t = t - 1 close (precomputed iso_weeks!)
        dt_w = int(cache["iso_weeks"][t])
        is_new_week = (dt_w != last_wk)
        if is_new_week:
            last_wk = dt_w
            wk_cnt += 1
        if rebalance_freq == "daily" or k == 1:
            do_rebal = True
        elif rebalance_freq == "biweekly":
            do_rebal = is_new_week and ((wk_cnt + phase_offset) % 2 == 1)
        else:
            do_rebal = is_new_week
        day_fee, day_to = 0.0, 0.0

        if do_rebal:
            held_set = {int(i) for i in np.where(cur_w > 0.05)[0]}
            new_w, _, _ = compute_target_weights_5a(
                score_mat[:, sig_t], panel, sig_t, held_set=held_set,
                top_k=top_k, buffer_rank=buffer_rank, weighting=weighting,
            )
            diff = new_w - cur_w
            day_to = float(np.abs(diff).sum() * 0.5)
            day_fee = float(np.abs(diff).sum() * cost)
            if record_trades and day_to > 0.02:
                eq_now = nav[k - 1] * init_cap
                for i in range(n):
                    if abs(diff[i]) > 0.02:
                        sh = max(int(abs(diff[i]) * eq_now / max(raw_open[i, t], 1e-4)), 0)
                        trades.append({"signal_date": dates[sig_t], "exec_date": dates[t], "code": codes[i], "name": names[codes[i]], "side": "BUY" if diff[i] > 0 else "SELL", "exec_price": round(float(raw_open[i, t]), 2), "shares": sh, "fee": round(float(abs(diff[i]) * eq_now * cost), 2), "reason": "VIX恐慌减仓" if vix[sig_t] > vix_thr else "美股ETF轮动"})
            cur_w = new_w

        tos[k] = day_to
        # Step C: UPDATE NAV
        nav[k] = nav[k - 1] * max(1.0 + step_ret - day_fee, 0.05)

    nav_s = pd.Series(nav, index=dates[start_idx : end_idx + 1])
    to_s = pd.Series(tos, index=dates[start_idx : end_idx + 1])
    dom = float(hold_cnt.max() / max(hold_cnt.sum(), 1e-9))
    m = compute_metrics(nav_s, label=label, turnovers=to_s, dominance_ratio=dom, total_trades=len(trades), rf_annual=0.03)
    return {"nav": nav_s, "turnovers": to_s, "metrics": m, "trades": trades, "dominance_ratio": dom}


def batch_score_us_tensor(
    scores_b: torch.Tensor,
    panel: dict[str, Any],
    tr_s: int,
    tr_e: int,
    top_k: int = 2,
    buffer_rank: int = 3,
    rebalance_freq: str = "weekly",
    weighting: str = "equal",
) -> torch.Tensor:
    """Pure-PyTorch batched GPU US/Overseas ETF scorer ([U, N, T] -> [U], zero syncs!)."""
    u = scores_b.shape[0]
    dev = scores_b.device
    if u == 0:
        return torch.empty(0, device=dev, dtype=torch.float32)
    n_days = tr_e - tr_s + 1
    if n_days < 15:
        return torch.full((u,), -5.0, device=dev, dtype=torch.float32)

    cache = _prepare_us_cache(panel)
    cfg = panel["cfg"]
    rules = cfg["rules"]
    codes = panel["codes"]
    risky_idxs = [codes.index(c) for c in cfg["risky_codes"]]
    cash_idx = codes.index(cfg["harbor_cash_code"])
    vix_thr = float(rules["vix_panic_threshold"])
    use_rate_shield = bool(rules.get("bond_rate_shield", False))
    rate_spike_thr = float(rules.get("bond_rate_spike_bps", 0.25))
    cost = float(rules["buy_fee_rate"]) + float(rules["slippage_rate"])
    n = len(codes)

    g_cache = panel.setdefault("_gpu_cache", {})
    g_key = ("5a", str(dev), int(tr_s), int(tr_e), rebalance_freq, int(use_rate_shield))
    gc = g_cache.get(g_key)
    if gc is None:
        iso_weeks = cache["iso_weeks"]
        rebal_ks: list[int] = []
        last_wk = -1
        wk_cnt = 0
        for k in range(1, n_days):
            t = tr_s + k
            wk = int(iso_weeks[t])
            is_nw = (wk != last_wk)
            if is_nw:
                last_wk = wk
                wk_cnt += 1
            if k == 1 or rebalance_freq == "daily":
                do_r = True
            elif rebalance_freq == "biweekly":
                do_r = is_nw and (wk_cnt % 2 == 1)
            else:
                do_r = is_nw
            if do_r:
                rebal_ks.append(k)
        rebal_ends = rebal_ks[1:] + [n_days]
        lengths_np = np.array([e - s for s, e in zip(rebal_ks, rebal_ends)], dtype=np.int64)
        sig_ts_np = np.array([tr_s + k - 1 for k in rebal_ks], dtype=np.int64)

        hc_sub = cache["hc"][:, sig_ts_np]
        ma60_sub = cache["ma60"][:, sig_ts_np]
        ok_np = ~(np.isfinite(ma60_sub) & (hc_sub < ma60_sub))
        if use_rate_shield:
            tnx_sub = cache["tnx"][sig_ts_np]
            tnx_ma_sub = cache["tnx_ma60"][sig_ts_np]
            rate_spike = np.isfinite(tnx_sub) & np.isfinite(tnx_ma_sub) & (tnx_sub > tnx_ma_sub + rate_spike_thr)
            for idx_b, c in enumerate(codes):
                if c in {"TLT", "IEF"}:
                    ok_np[idx_b] = ok_np[idx_b] & (~rate_spike)
        ma60_ok_r = torch.tensor(ok_np, dtype=torch.bool, device=dev)
        inv_vol_r = torch.tensor(1.0 / np.maximum(cache["vol20"][:, sig_ts_np], 0.05), dtype=torch.float32, device=dev)
        vix_gross_py = [0.50 if float(panel["vix"][st]) > vix_thr else 1.0 for st in sig_ts_np]
        ret_oo_rest = torch.tensor(cache["ret_oo"][:, tr_s + 1 : tr_e + 1], dtype=torch.float32, device=dev)
        sig_ts_t = torch.tensor(sig_ts_np, dtype=torch.long, device=dev)
        rebal_ks_t = torch.tensor(rebal_ks, dtype=torch.long, device=dev)
        lengths_t = torch.tensor(lengths_np, dtype=torch.long, device=dev)
        ys, ye = precompute_year_bounds(cache["years"][tr_s : tr_e + 1], dev)
        risky_t = torch.tensor(risky_idxs, dtype=torch.long, device=dev)
        gc = (ma60_ok_r, inv_vol_r, vix_gross_py, ret_oo_rest, sig_ts_t, rebal_ks_t, lengths_t, ys, ye, risky_t)
        g_cache[g_key] = gc

    ma60_ok_r, inv_vol_r, vix_gross_py, ret_oo_rest, sig_ts_t, rebal_ks_t, lengths_t, ys, ye, risky_t = gc
    r_cnt = int(sig_ts_t.numel())
    lengths_f = lengths_t.to(torch.float32)

    risky_mask = torch.zeros(n, dtype=torch.bool, device=dev)
    risky_mask[risky_t] = True
    scores_r = torch.nan_to_num(scores_b.index_select(2, sig_ts_t).to(torch.float32), nan=0.0, posinf=0.0, neginf=0.0)
    sc_masked = torch.where(risky_mask.view(1, n, 1), scores_r, torch.full_like(scores_r, -1e9))

    sorted_idx = torch.argsort(sc_masked, dim=1, descending=True, stable=True)
    pos_vals = torch.arange(1, n + 1, dtype=torch.long, device=dev).view(1, n, 1).expand(u, n, r_cnt)
    rank_pos = torch.empty((u, n, r_cnt), dtype=torch.long, device=dev)
    rank_pos.scatter_(1, sorted_idx, pos_vals)

    prev_w = torch.zeros((u, n), dtype=torch.float32, device=dev)
    held = torch.zeros((u, n), dtype=torch.bool, device=dev)
    w_seg = torch.zeros((u, r_cnt, n), dtype=torch.float32, device=dev)
    fee_r = torch.zeros((u, r_cnt), dtype=torch.float32, device=dev)
    to_r = torch.zeros((u, r_cnt), dtype=torch.float32, device=dev)
    hold_cnt = torch.zeros((u, n), dtype=torch.float32, device=dev)

    for r in range(r_cnt):
        kept = held & (rank_pos[:, :, r] <= buffer_rank) & risky_mask.unsqueeze(0)
        slots_rem = (top_k - kept.sum(dim=1)).clamp(min=0)
        cand_ok = (~kept) & risky_mask.unsqueeze(0)
        s_idx_j = sorted_idx[:, :, r]
        cand_s = torch.gather(cand_ok, 1, s_idx_j)
        pick_s = cand_s & (torch.cumsum(cand_s.to(torch.long), dim=1) <= slots_rem.unsqueeze(1))
        pick_orig = torch.zeros_like(kept)
        pick_orig.scatter_(1, s_idx_j, pick_s)
        chosen = kept | pick_orig

        ch_f = chosen.to(torch.float32)
        if weighting == "inv_vol":
            w_raw = ch_f * inv_vol_r[:, r].unsqueeze(0)
        else:
            w_raw = ch_f
        w_norm = w_raw / w_raw.sum(dim=1, keepdim=True).clamp(min=1e-9)
        gross = vix_gross_py[r]
        ok_r = ma60_ok_r[:, r].unsqueeze(0).to(torch.float32)
        new_w = w_norm * gross * ok_r
        new_w[:, cash_idx] = (1.0 - new_w.sum(dim=1)).clamp(min=0.0)

        held = chosen & (new_w > 0.05) & risky_mask.unsqueeze(0)
        dw = (new_w - prev_w).abs().sum(dim=1)
        to_r[:, r] = dw * 0.5
        fee_r[:, r] = dw * cost
        w_seg[:, r, :] = new_w
        hold_cnt = hold_cnt + new_w * lengths_f[r]
        prev_w = new_w

    w_daily_rest = torch.repeat_interleave(w_seg, lengths_t, dim=1)  # [U, n_days-1, N]
    cash_daily = (1.0 - w_daily_rest.sum(dim=2)).clamp(min=0.0)
    step_ret = (w_daily_rest * ret_oo_rest.transpose(0, 1).unsqueeze(0)).sum(dim=2) + cash_daily * ret_oo_rest[cash_idx].unsqueeze(0)
    fee_daily = torch.zeros((u, n_days), dtype=torch.float32, device=dev)
    fee_daily.scatter_(1, rebal_ks_t.unsqueeze(0).expand(u, r_cnt), fee_r)
    nav_rest = torch.cumprod((1.0 + step_ret - fee_daily[:, 1:]).clamp(min=0.05), dim=1)
    nav_arr = torch.cat([torch.ones((u, 1), dtype=torch.float32, device=dev), nav_rest], dim=1)
    mean_to = to_r.sum(dim=1) / max(n_days, 1)
    dom = hold_cnt.max(dim=1).values / hold_cnt.sum(dim=1).clamp(min=1e-9)

    return fast_yearly_score_batch_tensor(
        nav_arr, ys, ye, mean_to, dom,
        dominance_limit=0.80, to_limit=10.0, to_coef=0.10, rf_annual=0.03,
    )


def _run_drift_bh(ret_oo: np.ndarray, init_w: np.ndarray, start_idx: int, end_idx: int) -> np.ndarray:
    n_days = end_idx - start_idx + 1
    nav = np.ones(n_days)
    w = init_w.copy()
    for k in range(1, n_days):
        t = start_idx + k
        r = ret_oo[:, t]
        nav[k] = nav[k - 1] * (1.0 + float(np.dot(w, r)))
        wa = w * (1.0 + r)
        ws = float(wa.sum())
        w = wa / ws if ws > 1e-9 else w
    return nav


def compute_baselines(panel: dict[str, Any], start_idx: int, end_idx: int) -> dict[str, Any]:
    cache = _prepare_us_cache(panel)
    codes, dates = panel["codes"], panel["dates"][start_idx : end_idx + 1]
    n = len(codes)
    spy_i, tlt_i, shy_i = codes.index("SPY"), codes.index("TLT"), codes.index("SHY")
    w_spy = np.zeros(n); w_spy[spy_i] = 1.0
    w_6040 = np.zeros(n); w_6040[spy_i] = 0.6; w_6040[tlt_i] = 0.4
    w_ew = np.full(n, 1.0 / n)
    w_shy = np.zeros(n); w_shy[shy_i] = 1.0
    spy_n = _run_drift_bh(cache["ret_oo"], w_spy, start_idx, end_idx)
    b6040_n = _run_drift_bh(cache["ret_oo"], w_6040, start_idx, end_idx)
    ew_n = _run_drift_bh(cache["ret_oo"], w_ew, start_idx, end_idx)
    shy_n = _run_drift_bh(cache["ret_oo"], w_shy, start_idx, end_idx)
    return {
        "spy": {"nav": pd.Series(spy_n, index=dates), "metrics": compute_metrics(pd.Series(spy_n, index=dates), "标普500一直拿着(SPY)", rf_annual=0.03)},
        "b6040": {"nav": pd.Series(b6040_n, index=dates), "metrics": compute_metrics(pd.Series(b6040_n, index=dates), "经典美股60/40", rf_annual=0.03)},
        "ew": {"nav": pd.Series(ew_n, index=dates), "metrics": compute_metrics(pd.Series(ew_n, index=dates), "海外7ETF等权", rf_annual=0.03)},
        "slope": simulate_us_rotation(cache["slope20"], panel, start_idx, end_idx, label="20日斜率R²Top2"),
        "shy": {"nav": pd.Series(shy_n, index=dates), "metrics": compute_metrics(pd.Series(shy_n, index=dates), "美元短债(SHY)", rf_annual=0.03)},
    }
