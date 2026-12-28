"""Track 2 (Gold Macro) single-asset vol-targeted timing backtester & baselines."""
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


def _prepare_gold_cache(panel: dict[str, Any]) -> dict[str, np.ndarray]:
    if "_cache" in panel:
        return panel["_cache"]
    gc = panel["gold_hfq_close"]
    go_ = panel["gold_hfq_open"]
    cc = panel["cash_hfq_close"]
    t_len = len(gc)
    gold_ret = np.zeros(t_len, dtype=np.float64)
    gold_ret[1:] = go_[1:] / np.maximum(go_[:-1], 1e-9) - 1.0  # open-to-open holding return
    gold_cc_ret = np.zeros(t_len, dtype=np.float64)
    gold_cc_ret[1:] = gc[1:] / np.maximum(gc[:-1], 1e-9) - 1.0
    cash_ret = np.zeros(t_len, dtype=np.float64)
    cash_ret[1:] = cc[1:] / np.maximum(cc[:-1], 1e-9) - 1.0

    # Causal rolling 20D annual vol
    s_ret = pd.Series(gold_cc_ret)
    vol20 = (s_ret.rolling(20, min_periods=5).std().fillna(0.14) * np.sqrt(252.0)).values
    ma60 = pd.Series(gc).rolling(60, min_periods=10).mean().values
    # Lagged COMEX GC=F 1D return for overnight jump protection
    us_gc = panel["us_gc"]
    us_gc_ret = np.zeros(t_len, dtype=np.float64)
    valid = np.isfinite(us_gc[:-1]) & np.isfinite(us_gc[1:]) & (us_gc[:-1] > 0)
    us_gc_ret[1:] = np.where(valid, us_gc[1:] / np.maximum(us_gc[:-1], 1e-9) - 1.0, 0.0)
    years = np.array([int(d[:4]) for d in panel["dates"]], dtype=np.int32)
    cache = {
        "gold_ret": gold_ret,
        "cash_ret": cash_ret,
        "vol20": vol20,
        "ma60": ma60,
        "us_gc_ret": us_gc_ret,
        "years": years,
    }
    panel["_cache"] = cache
    return cache


def score_to_target_weights(
    score_1d: np.ndarray,
    vol20: np.ndarray,
    us_gc_ret: np.ndarray,
    target_vol: float = 0.20,
    jump_cap: float = 0.03,
    min_hold_days: int = 5,
    gc: np.ndarray | None = None,
    ma60: np.ndarray | None = None,
) -> np.ndarray:
    """Trend-anchored causal long-only gold weights [0..1] (avoids crushing bull exposure!)."""
    s = pd.Series(np.nan_to_num(score_1d, nan=0.0))
    # Slow 250D trailing z-score avoids whipsaw mean-reversion during secular bull trends
    mu = s.rolling(250, min_periods=40).mean().fillna(0.0).values
    sd = s.rolling(250, min_periods=40).std().fillna(1.0).values + 1e-6
    z = np.clip((s.values - mu) / sd, -4.0, 4.0)
    th = np.tanh(0.8 * z)

    if gc is not None and ma60 is not None:
        in_up = np.isfinite(ma60) & (gc >= ma60)
        raw_w = np.where(in_up, 0.65 + 0.35 * th, 0.15 + 0.30 * np.clip(th, -0.5, 1.0))
    else:
        raw_w = 0.50 + 0.50 * th

    bands = np.round(np.clip(raw_w, 0.0, 1.0) * 4.0) / 4.0
    vol_scale = np.clip(target_vol / np.maximum(vol20, 0.08), 0.60, 1.0)

    t_len = len(score_1d)
    w = np.zeros(t_len, dtype=np.float64)
    cur = 0.0
    last_chg = -999
    for t in range(t_len):
        desired = float(bands[t] * vol_scale[t])
        if us_gc_ret[t] > jump_cap and desired > cur:
            desired = min(desired, cur + 0.50)
        if t - last_chg >= min_hold_days and abs(desired - cur) >= 0.20:
            cur = desired
            last_chg = t
        w[t] = float(np.clip(cur, 0.0, 1.0))
    return w


def simulate_gold_timing(
    score_1d: np.ndarray,
    panel: dict[str, Any],
    start_idx: int,
    end_idx: int,
    fee_rate_override: float | None = None,
    min_hold_days: int = 1,
    record_trades: bool = False,
    label: str = "AlphaGPT专家团",
    direct_weights: np.ndarray | None = None,
) -> dict[str, Any]:
    cache = _prepare_gold_cache(panel)
    cfg = panel["cfg"]
    rules = cfg["rules"]
    dates = panel["dates"]
    cost_rate = (
        float(fee_rate_override)
        if fee_rate_override is not None
        else float(rules["buy_fee_rate"]) + float(rules["slippage_rate"])
    )

    if direct_weights is not None:
        tgt_w = np.clip(direct_weights, 0.0, 1.0)
    else:
        tgt_w = score_to_target_weights(
            score_1d, cache["vol20"], cache["us_gc_ret"],
            target_vol=float(rules["target_vol"]),
            jump_cap=float(rules["overnight_jump_cap"]),
            min_hold_days=min_hold_days,
            gc=panel["gold_hfq_close"],
            ma60=cache["ma60"],
        )

    gold_ret = cache["gold_ret"]
    cash_ret = cache["cash_ret"]
    go_raw = panel["gold_raw_open"]
    co_raw = panel["cash_raw_close"]
    init_cap = float(rules["initial_capital"])

    n_days = end_idx - start_idx + 1
    nav = np.ones(n_days, dtype=np.float64)
    tos = np.zeros(n_days, dtype=np.float64)
    trades: list[dict[str, Any]] = []
    cur_w = 0.0
    in_gold_days = 0

    for k in range(1, n_days):
        t = start_idx + k          # execution day (open)
        sig_t = t - 1              # strictly causal signal from t-1 close!
        # Step A: EARN FIRST using previous cur_w (held from open[t-1] to open[t]) + natural weight drift!
        step_ret = cur_w * gold_ret[t] + (1.0 - cur_w) * cash_ret[t]
        if cur_w > 0.05:
            in_gold_days += 1
        cur_w = float(np.clip(cur_w * (1.0 + gold_ret[t]) / max(1.0 + step_ret, 1e-9), 0.0, 1.0))
        # Step B: REBALANCE AT open[t] using sig_t = t - 1 close
        desired_w = float(tgt_w[sig_t])
        diff = desired_w - cur_w
        if abs(diff) < 0.05:
            # Tiny drift only — keep drifted weight without unnecessary rebalance fee
            desired_w = cur_w
            diff = 0.0
        fee_drag = abs(diff) * cost_rate
        tos[k] = abs(diff)
        if record_trades and abs(diff) >= 0.05:
            eq_now = nav[k - 1] * init_cap
            shares = int(abs(diff) * eq_now / max(go_raw[t], 1e-4) // 100) * 100
            trades.append({
                "signal_date": dates[sig_t],
                "exec_date": dates[t],
                "code": cfg["primary_code"],
                "name": "华安黄金ETF",
                "side": "BUY" if diff > 0 else "SELL",
                "exec_price": round(float(go_raw[t]), 4),
                "shares": max(shares, 0),
                "fee": round(float(fee_drag * eq_now), 2),
                "reason": f"黄金仓位 {cur_w:.0%}→{desired_w:.0%}",
            })
        cur_w = desired_w
        # Step C: UPDATE NAV
        nav[k] = nav[k - 1] * max(1.0 + step_ret - fee_drag, 0.01)

    nav_s = pd.Series(nav, index=dates[start_idx : end_idx + 1])
    to_s = pd.Series(tos, index=dates[start_idx : end_idx + 1])
    dom = float(in_gold_days / max(n_days - 1, 1))
    metrics = compute_metrics(nav_s, label=label, turnovers=to_s, dominance_ratio=dom, total_trades=len(trades))
    return {"nav": nav_s, "turnovers": to_s, "metrics": metrics, "trades": trades, "dominance_ratio": dom}


def batch_score_gold_tensor(
    scores_b: torch.Tensor,
    panel: dict[str, Any],
    start_idx: int,
    end_idx: int,
    min_hold_days: int = 5,
) -> torch.Tensor:
    """Pure-PyTorch batched GPU timing scorer for Track 2 ([U, 1, T] or [U, T] -> [U], zero syncs!)."""
    s_all = scores_b[:, 0, :] if scores_b.ndim == 3 else scores_b
    u = s_all.shape[0]
    dev = s_all.device
    if u == 0:
        return torch.empty(0, device=dev, dtype=torch.float32)
    n_days = end_idx - start_idx + 1
    if n_days < 10:
        return torch.full((u,), -5.0, device=dev, dtype=torch.float32)

    cache = _prepare_gold_cache(panel)
    rules = panel["cfg"]["rules"]
    cost_rate = float(rules["buy_fee_rate"]) + float(rules["slippage_rate"])
    target_vol = float(rules["target_vol"])
    jump_cap = float(rules["overnight_jump_cap"])
    step = max(1, int(min_hold_days))

    # Strictly causal prefix slice <= end_idx so future mutations > end_idx give 0.0 diff!
    s_pre = torch.nan_to_num(s_all[:, : end_idx + 1].to(torch.float32), nan=0.0, posinf=0.0, neginf=0.0)
    l_pre = s_pre.shape[1]
    win = 250
    pad_len = win - 1
    s_pad = torch.cat([torch.zeros((u, pad_len), dtype=torch.float32, device=dev), s_pre], dim=1)
    v_pad = torch.cat(
        [
            torch.zeros((1, pad_len), dtype=torch.float32, device=dev),
            torch.ones((1, l_pre), dtype=torch.float32, device=dev),
        ],
        dim=1,
    )
    s_wins = s_pad.unfold(-1, win, 1)  # [U, l_pre, 250]
    v_wins = v_pad.unfold(-1, win, 1)  # [1, l_pre, 250]
    v_cnt = v_wins.sum(dim=-1)         # [1, l_pre]
    mu = (s_wins * v_wins).sum(dim=-1) / v_cnt.clamp(min=1.0)
    var = (((s_wins - mu.unsqueeze(-1)) * v_wins) ** 2).sum(dim=-1) / (v_cnt - 1.0).clamp(min=1.0)
    sd = torch.sqrt(var.clamp(min=0.0)) + 1e-6
    z = torch.where(v_cnt >= 40.0, ((s_pre - mu) / sd).clamp(-4.0, 4.0), torch.zeros_like(s_pre))
    th = torch.tanh(0.8 * z)

    g_cache = panel.setdefault("_gpu_cache", {})
    g_key = ("2", str(dev), int(start_idx), int(end_idx), step)
    gc = g_cache.get(g_key)
    if gc is None:
        ma60 = cache["ma60"][: end_idx + 1]
        gc_p = panel["gold_hfq_close"][: end_idx + 1]
        in_up = torch.tensor(np.isfinite(ma60) & (gc_p >= ma60), dtype=torch.bool, device=dev).unsqueeze(0)
        vol_scale = torch.tensor(np.clip(target_vol / np.maximum(cache["vol20"][: end_idx + 1], 0.08), 0.60, 1.0), dtype=torch.float32, device=dev).unsqueeze(0)
        jump_ok = torch.tensor(cache["us_gc_ret"][: end_idx + 1] > jump_cap, dtype=torch.bool, device=dev)
        gr_np = cache["gold_ret"][start_idx : end_idx + 1]
        cr_np = cache["cash_ret"][start_idx : end_idx + 1]
        # Exact segment ticks across [1..n_days-1] stepped by min_hold_days
        tick_ks = list(range(1, n_days, step))
        ends_ks = tick_ks[1:] + [n_days]
        lengths_np = np.array([e - s for s, e in zip(tick_ks, ends_ks)], dtype=np.int64)
        # Precompute relative growth within each segment (1.0 at start of day k_r)
        seg_g = np.array([float(np.prod(1.0 + gr_np[s:e])) for s, e in zip(tick_ks, ends_ks)], dtype=np.float64)
        seg_c = np.array([float(np.prod(1.0 + cr_np[s:e])) for s, e in zip(tick_ks, ends_ks)], dtype=np.float64)
        gr_t = torch.tensor(gr_np, dtype=torch.float32, device=dev)
        cr_t = torch.tensor(cr_np, dtype=torch.float32, device=dev)
        tick_sig_ts = torch.tensor([start_idx + k - 1 for k in tick_ks], dtype=torch.long, device=dev)
        tick_exec_ts = torch.tensor([start_idx + k for k in tick_ks], dtype=torch.long, device=dev)
        tick_ks_t = torch.tensor(tick_ks, dtype=torch.long, device=dev)
        lengths_t = torch.tensor(lengths_np, dtype=torch.long, device=dev)
        seg_g_t = torch.tensor(seg_g, dtype=torch.float32, device=dev)
        seg_c_t = torch.tensor(seg_c, dtype=torch.float32, device=dev)
        ys, ye = precompute_year_bounds(cache["years"][start_idx : end_idx + 1], dev)
        jump_py = [bool(x) for x in (cache["us_gc_ret"][: end_idx + 1] > jump_cap)[[start_idx + k for k in tick_ks]]]
        gc = (in_up, vol_scale, jump_py, gr_t, cr_t, tick_sig_ts, tick_ks_t, lengths_t, seg_g_t, seg_c_t, ys, ye)
        g_cache[g_key] = gc

    in_up, vol_scale, jump_py, gr_t, cr_t, tick_sig_ts, tick_ks_t, lengths_t, seg_g_t, seg_c_t, ys, ye = gc
    raw_w = torch.where(in_up, 0.65 + 0.35 * th, 0.15 + 0.30 * th.clamp(-0.5, 1.0))
    desired_all = (torch.round(raw_w.clamp(0.0, 1.0) * 4.0) / 4.0) * vol_scale  # [U, l_pre]

    r_cnt = int(tick_ks_t.numel())
    cur_sig = torch.zeros(u, dtype=torch.float32, device=dev)
    cur_port = torch.zeros(u, dtype=torch.float32, device=dev)
    w_seg = torch.zeros((u, r_cnt), dtype=torch.float32, device=dev)
    fee_r = torch.zeros((u, r_cnt), dtype=torch.float32, device=dev)
    to_r = torch.zeros((u, r_cnt), dtype=torch.float32, device=dev)
    active_ticks = torch.zeros(u, dtype=torch.float32, device=dev)
    lengths_f = lengths_t.to(torch.float32)

    desired_ticks = desired_all.index_select(1, tick_sig_ts)  # [U, R]

    for r in range(r_cnt):
        des = desired_ticks[:, r]
        if jump_py[r]:
            des = torch.where(des > cur_sig, torch.minimum(des, cur_sig + 0.50), des)
        chg = (des - cur_sig).abs() >= 0.20
        cur_sig = torch.where(chg, des.clamp(0.0, 1.0), cur_sig)
        # Rebalance port weight only if drift >= 0.05 (matches simulate_gold_timing)
        diff = cur_sig - cur_port
        do_trade = diff.abs() >= 0.05
        d_abs = torch.where(do_trade, diff.abs(), torch.zeros_like(diff))
        cur_port = torch.where(do_trade, cur_sig, cur_port)
        w_seg[:, r] = cur_port
        to_r[:, r] = d_abs
        fee_r[:, r] = d_abs * cost_rate
        active_ticks = active_ticks + (cur_sig > 0.10).to(torch.float32) * lengths_f[r]
        # Natural weight drift across the segment
        sg = seg_g_t[r]
        sc = seg_c_t[r]
        cur_port = (cur_port * sg / (cur_port * sg + (1.0 - cur_port) * sc).clamp(min=1e-6)).clamp(0.0, 1.0)

    w_daily_rest = torch.repeat_interleave(w_seg, lengths_t, dim=1)  # [U, n_days - 1]
    step_ret = w_daily_rest * gr_t[1:].unsqueeze(0) + (1.0 - w_daily_rest) * cr_t[1:].unsqueeze(0)
    fee_daily = torch.zeros((u, n_days), dtype=torch.float32, device=dev)
    fee_daily.scatter_(1, tick_ks_t.unsqueeze(0).expand(u, r_cnt), fee_r)
    nav_rest = torch.cumprod((1.0 + step_ret - fee_daily[:, 1:]).clamp(min=0.01), dim=1)
    nav_arr = torch.cat([torch.ones((u, 1), dtype=torch.float32, device=dev), nav_rest], dim=1)
    mean_to = to_r.sum(dim=1) / max(n_days, 1)
    active_ratio = active_ticks / max(n_days - 1, 1)
    dom = torch.maximum(active_ratio, 1.0 - active_ratio)

    return fast_yearly_score_batch_tensor(
        nav_arr, ys, ye, mean_to, dom,
        dominance_limit=0.90, to_limit=18.0,
    )


def compute_zero_ai_shell_weights(panel: dict[str, Any], target_vol: float | None = None) -> np.ndarray:
    """Same-shell zero-AI baseline for Track 2: MA60 trend gate + identical vol targeting & jump cap."""
    cache = _prepare_gold_cache(panel)
    gc = panel["gold_hfq_close"]
    ma60 = cache["ma60"]
    vol20 = cache["vol20"]
    t_vol = float(target_vol) if target_vol is not None else float(panel["cfg"]["rules"]["target_vol"])
    in_up = np.isfinite(ma60) & (gc >= ma60)
    raw_w = np.where(in_up, 0.65, 0.15)
    vol_scale = np.clip(t_vol / np.maximum(vol20, 0.08), 0.60, 1.0)
    return np.clip(raw_w * vol_scale, 0.0, 1.0)


def compute_baselines(panel: dict[str, Any], start_idx: int, end_idx: int, ens_score: np.ndarray | None = None) -> dict[str, Any]:
    cache = _prepare_gold_cache(panel)
    t_len = len(panel["dates"])
    gc = panel["gold_hfq_close"]
    ma60 = cache["ma60"]
    dummy = np.zeros(t_len)
    out = {
        "zero_ai_shell": simulate_gold_timing(dummy, panel, start_idx, end_idx, direct_weights=compute_zero_ai_shell_weights(panel), label="零AI纯风控壳(MA60+波控)"),
        "buy_hold": simulate_gold_timing(dummy, panel, start_idx, end_idx, direct_weights=np.ones(t_len), label="黄金ETF一直拿着"),
        "ma60": simulate_gold_timing(dummy, panel, start_idx, end_idx, direct_weights=(gc >= np.nan_to_num(ma60, nan=0.0)).astype(float), label="黄金MA60简单择时"),
        "cash": simulate_gold_timing(dummy, panel, start_idx, end_idx, direct_weights=np.zeros(t_len), label="银华日利现金"),
    }
    if ens_score is not None:
        out["bank_gold"] = simulate_gold_timing(
            ens_score, panel, start_idx, end_idx,
            fee_rate_override=float(panel["cfg"]["rules"]["bank_gold_fee_rate"]),
            min_hold_days=5,
            label="银行积存金高点差(0.5%)",
        )
    return out
