"""Track 5B (All-Weather 5-ETF) exact box-simplex projection, risk parity & fenced AI tilt backtester."""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd
import torch

from core_platform.core_utils.metrics import compute_metrics


def project_box_simplex(w: np.ndarray, w_min: np.ndarray, w_max: np.ndarray) -> np.ndarray:
    """Fast Euclidean projection onto {x : sum(x) == 1, w_min <= x <= w_max} via 20-iter bisection."""
    lo = float(np.min(w - w_max)) - 1.0
    hi = float(np.max(w - w_min)) + 1.0
    for _ in range(20):
        mid = 0.5 * (lo + hi)
        proj = np.clip(w - mid, w_min, w_max)
        if float(proj.sum()) > 1.0:
            lo = mid
        else:
            hi = mid
    res = np.clip(w - 0.5 * (lo + hi), w_min, w_max)
    # Exact polish keeping strict box bounds
    for _ in range(3):
        diff = 1.0 - float(res.sum())
        if abs(diff) <= 1e-8:
            break
        slack = (w_max - res) if diff > 0 else (res - w_min)
        ssum = float(slack.sum())
        if ssum <= 0:
            break
        res = np.clip(res + diff * (slack / ssum), w_min, w_max)
    return res


def project_box_simplex_batch_np(w_mat: np.ndarray, w_min: np.ndarray, w_max: np.ndarray) -> np.ndarray:
    """Vectorized Euclidean box-simplex projection over [L, N] (100% parity with project_box_simplex)."""
    lo = np.min(w_mat - w_max[None, :], axis=1, keepdims=True) - 1.0
    hi = np.max(w_mat - w_min[None, :], axis=1, keepdims=True) + 1.0
    for _ in range(20):
        mid = 0.5 * (lo + hi)
        proj = np.clip(w_mat - mid, w_min[None, :], w_max[None, :])
        over = np.sum(proj, axis=1, keepdims=True) > 1.0
        lo = np.where(over, mid, lo)
        hi = np.where(over, hi, mid)
    res = np.clip(w_mat - 0.5 * (lo + hi), w_min[None, :], w_max[None, :])
    for _ in range(3):
        diff = 1.0 - np.sum(res, axis=1, keepdims=True)
        need = np.abs(diff) > 1e-8
        if not np.any(need):
            break
        slack = np.where(diff > 0.0, w_max[None, :] - res, res - w_min[None, :])
        ssum = np.maximum(np.sum(slack, axis=1, keepdims=True), 1e-12)
        upd = np.clip(res + diff * (slack / ssum), w_min[None, :], w_max[None, :])
        res = np.where(need & (np.sum(slack, axis=1, keepdims=True) > 0.0), upd, res)
    return res


def project_box_simplex_batch_tensor(
    w: torch.Tensor,
    w_min: torch.Tensor,
    w_max: torch.Tensor,
) -> torch.Tensor:
    """Loop-free batched GPU Euclidean box-simplex projection over [..., N]."""
    lo = (w - w_max).min(dim=-1, keepdim=True).values - 1.0
    hi = (w - w_min).max(dim=-1, keepdim=True).values + 1.0
    for _ in range(20):
        mid = 0.5 * (lo + hi)
        proj = torch.clamp(w - mid, min=w_min, max=w_max)
        over = proj.sum(dim=-1, keepdim=True) > 1.0
        lo = torch.where(over, mid, lo)
        hi = torch.where(over, hi, mid)
    res = torch.clamp(w - 0.5 * (lo + hi), min=w_min, max=w_max)
    for _ in range(3):
        diff = 1.0 - res.sum(dim=-1, keepdim=True)
        slack = torch.where(diff > 0.0, w_max - res, res - w_min)
        ssum = slack.sum(dim=-1, keepdim=True)
        upd = torch.clamp(res + diff * (slack / ssum.clamp(min=1e-12)), min=w_min, max=w_max)
        res = torch.where((diff.abs() > 1e-8) & (ssum > 0.0), upd, res)
    return res


def _prepare_aw_cache(panel: dict[str, Any]) -> dict[str, Any]:
    if "_cache" in panel:
        return panel["_cache"]
    ho = panel["hfq_open"].values.T.astype(np.float64)
    hc = panel["hfq_close"].values.T.astype(np.float64)
    n, t_len = hc.shape
    ret_oo = np.zeros((n, t_len))
    ret_oo[:, 1:] = ho[:, 1:] / np.maximum(ho[:, :-1], 1e-9) - 1.0
    ret_oo = np.nan_to_num(ret_oo, nan=0.0, posinf=0.0, neginf=0.0)
    ret_cc = np.zeros((n, t_len))
    ret_cc[:, 1:] = hc[:, 1:] / np.maximum(hc[:, :-1], 1e-9) - 1.0
    ret_cc = np.nan_to_num(ret_cc, nan=0.0, posinf=0.0, neginf=0.0)
    w_min, w_max = panel["w_min"], panel["w_max"]
    cash_idx = panel["codes"].index(panel["cfg"]["cash_code"])

    # Precompute 60D inverse-volatility Risk Parity baseline weights
    vol60 = np.full((n, t_len), 0.10)
    for i in range(n):
        vol60[i] = (pd.Series(ret_cc[i]).rolling(60, min_periods=15).std().fillna(0.05) * np.sqrt(252.0)).values
    rp_w = np.zeros((n, t_len), dtype=np.float64)
    risky = [i for i in range(n) if i != cash_idx]
    for t in range(t_len):
        inv = 1.0 / np.maximum(vol60[risky, t], 0.02)
        base = np.zeros(n)
        base[risky] = 0.90 * (inv / inv.sum())
        base[cash_idx] = 0.10
        rp_w[:, t] = project_box_simplex(base, w_min, w_max)
    years = np.array([int(d[:4]) for d in panel["dates"]], dtype=np.int32)
    cache = {"ret_oo": ret_oo, "rp_w": rp_w, "years": years}
    panel["_cache"] = cache
    return cache


def compute_fenced_target(
    score_vec: np.ndarray,
    rp_vec: np.ndarray,
    w_min: np.ndarray,
    w_max: np.ndarray,
    lam: float = 0.40,
    qdii_idx: int = 1,
    qdii_prem: float = 0.0,
    max_prem: float = 0.03,
) -> np.ndarray:
    sd = float(np.std(score_vec))
    z = (score_vec - float(np.mean(score_vec))) / (sd + 1e-6) if sd > 1e-6 else np.zeros_like(score_vec)
    tilt = np.tanh(z)
    raw_tgt = rp_vec * (1.0 + lam * tilt)
    w_max_eff = w_max.copy()
    if qdii_prem > max_prem:
        w_max_eff[qdii_idx] = w_min[qdii_idx]
        raw_tgt[qdii_idx] = w_min[qdii_idx]
    return project_box_simplex(raw_tgt, w_min, w_max_eff)


def simulate_all_weather(
    score_mat: np.ndarray,
    panel: dict[str, Any],
    start_idx: int,
    end_idx: int,
    lam: float = 0.40,
    record_trades: bool = False,
    label: str = "AlphaGPT全天候微调",
    fee_override: float | None = None,
) -> dict[str, Any]:
    cache = _prepare_aw_cache(panel)
    cfg = panel["cfg"]
    rules = cfg["rules"]
    codes, names, dates = panel["codes"], panel["names"], panel["dates"]
    w_min, w_max = panel["w_min"], panel["w_max"]
    qdii_idx = codes.index(cfg["qdii_code"])
    prem_mat = panel["premium_rate"].values.T.astype(np.float64)
    rp_w, ret_oo = cache["rp_w"], cache["ret_oo"]
    raw_open = panel["raw_open"].values.T.astype(np.float64)
    cost = fee_override if fee_override is not None else float(rules["buy_fee_rate"]) + float(rules["slippage_rate"])
    rebal_p = int(rules["rebalance_period_days"])
    drift_thr = float(rules["drift_threshold"])
    max_prem = float(rules["max_qdii_premium"])
    init_cap = float(rules["initial_capital"])

    n, n_days = len(codes), end_idx - start_idx + 1
    nav = np.ones(n_days)
    tos = np.zeros(n_days)
    trades = []
    cur_w = rp_w[:, start_idx].copy()
    days_since = rebal_p
    hold_cnt = np.zeros(n)

    # Precompute ALL daily fenced target weights in ONE vectorized box-simplex projection!
    sig_slice = score_mat[:, start_idx:end_idx].T.astype(np.float64)  # [n_days-1, N]
    rp_slice = rp_w[:, start_idx:end_idx].T
    sc_std = np.std(sig_slice, axis=1, keepdims=True)
    sc_mean = np.mean(sig_slice, axis=1, keepdims=True)
    z_all = np.where(sc_std > 1e-6, (sig_slice - sc_mean) / (sc_std + 1e-6), 0.0)
    raw_tgts = rp_slice * (1.0 + lam * np.tanh(z_all))
    w_min_mat = np.broadcast_to(w_min[None, :], raw_tgts.shape).copy()
    w_max_mat = np.broadcast_to(w_max[None, :], raw_tgts.shape).copy()
    prem_flag = prem_mat[qdii_idx, start_idx:end_idx] > max_prem
    if np.any(prem_flag):
        w_max_mat[prem_flag, qdii_idx] = w_min[qdii_idx]
        raw_tgts[prem_flag, qdii_idx] = w_min[qdii_idx]
    # Fast vectorized projection sharing per-row upper bounds
    lo = np.min(raw_tgts - w_max_mat, axis=1, keepdims=True) - 1.0
    hi = np.max(raw_tgts - w_min_mat, axis=1, keepdims=True) + 1.0
    for _ in range(20):
        mid = 0.5 * (lo + hi)
        proj = np.clip(raw_tgts - mid, w_min_mat, w_max_mat)
        over = np.sum(proj, axis=1, keepdims=True) > 1.0
        lo = np.where(over, mid, lo)
        hi = np.where(over, hi, mid)
    tgt_all = np.clip(raw_tgts - 0.5 * (lo + hi), w_min_mat, w_max_mat)
    for _ in range(3):
        diff_s = 1.0 - np.sum(tgt_all, axis=1, keepdims=True)
        slack = np.where(diff_s > 0.0, w_max_mat - tgt_all, tgt_all - w_min_mat)
        ssum = np.sum(slack, axis=1, keepdims=True)
        upd = np.clip(tgt_all + diff_s * (slack / np.maximum(ssum, 1e-12)), w_min_mat, w_max_mat)
        tgt_all = np.where((np.abs(diff_s) > 1e-8) & (ssum > 0.0), upd, tgt_all)

    for k in range(1, n_days):
        t = start_idx + k
        sig_t = t - 1
        # Step A: EARN FIRST on PREVIOUS cur_w (held from open[t-1] to open[t]) and drift naturally!
        port_r = float(np.dot(cur_w, ret_oo[:, t]))
        hold_cnt += cur_w
        w_after = cur_w * (1.0 + ret_oo[:, t])
        cur_w = w_after / max(float(w_after.sum()), 1e-9)

        # Step B: Check monthly or ±5% drift EVERY trading day (eliminates k%5 start-phase MaxDD artifact!)
        day_fee, day_to = 0.0, 0.0
        tgt_w = tgt_all[k - 1]
        max_drift = float(np.max(np.abs(cur_w - tgt_w)))
        if days_since >= rebal_p or max_drift >= drift_thr or k == 1:
            diff = tgt_w - cur_w
            day_to = float(np.abs(diff).sum() * 0.5)
            day_fee = float(np.abs(diff).sum() * cost)
            if record_trades and day_to > 0.01:
                eq_now = nav[k - 1] * init_cap
                for i in range(n):
                    if abs(diff[i]) > 0.01:
                        sh = max((int(abs(diff[i]) * eq_now / max(raw_open[i, t], 1e-4)) // 100) * 100, 0)
                        trades.append({"signal_date": dates[sig_t], "exec_date": dates[t], "code": codes[i], "name": names[codes[i]], "side": "BUY" if diff[i] > 0 else "SELL", "exec_price": round(float(raw_open[i, t]), 4), "shares": sh, "fee": round(float(abs(diff[i]) * eq_now * cost), 2), "reason": "±5%阈值触发再平衡" if days_since < rebal_p else "月频全天候再平衡"})
            cur_w = tgt_w
            days_since = 0
        else:
            days_since += 1

        tos[k] = day_to
        # Step C: UPDATE NAV
        nav[k] = nav[k - 1] * max(1.0 + port_r - day_fee, 0.05)

    nav_s = pd.Series(nav, index=dates[start_idx : end_idx + 1])
    to_s = pd.Series(tos, index=dates[start_idx : end_idx + 1])
    dom = float(hold_cnt.max() / max(hold_cnt.sum(), 1e-9))
    m = compute_metrics(nav_s, label=label, turnovers=to_s, dominance_ratio=dom, total_trades=len(trades))
    return {"nav": nav_s, "turnovers": to_s, "metrics": m, "trades": trades, "dominance_ratio": dom}


def batch_score_aw_tensor(
    scores_b: torch.Tensor,
    panel: dict[str, Any],
    tr_s: int,
    tr_e: int,
) -> torch.Tensor:
    """Pure-PyTorch batched GPU All-Weather scorer ([U, N, T] -> [U], zero syncs!)."""
    u = scores_b.shape[0]
    dev = scores_b.device
    if u == 0:
        return torch.empty(0, device=dev, dtype=torch.float32)
    n_days = tr_e - tr_s + 1
    if n_days < 15:
        return torch.full((u,), -5.0, device=dev, dtype=torch.float32)

    cache = _prepare_aw_cache(panel)
    cfg = panel["cfg"]
    rules = cfg["rules"]
    w_min_np, w_max_np = panel["w_min"], panel["w_max"]
    qdii_idx = panel["codes"].index(cfg["qdii_code"])
    prem_mat = panel["premium_rate"].values.T.astype(np.float64)
    cost = float(rules["buy_fee_rate"]) + float(rules["slippage_rate"])
    rebal_p = int(rules["rebalance_period_days"])
    drift_thr = float(rules["drift_threshold"])
    max_prem = float(rules["max_qdii_premium"])
    lam = float(rules["lambda_tilt"])
    n = len(panel["codes"])

    g_cache = panel.setdefault("_gpu_cache", {})
    g_key = ("5b", str(dev), int(tr_s), int(tr_e))
    gc = g_cache.get(g_key)
    if gc is None:
        check_ks = [k for k in range(1, n_days) if k == 1 or (tr_s + k) % 5 == 0]
        check_ends = check_ks[1:] + [n_days]
        sig_ts_np = np.array([tr_s + k - 1 for k in check_ks], dtype=np.int64)
        lengths_np = np.array([e - s for s, e in zip(check_ks, check_ends)], dtype=np.int64)

        ret_sub = cache["ret_oo"][:, tr_s : tr_e + 1].copy()
        ret_sub[:, 0] = 0.0
        g_cum_np = np.cumprod(np.maximum(1.0 + ret_sub, 1e-3), axis=1).T  # [n_days, N]
        seg_g_np = np.stack([g_cum_np[e - 1] / np.maximum(g_cum_np[s - 1], 1e-6) for s, e in zip(check_ks, check_ends)], axis=0)
        rel_g_np = np.ones((n_days, n), dtype=np.float64)
        for s, e in zip(check_ks, check_ends):
            rel_g_np[s:e] = g_cum_np[s:e] / np.maximum(g_cum_np[s - 1], 1e-6)

        rp_r_np = cache["rp_w"][:, sig_ts_np].T  # [R, N]
        w_min_mat_np = np.broadcast_to(w_min_np[None, :], rp_r_np.shape).copy()
        w_max_mat_np = np.broadcast_to(w_max_np[None, :], rp_r_np.shape).copy()
        prem_flag = prem_mat[qdii_idx, sig_ts_np] > max_prem
        w_max_mat_np[prem_flag, qdii_idx] = w_min_np[qdii_idx]

        rp_r_t = torch.tensor(rp_r_np, dtype=torch.float32, device=dev)
        w_min_t = torch.tensor(w_min_mat_np, dtype=torch.float32, device=dev).unsqueeze(0)  # [1, R, N]
        w_max_t = torch.tensor(w_max_mat_np, dtype=torch.float32, device=dev).unsqueeze(0)
        prem_mask_t = torch.tensor(prem_flag, dtype=torch.bool, device=dev)
        has_prem = bool(prem_flag.any())
        init_w_t = torch.tensor(cache["rp_w"][:, tr_s], dtype=torch.float32, device=dev)
        sig_ts_t = torch.tensor(sig_ts_np, dtype=torch.long, device=dev)
        lengths_t = torch.tensor(lengths_np, dtype=torch.long, device=dev)
        seg_g_t = torch.tensor(seg_g_np, dtype=torch.float32, device=dev)
        rel_g_t = torch.tensor(rel_g_np, dtype=torch.float32, device=dev)
        gc = (rp_r_t, w_min_t, w_max_t, prem_mask_t, has_prem, init_w_t, sig_ts_t, lengths_t, seg_g_t, rel_g_t, check_ks)
        g_cache[g_key] = gc

    rp_r_t, w_min_t, w_max_t, prem_mask_t, has_prem, init_w_t, sig_ts_t, lengths_t, seg_g_t, rel_g_t, check_ks = gc
    r_cnt = int(sig_ts_t.numel())
    lengths_f = lengths_t.to(torch.float32)

    # Compute ALL [U, R, N] fenced target weights in ONE loop-free batched GPU projection!
    sc_r = torch.nan_to_num(scores_b.index_select(2, sig_ts_t).to(torch.float32), nan=0.0, posinf=0.0, neginf=0.0).transpose(1, 2)  # [U, R, N]
    sc_std = sc_r.std(dim=2, unbiased=False, keepdim=True)
    sc_mean = sc_r.mean(dim=2, keepdim=True)
    z = torch.where(sc_std > 1e-6, (sc_r - sc_mean) / (sc_std + 1e-6), torch.zeros_like(sc_r))
    raw_tgt = rp_r_t.unsqueeze(0) * (1.0 + lam * torch.tanh(z))
    if has_prem:
        raw_tgt[:, prem_mask_t, qdii_idx] = w_min_t[:, prem_mask_t, qdii_idx]
    tgt_all = project_box_simplex_batch_tensor(raw_tgt, w_min_t, w_max_t)  # [U, R, N]

    cur_w = init_w_t.unsqueeze(0).expand(u, n).clone()
    days_since = torch.full((u,), float(rebal_p), dtype=torch.float32, device=dev)
    nav_cur = torch.ones(u, dtype=torch.float32, device=dev)
    w_seg = torch.zeros((u, r_cnt, n), dtype=torch.float32, device=dev)
    nav_seg_anchor = torch.ones((u, r_cnt), dtype=torch.float32, device=dev)
    fee_r = torch.zeros((u, r_cnt), dtype=torch.float32, device=dev)
    to_r = torch.zeros((u, r_cnt), dtype=torch.float32, device=dev)

    for r in range(r_cnt):
        tw = tgt_all[:, r, :]
        max_drift = (tw - cur_w).abs().max(dim=1).values
        do_rb = (days_since >= float(rebal_p)) | (max_drift >= drift_thr) | (r == 0)
        diff = (tw - cur_w).abs().sum(dim=1)
        d_fee = torch.where(do_rb, diff * cost, torch.zeros_like(diff))
        d_to = torch.where(do_rb, diff * 0.5, torch.zeros_like(diff))
        held_w = torch.where(do_rb.unsqueeze(1), tw, cur_w)
        days_since = torch.where(do_rb, torch.zeros_like(days_since), days_since + lengths_f[r])

        nav_seg_anchor[:, r] = nav_cur
        w_seg[:, r, :] = held_w
        fee_r[:, r] = d_fee
        to_r[:, r] = d_to

        sg = seg_g_t[r]
        port_mult = (held_w * sg.unsqueeze(0)).sum(dim=1)
        nav_cur = (nav_cur * (port_mult - d_fee).clamp(min=0.05)).clamp(min=1e-4)
        cur_w = held_w * sg.unsqueeze(0) / port_mult.clamp(min=1e-6).unsqueeze(1)

    w_daily = torch.repeat_interleave(w_seg, lengths_t, dim=1)
    anc_daily = torch.repeat_interleave(nav_seg_anchor, lengths_t, dim=1)
    fee_daily = torch.repeat_interleave(fee_r, lengths_t, dim=1)
    rel_sub = rel_g_t[1:].unsqueeze(0)
    mult_daily = (w_daily * rel_sub).sum(dim=2)
    nav_rest = (anc_daily * (mult_daily - fee_daily).clamp(min=0.05)).clamp(min=1e-4)
    nav_arr = torch.cat([torch.ones((u, 1), dtype=torch.float32, device=dev), nav_rest], dim=1)

    rets = (nav_arr[:, 1:] / nav_arr[:, :-1].clamp(min=1e-9)) - 1.0
    sqrt_252 = math.sqrt(252.0)
    ann_vol = rets.std(dim=1, unbiased=False) * sqrt_252
    years = max(n_days / 252.0, 1.0 / 252.0)
    ann_ret = (nav_arr[:, -1] / nav_arr[:, 0].clamp(min=1e-9)).clamp(min=1e-12).pow(1.0 / years) - 1.0
    sharpe = ((rets.mean(dim=1) - 0.02 / 252.0) / (rets.std(dim=1, unbiased=False) + 1e-9)) * sqrt_252
    peak = torch.cummax(nav_arr, dim=1).values
    max_dd = (nav_arr / peak.clamp(min=1e-9) - 1.0).min(dim=1).values.abs()
    calmar = (ann_ret / max_dd.clamp(min=1e-4)).clamp(max=5.0)
    ann_to = (to_r.sum(dim=1) / max(n_days, 1)) * 252.0

    sc = 0.7 * sharpe + 0.5 * calmar + ann_ret * 8.0 - max_dd * 6.0 - (ann_to - 6.0).clamp(min=0.0) * 0.2
    sc = torch.where(ann_vol < 0.015, torch.full_like(sc, -2.5), sc)
    return torch.nan_to_num(sc, nan=-5.0, posinf=12.0, neginf=-8.0).clamp(-8.0, 12.0)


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
    cache = _prepare_aw_cache(panel)
    codes, dates = panel["codes"], panel["dates"][start_idx : end_idx + 1]
    n = len(codes)
    zeros = np.zeros((n, len(panel["dates"])))
    rp_res = simulate_all_weather(zeros, panel, start_idx, end_idx, lam=0.0, label="纯风险平价基线(无AI)")

    eq_i, bd_i = codes.index("510300.SH"), codes.index("511260.SH")
    w_6040 = np.zeros(n); w_6040[eq_i] = 0.6; w_6040[bd_i] = 0.4
    w_ew = np.full(n, 1.0 / n)
    w_hs = np.zeros(n); w_hs[eq_i] = 1.0
    b6040_n = _run_drift_bh(cache["ret_oo"], w_6040, start_idx, end_idx)
    ew_n = _run_drift_bh(cache["ret_oo"], w_ew, start_idx, end_idx)
    hs_n = _run_drift_bh(cache["ret_oo"], w_hs, start_idx, end_idx)
    return {
        "rp": rp_res,
        "b6040": {"nav": pd.Series(b6040_n, index=dates), "metrics": compute_metrics(pd.Series(b6040_n, index=dates), "经典股债60/40")},
        "ew": {"nav": pd.Series(ew_n, index=dates), "metrics": compute_metrics(pd.Series(ew_n, index=dates), "五虎将等权")},
        "hs300": {"nav": pd.Series(hs_n, index=dates), "metrics": compute_metrics(pd.Series(hs_n, index=dates), "沪深300一直拿着")},
    }
