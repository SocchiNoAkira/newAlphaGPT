"""Track 4A (Bond ETF Duration Rotation) low-turnover backtester & baselines."""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd
import torch

from core_platform.core_utils.metrics import compute_metrics


def _prepare_bond_cache(panel: dict[str, Any]) -> dict[str, np.ndarray]:
    if "_cache" in panel:
        return panel["_cache"]
    ho = panel["hfq_open"].values.T.astype(np.float64)
    hc = panel["hfq_close"].values.T.astype(np.float64)
    n, t_len = hc.shape
    ret_oo = np.zeros((n, t_len), dtype=np.float64)
    ret_oo[:, 1:] = ho[:, 1:] / np.maximum(ho[:, :-1], 1e-9) - 1.0
    ret_oo = np.nan_to_num(ret_oo, nan=0.0, posinf=0.0, neginf=0.0)
    ret_cc = np.zeros((n, t_len), dtype=np.float64)
    ret_cc[:, 1:] = hc[:, 1:] / np.maximum(hc[:, :-1], 1e-9) - 1.0
    ret_cc = np.nan_to_num(ret_cc, nan=0.0, posinf=0.0, neginf=0.0)
    ma20 = np.full((n, t_len), np.nan)
    vol5 = np.zeros((n, t_len))
    vol60 = np.full((n, t_len), 1e-4)
    ret60 = np.zeros((n, t_len))
    for i in range(n):
        s_c = pd.Series(hc[i])
        s_r = pd.Series(ret_cc[i])
        ma20[i] = s_c.rolling(20, min_periods=5).mean().values
        vol5[i] = s_r.rolling(5, min_periods=3).std().fillna(0.0).values
        vol60[i] = s_r.rolling(60, min_periods=10).std().fillna(1e-4).values
        ret60[i] = s_c.pct_change(60).fillna(0.0).values
    years = np.array([int(d[:4]) for d in panel["dates"]], dtype=np.int32)
    cache = {"ret_oo": ret_oo, "hc": hc, "ma20": ma20, "vol5": vol5, "vol60": vol60, "ret60": ret60, "years": years}
    panel["_cache"] = cache
    return cache


def compute_target_weights_4a(
    score_col: np.ndarray,
    panel: dict[str, Any],
    sig_t: int,
    held_set: set[int] | None = None,
    top_k: int = 2,
    buffer_rank: int = 3,
    vol_shield: bool = True,
) -> tuple[np.ndarray, list[tuple[int, float, bool]], bool]:
    """Single source of truth for Track 4A target weights (wires buffer_rank hysteresis!)."""
    cfg = panel["cfg"]
    codes = panel["codes"]
    mask = panel["tradable_mask"]
    cache = _prepare_bond_cache(panel)
    hc, ma20, vol5, vol60 = cache["hc"], cache["ma20"], cache["vol5"], cache["vol60"]
    short_idx = codes.index(cfg["harbor_short_code"])
    cash_idx = codes.index(cfg["harbor_cash_code"])
    spike_lim = float(cfg["rules"]["vol_spike_ratio"])
    held = set(held_set) if held_set else set()

    elig = mask[:, sig_t].copy()
    if "risky_codes" in cfg:
        risky_set = set(cfg["risky_codes"])
        for i, c in enumerate(codes):
            if c not in risky_set:
                elig[i] = False
    valid = np.where(elig)[0]
    order = valid[np.argsort(-score_col[valid], kind="mergesort")] if len(valid) else np.array([], dtype=int)
    rk_map = {int(idx): r for r, idx in enumerate(order, 1)}
    ranked_info: list[tuple[int, float, bool]] = []
    spike_map: dict[int, bool] = {}
    any_spike = False
    for i in order:
        spike = vol_shield and (int(i) not in (short_idx, cash_idx)) and vol5[i, sig_t] > spike_lim * max(vol60[i, sig_t], 1e-4) and np.isfinite(ma20[i, sig_t]) and hc[i, sig_t] < ma20[i, sig_t]
        if spike:
            any_spike = True
        spike_map[int(i)] = bool(spike)
        ranked_info.append((int(i), float(score_col[i]), bool(spike)))

    # Keep currently held bonds within buffer_rank (if not spike-flagged!)
    chosen_entries: list[tuple[int, float]] = []
    chosen_set: set[int] = set()
    for i in sorted(held, key=lambda idx: rk_map.get(idx, 999)):
        if len(chosen_entries) >= top_k:
            break
        if rk_map.get(int(i), 999) <= buffer_rank and not spike_map.get(int(i), False):
            chosen_entries.append((int(i), 1.0 / max(top_k, 1)))
            chosen_set.add(int(i))

    # Fill remaining slots cleanly with tie-safe equal splitting (zero positional bias!)
    slots_rem = top_k - len(chosen_entries)
    if slots_rem > 0:
        avail = [(i, sc) for i, sc, _ in ranked_info if i not in chosen_set]
        if avail:
            rem_budget = slots_rem / max(top_k, 1) if len(chosen_entries) > 0 else 1.0
            if len(avail) <= slots_rem:
                for i, _ in avail:
                    chosen_entries.append((i, rem_budget / len(avail)))
            else:
                cutoff_sc = avail[slots_rem - 1][1]
                strictly_above = [i for i, sc in avail if sc > cutoff_sc + 1e-10]
                tied_at_cut = [i for i, sc in avail if abs(sc - cutoff_sc) <= 1e-10]
                unit_w = rem_budget / slots_rem
                for i in strictly_above:
                    chosen_entries.append((i, unit_w))
                rem_after_above = slots_rem - len(strictly_above)
                if tied_at_cut and rem_after_above > 0:
                    tied_w = (rem_after_above * unit_w) / len(tied_at_cut)
                    for i in tied_at_cut:
                        chosen_entries.append((i, tied_w))

    tgt_w = np.zeros(len(codes), dtype=np.float64)
    for ci, slot in chosen_entries:
        if spike_map.get(ci, False):
            safe_idx = short_idx if mask[short_idx, sig_t] else cash_idx
            tgt_w[safe_idx] += slot
        else:
            tgt_w[ci] += slot
    return tgt_w, ranked_info, any_spike


def simulate_bond_rotation(
    score_mat: np.ndarray,
    panel: dict[str, Any],
    start_idx: int,
    end_idx: int,
    top_k: int = 2,
    buffer_rank: int = 3,
    min_hold_days: int = 10,
    vol_shield: bool = True,
    record_trades: bool = False,
    label: str = "AlphaGPT专家团",
    fee_override: float | None = None,
) -> dict[str, Any]:
    cache = _prepare_bond_cache(panel)
    cfg = panel["cfg"]
    rules = cfg["rules"]
    codes = panel["codes"]
    names = panel["names"]
    dates = panel["dates"]
    mask = panel["tradable_mask"]
    ret_oo = cache["ret_oo"]
    hc, ma20, vol5, vol60 = cache["hc"], cache["ma20"], cache["vol5"], cache["vol60"]
    raw_open = panel["raw_open"].values.T.astype(np.float64)
    cost = fee_override if fee_override is not None else float(rules["buy_fee_rate"]) + float(rules["slippage_rate"])
    short_idx = codes.index(cfg["harbor_short_code"])
    cash_idx = codes.index(cfg["harbor_cash_code"])
    spike_lim = float(rules["vol_spike_ratio"])
    init_cap = float(rules["initial_capital"])

    n_days = end_idx - start_idx + 1
    nav = np.ones(n_days, dtype=np.float64)
    tos = np.zeros(n_days, dtype=np.float64)
    trades: list[dict[str, Any]] = []
    cur_w = np.zeros(len(codes), dtype=np.float64)
    held_days = 999
    hold_cnt = np.zeros(len(codes), dtype=np.float64)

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

        # Step B: REBALANCE AT open[t] using sig_t = t - 1 close
        emergency = False
        if vol_shield:
            for i in np.where(cur_w > 0.05)[0]:
                if i not in (short_idx, cash_idx) and vol5[i, sig_t] > spike_lim * max(vol60[i, sig_t], 1e-4) and np.isfinite(ma20[i, sig_t]) and hc[i, sig_t] < ma20[i, sig_t]:
                    emergency = True
                    break

        tgt_w = cur_w.copy()
        if emergency:
            safe_idx = short_idx if mask[short_idx, sig_t] else cash_idx
            tgt_w[:] = 0.0
            tgt_w[safe_idx] = 1.0
            held_days = 0
        elif held_days >= min_hold_days or cur_w.sum() < 0.5:
            held_set = {int(i) for i in np.where(cur_w > 0.05)[0]}
            cand_w, _, _ = compute_target_weights_4a(score_mat[:, sig_t], panel, sig_t, held_set=held_set, top_k=top_k, buffer_rank=buffer_rank, vol_shield=vol_shield)
            if cand_w.sum() > 0:
                tgt_w = cand_w
                if np.abs(tgt_w - cur_w).sum() > 0.05:
                    held_days = 0
        else:
            held_days += 1

        diff = tgt_w - cur_w
        to = float(np.abs(diff).sum() * 0.5)
        tos[k] = to
        if record_trades and to > 0.02:
            eq_now = nav[k - 1] * init_cap
            for i in range(len(codes)):
                if abs(diff[i]) > 0.02:
                    sh = int(abs(diff[i]) * eq_now / max(raw_open[i, t], 1e-4) // 100) * 100
                    trades.append({
                        "signal_date": dates[sig_t], "exec_date": dates[t],
                        "code": codes[i], "name": names[codes[i]],
                        "side": "BUY" if diff[i] > 0 else "SELL",
                        "exec_price": round(float(raw_open[i, t]), 4),
                        "shares": max(sh, 0),
                        "fee": round(float(abs(diff[i]) * eq_now * cost), 2),
                        "reason": "波动突变紧急避险" if emergency else "久期轮动调仓",
                    })
        cur_w = tgt_w
        # Step C: UPDATE NAV
        nav[k] = nav[k - 1] * max(1.0 + step_ret - float(np.abs(diff).sum()) * cost, 0.01)

    nav_s = pd.Series(nav, index=dates[start_idx : end_idx + 1])
    to_s = pd.Series(tos, index=dates[start_idx : end_idx + 1])
    dom = float(hold_cnt.max() / max(hold_cnt.sum(), 1e-9))
    m = compute_metrics(nav_s, label=label, turnovers=to_s, dominance_ratio=dom, total_trades=len(trades), rf_annual=0.015)
    return {"nav": nav_s, "turnovers": to_s, "metrics": m, "trades": trades, "dominance_ratio": dom}


def batch_score_bond_tensor(
    scores_b: torch.Tensor,
    panel: dict[str, Any],
    start_idx: int,
    end_idx: int,
    min_hold_days: int | None = None,
) -> torch.Tensor:
    """Pure-PyTorch batched GPU low-vol bond scorer with anti-cash-gaming floor ([U, N, T] -> [U])."""
    u = scores_b.shape[0]
    dev = scores_b.device
    if u == 0:
        return torch.empty(0, device=dev, dtype=torch.float32)
    n_days = end_idx - start_idx + 1
    if n_days < 10:
        return torch.full((u,), -5.0, device=dev, dtype=torch.float32)

    cache = _prepare_bond_cache(panel)
    cfg = panel["cfg"]
    rules = cfg["rules"]
    codes = panel["codes"]
    mask_np = panel["tradable_mask"]
    cost = float(rules["buy_fee_rate"]) + float(rules["slippage_rate"])
    short_idx = codes.index(cfg["harbor_short_code"])
    cash_idx = codes.index(cfg["harbor_cash_code"])
    spike_lim = float(rules["vol_spike_ratio"])
    min_hold = int(rules["min_hold_days"]) if min_hold_days is None else int(min_hold_days)
    top_k = int(rules["top_k"])
    n = len(codes)

    g_cache = panel.setdefault("_gpu_cache", {})
    g_key = ("4a", str(dev), int(start_idx), int(end_idx), int(min_hold))
    gc = g_cache.get(g_key)
    if gc is None:
        ret_oo_sub = cache["ret_oo"][:, start_idx : end_idx + 1].copy()
        ret_oo_sub[:, 0] = 0.0
        hc, ma20, vol5, vol60 = cache["hc"], cache["ma20"], cache["vol5"], cache["vol60"]
        spike_np = np.zeros((n, len(panel["dates"])), dtype=bool)
        for i in range(n):
            if i in (short_idx, cash_idx):
                continue
            spike_np[i] = (vol5[i] > spike_lim * np.maximum(vol60[i], 1e-4)) & np.isfinite(ma20[i]) & (hc[i] < ma20[i])
        # Decision event ticks: k=1, every day where any bond spikes, plus min_hold cadence
        ev_set = {1}
        for k in range(1, n_days):
            sig_t = start_idx + k - 1
            if bool(spike_np[:, sig_t].any()) or (k % max(1, min_hold) == 1):
                ev_set.add(k)
        ev_ks = sorted(ev_set)
        ev_ends = ev_ks[1:] + [n_days]
        ev_sig_ts = np.array([start_idx + k - 1 for k in ev_ks], dtype=np.int64)
        lengths_np = np.array([e - s for s, e in zip(ev_ks, ev_ends)], dtype=np.int64)

        g_cum_np = np.cumprod(np.maximum(1.0 + ret_oo_sub, 1e-3), axis=1).T  # [n_days, N]
        seg_g_np = np.stack([g_cum_np[e - 1] / np.maximum(g_cum_np[s - 1], 1e-6) for s, e in zip(ev_ks, ev_ends)], axis=0)  # [R, N]
        # Intra-segment asset growth factors relative to start of each segment (at k-1=s-1)
        rel_g_np = np.ones((n_days, n), dtype=np.float64)
        for r_i, (s, e) in enumerate(zip(ev_ks, ev_ends)):
            rel_g_np[s:e] = g_cum_np[s:e] / np.maximum(g_cum_np[s - 1], 1e-6)

        elig_np = mask_np.copy()
        if "risky_codes" in cfg:
            risky_set = set(cfg["risky_codes"])
            for i, c in enumerate(codes):
                if c not in risky_set:
                    elig_np[i, :] = False
        trad_r = torch.tensor(elig_np[:, ev_sig_ts], dtype=torch.bool, device=dev)
        spike_r = torch.tensor(spike_np[:, ev_sig_ts], dtype=torch.bool, device=dev)
        ev_sig_t = torch.tensor(ev_sig_ts, dtype=torch.long, device=dev)
        ev_ks_t = torch.tensor(ev_ks, dtype=torch.long, device=dev)
        lengths_t = torch.tensor(lengths_np, dtype=torch.long, device=dev)
        seg_g_t = torch.tensor(seg_g_np, dtype=torch.float32, device=dev)
        rel_g_t = torch.tensor(rel_g_np, dtype=torch.float32, device=dev)
        step_ret_cash_t = torch.tensor(ret_oo_sub[cash_idx], dtype=torch.float32, device=dev)
        safe_py = [short_idx if bool(x) else cash_idx for x in mask_np[short_idx, ev_sig_ts]]
        gc = (trad_r, spike_r, safe_py, ev_sig_t, ev_ks_t, lengths_t, seg_g_t, rel_g_t, step_ret_cash_t)
        g_cache[g_key] = gc

    trad_r, spike_r, safe_py, ev_sig_t, ev_ks_t, lengths_t, seg_g_t, rel_g_t, step_ret_cash_t = gc
    r_cnt = int(ev_sig_t.numel())
    lengths_f = lengths_t.to(torch.float32)

    scores_r = torch.nan_to_num(scores_b.index_select(2, ev_sig_t).to(torch.float32), nan=0.0, posinf=0.0, neginf=0.0)
    sc_masked = torch.where(trad_r.unsqueeze(0), scores_r, torch.full_like(scores_r, -1e9))
    sorted_sc, _ = torch.sort(sc_masked, dim=1, descending=True, stable=True)

    cur_w = torch.zeros((u, n), dtype=torch.float32, device=dev)
    held_days = torch.full((u,), 999.0, dtype=torch.float32, device=dev)
    nav_cur = torch.ones(u, dtype=torch.float32, device=dev)
    hold_cnt = torch.zeros((u, n), dtype=torch.float32, device=dev)
    w_seg = torch.zeros((u, r_cnt, n), dtype=torch.float32, device=dev)
    nav_seg_anchor = torch.ones((u, r_cnt), dtype=torch.float32, device=dev)
    fee_r = torch.zeros((u, r_cnt), dtype=torch.float32, device=dev)
    to_r = torch.zeros((u, r_cnt), dtype=torch.float32, device=dev)
    unit_w = 1.0 / max(top_k, 1)

    for r in range(r_cnt):
        sp_j = spike_r[:, r].unsqueeze(0)
        vj = trad_r[:, r].unsqueeze(0)
        safe_idx = safe_py[r]

        emergency = ((cur_w > 0.05) & sp_j).any(dim=1)
        need_rebal = (~emergency) & ((held_days >= float(min_hold)) | (cur_w.sum(dim=1) < 0.5))

        # Tie-safe target weight construction with zero positional bias
        sc_j = sc_masked[:, :, r]
        v_cnt = vj.sum(dim=1, keepdim=True).to(torch.float32)
        if n <= top_k:
            raw_tgt = vj.to(torch.float32) / v_cnt.clamp(min=1.0)
        else:
            cutoff = sorted_sc[:, top_k - 1 : top_k, r]
            above = vj & (sc_j > cutoff + 1e-10)
            tied = vj & ((sc_j - cutoff).abs() <= 1e-10)
            ab_cnt = above.sum(dim=1, keepdim=True).to(torch.float32)
            td_cnt = tied.sum(dim=1, keepdim=True).to(torch.float32).clamp(min=1.0)
            rem_k = (float(top_k) - ab_cnt).clamp(min=0.0)
            raw_tgt = torch.where(
                v_cnt <= float(top_k),
                vj.to(torch.float32) / v_cnt.clamp(min=1.0),
                above.to(torch.float32) * unit_w + tied.to(torch.float32) * (rem_k * unit_w / td_cnt),
            )
        # Redirect any spike-flagged bond slot to safe harbor
        sp_amt = (raw_tgt * sp_j.to(torch.float32)).sum(dim=1)
        raw_tgt = torch.where(sp_j, torch.zeros_like(raw_tgt), raw_tgt)
        raw_tgt[:, safe_idx] = raw_tgt[:, safe_idx] + sp_amt

        emg_tgt = torch.zeros_like(cur_w)
        emg_tgt[:, safe_idx] = 1.0
        tgt_w = torch.where(emergency.unsqueeze(1), emg_tgt, torch.where(need_rebal.unsqueeze(1), raw_tgt, cur_w))

        diff = (tgt_w - cur_w).abs().sum(dim=1)
        to_r[:, r] = diff * 0.5
        fee_r[:, r] = diff * cost
        chg_big = diff > 0.05
        held_days = torch.where(emergency | (need_rebal & chg_big), torch.zeros_like(held_days), held_days + lengths_f[r])

        # Record segment starting state & hold counts
        nav_seg_anchor[:, r] = nav_cur
        # Note: fee is deducted at segment entry day k_r (matches exact simulate_bond_rotation Step C)
        w_seg[:, r, :] = tgt_w
        hold_cnt = hold_cnt + tgt_w * lengths_f[r]

        # Advance across segment with exact natural drift
        cash_w = (1.0 - tgt_w.sum(dim=1)).clamp(min=0.0)
        sg = seg_g_t[r]  # [N]
        sc_cash = sg[cash_idx]
        port_mult = (tgt_w * sg.unsqueeze(0)).sum(dim=1) + cash_w * sc_cash
        nav_cur = (nav_cur * (port_mult - diff * cost).clamp(min=0.01)).clamp(min=1e-4)
        cur_w = tgt_w * sg.unsqueeze(0) / port_mult.clamp(min=1e-6).unsqueeze(1)

    # Reconstruct exact daily NAV curve across all n_days using precomputed intra-segment rel_g
    w_daily = torch.repeat_interleave(w_seg, lengths_t, dim=1)  # [U, n_days-1, N]
    cash_daily = (1.0 - w_daily.sum(dim=2)).clamp(min=0.0)
    anc_daily = torch.repeat_interleave(nav_seg_anchor, lengths_t, dim=1)  # [U, n_days-1]
    fee_daily = torch.repeat_interleave(fee_r, lengths_t, dim=1)
    rel_sub = rel_g_t[1:].unsqueeze(0)  # [1, n_days-1, N]
    mult_daily = (w_daily * rel_sub).sum(dim=2) + cash_daily * rel_sub[:, :, cash_idx]
    nav_rest = (anc_daily * (mult_daily - fee_daily).clamp(min=0.01)).clamp(min=1e-4)
    nav_arr = torch.cat([torch.ones((u, 1), dtype=torch.float32, device=dev), nav_rest], dim=1)

    rets = (nav_arr[:, 1:] / nav_arr[:, :-1].clamp(min=1e-9)) - 1.0
    sqrt_252 = math.sqrt(252.0)
    ann_vol = rets.std(dim=1, unbiased=False) * sqrt_252
    years = max(n_days / 252.0, 1.0 / 252.0)
    ann_ret = (nav_arr[:, -1] / nav_arr[:, 0].clamp(min=1e-9)).clamp(min=1e-12).pow(1.0 / years) - 1.0
    sharpe = ((rets.mean(dim=1) - 0.015 / 252.0) / (rets.std(dim=1, unbiased=False) + 1e-9)) * sqrt_252
    peak = torch.cummax(nav_arr, dim=1).values
    max_dd = (nav_arr / peak.clamp(min=1e-9) - 1.0).min(dim=1).values.abs()
    calmar = (ann_ret / max_dd.clamp(min=1e-4)).clamp(max=4.0)
    ann_to = (to_r.sum(dim=1) / max(n_days, 1)) * 252.0
    dom = hold_cnt.max(dim=1).values / hold_cnt.sum(dim=1).clamp(min=1e-9)

    sc = 0.7 * sharpe + 0.5 * calmar + ann_ret * 12.0 - max_dd * 10.0
    sc = sc - (ann_to - 5.0).clamp(min=0.0) * 0.25 - (dom - 0.85).clamp(min=0.0) * 4.0
    sc = torch.where(ann_vol < 0.008, torch.full_like(sc, -2.5), sc)
    return torch.nan_to_num(sc, nan=-5.0, posinf=12.0, neginf=-8.0).clamp(-8.0, 12.0)


def compute_baselines(panel: dict[str, Any], start_idx: int, end_idx: int) -> dict[str, Any]:
    codes = panel["codes"]
    cache = _prepare_bond_cache(panel)
    n, t_len = len(codes), len(panel["dates"])
    mask = panel["tradable_mask"]

    def _fixed(code_list: list[str], label: str):
        sc = np.full((n, t_len), -1.0)
        for c in code_list:
            sc[codes.index(c), :] = 1.0
        return simulate_bond_rotation(sc, panel, start_idx, end_idx, top_k=len(code_list), min_hold_days=20, vol_shield=False, label=label)

    ew_nav = np.ones(end_idx - start_idx + 1)
    cash_idx = codes.index(panel["cfg"]["harbor_cash_code"])
    cash_nav = np.ones(end_idx - start_idx + 1)
    for k in range(1, len(ew_nav)):
        t = start_idx + k
        v = np.where(mask[:, t - 1])[0]
        ew_nav[k] = ew_nav[k - 1] * (1.0 + (float(np.mean(cache["ret_oo"][v, t])) if len(v) else 0.0))
        cash_nav[k] = cash_nav[k - 1] * (1.0 + float(cache["ret_oo"][cash_idx, t]))
    ew_s = pd.Series(ew_nav, index=panel["dates"][start_idx : end_idx + 1])
    cash_s = pd.Series(cash_nav, index=panel["dates"][start_idx : end_idx + 1])

    return {
        "ten_yr": _fixed(["511260.SH"], "10年国债一直拿着"),
        "ew": {"nav": ew_s, "metrics": compute_metrics(ew_s, "全债池等权", rf_annual=0.015)},
        "mom60": simulate_bond_rotation(cache["ret60"], panel, start_idx, end_idx, top_k=2, min_hold_days=10, vol_shield=True, label="简单60日动量Top2"),
        "cash": {"nav": cash_s, "metrics": compute_metrics(cash_s, "银华日利现金", rf_annual=0.015)},
    }
