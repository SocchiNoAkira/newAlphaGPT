"""Track 4A (Bond ETF Duration Rotation) low-turnover backtester & baselines."""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from core_platform.core_utils.metrics import compute_metrics, fast_yearly_score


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

    valid = np.where(mask[:, sig_t])[0]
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


def fast_score_bond(score_mat: np.ndarray, panel: dict[str, Any], start_idx: int, end_idx: int) -> float:
    """Pure-NumPy low-vol bond fitness scorer with anti-cash-gaming Calmar cap & min_vol floor."""
    cache = _prepare_bond_cache(panel)
    cfg = panel["cfg"]
    rules = cfg["rules"]
    codes = panel["codes"]
    mask = panel["tradable_mask"]
    ret_oo = cache["ret_oo"]
    hc, ma20, vol5, vol60 = cache["hc"], cache["ma20"], cache["vol5"], cache["vol60"]
    cost = float(rules["buy_fee_rate"]) + float(rules["slippage_rate"])
    short_idx = codes.index(cfg["harbor_short_code"])
    cash_idx = codes.index(cfg["harbor_cash_code"])
    spike_lim = float(rules["vol_spike_ratio"])
    min_hold = int(rules["min_hold_days"])
    top_k = int(rules["top_k"])

    n, n_days = len(codes), end_idx - start_idx + 1
    nav = np.ones(n_days, dtype=np.float64)
    tos = np.zeros(n_days, dtype=np.float64)
    cur_w = np.zeros(n, dtype=np.float64)
    held_days = 999
    hold_cnt = np.zeros(n, dtype=np.float64)

    for k in range(1, n_days):
        t = start_idx + k
        sig_t = t - 1
        cash_w = max(0.0, 1.0 - float(cur_w.sum()))
        step_ret = float(np.dot(cur_w, ret_oo[:, t])) + cash_w * ret_oo[cash_idx, t]
        hold_cnt += cur_w
        wa = cur_w * (1.0 + ret_oo[:, t])
        ca = cash_w * (1.0 + ret_oo[cash_idx, t])
        tot_after = float(wa.sum() + ca)
        cur_w = wa / tot_after if tot_after > 1e-9 else cur_w

        emergency = False
        for i in range(n):
            if cur_w[i] > 0.05 and i != short_idx and i != cash_idx and vol5[i, sig_t] > spike_lim * max(vol60[i, sig_t], 1e-4) and np.isfinite(ma20[i, sig_t]) and hc[i, sig_t] < ma20[i, sig_t]:
                emergency = True
                break
        tgt_w = cur_w.copy()
        if emergency:
            safe_idx = short_idx if mask[short_idx, sig_t] else cash_idx
            tgt_w[:] = 0.0
            tgt_w[safe_idx] = 1.0
            held_days = 0
        elif held_days >= min_hold or cur_w.sum() < 0.5:
            valid = np.where(mask[:, sig_t])[0]
            if len(valid) > 0:
                sc_v = score_mat[valid, sig_t]
                order = valid[np.argsort(-sc_v, kind="mergesort")]
                tgt_w[:] = 0.0
                if len(order) <= top_k:
                    entries = [(int(ci), 1.0 / len(order)) for ci in order]
                else:
                    cutoff_sc = float(score_mat[order[top_k - 1], sig_t])
                    above = [int(ci) for ci in order if float(score_mat[ci, sig_t]) > cutoff_sc + 1e-10]
                    tied = [int(ci) for ci in order if abs(float(score_mat[ci, sig_t]) - cutoff_sc) <= 1e-10]
                    unit_w = 1.0 / max(top_k, 1)
                    entries = [(ci, unit_w) for ci in above]
                    rem_k = top_k - len(above)
                    if tied and rem_k > 0:
                        tw = (rem_k * unit_w) / len(tied)
                        entries.extend((ci, tw) for ci in tied)
                for ci, slot in entries:
                    if ci != short_idx and ci != cash_idx and vol5[ci, sig_t] > spike_lim * max(vol60[ci, sig_t], 1e-4) and hc[ci, sig_t] < ma20[ci, sig_t]:
                        tgt_w[short_idx if mask[short_idx, sig_t] else cash_idx] += slot
                    else:
                        tgt_w[ci] += slot
                if float(np.abs(tgt_w - cur_w).sum()) > 0.05:
                    held_days = 0
        else:
            held_days += 1
        diff = float(np.abs(tgt_w - cur_w).sum())
        tos[k] = diff * 0.5
        cur_w = tgt_w
        nav[k] = nav[k - 1] * max(1.0 + step_ret - diff * cost, 0.01)

    rets = np.diff(nav) / np.maximum(nav[:-1], 1e-9)
    ann_vol = float(np.std(rets) * np.sqrt(252.0))
    if ann_vol < 0.008:
        return -2.5  # Block permanent cash-hiding / Calmar gaming!
    years = max(n_days / 252.0, 1.0 / 252.0)
    ann_ret = float((nav[-1] / nav[0]) ** (1.0 / years) - 1.0)
    sharpe = float(((rets.mean() - 0.015 / 252.0) / (np.std(rets) + 1e-9)) * np.sqrt(252.0))
    peak = np.maximum.accumulate(nav)
    max_dd = float(abs(np.min(nav / np.maximum(peak, 1e-9) - 1.0)))
    calmar = min(float(ann_ret / max(max_dd, 1e-4)), 4.0)
    ann_to = float(np.mean(tos) * 252.0)
    dom = float(hold_cnt.max() / max(hold_cnt.sum(), 1e-9))

    sc = 0.7 * sharpe + 0.5 * calmar + ann_ret * 12.0 - max_dd * 10.0
    if ann_to > 5.0:
        sc -= (ann_to - 5.0) * 0.25
    if dom > 0.85:
        sc -= (dom - 0.85) * 4.0
    return float(np.clip(sc, -8.0, 12.0))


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
    for k in range(1, len(ew_nav)):
        t = start_idx + k
        v = np.where(mask[:, t - 1])[0]
        ew_nav[k] = ew_nav[k - 1] * (1.0 + (float(np.mean(cache["ret_oo"][v, t])) if len(v) else 0.0))
    ew_s = pd.Series(ew_nav, index=panel["dates"][start_idx : end_idx + 1])

    return {
        "ten_yr": _fixed(["511260.SH"], "10年国债一直拿着"),
        "ew": {"nav": ew_s, "metrics": compute_metrics(ew_s, "全债池等权", rf_annual=0.015)},
        "mom60": simulate_bond_rotation(cache["ret60"], panel, start_idx, end_idx, top_k=2, min_hold_days=10, vol_shield=True, label="简单60日动量Top2"),
        "cash": _fixed(["511880.SH"], "银华日利现金"),
    }
