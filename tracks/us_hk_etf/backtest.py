"""Track 5A (US/Overseas ETFs) T+0 rotation backtester with MA60 shield & VIX panic throttle."""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from core_platform.core_utils.metrics import compute_metrics, fast_yearly_score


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
    cache = {"ret_oo": ret_oo, "hc": hc, "ma60": ma60, "vol20": vol20, "slope20": slope20, "years": years}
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
    held = set(held_set) if held_set else set()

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
        if np.isfinite(ma60[i, sig_t]) and hc[i, sig_t] < ma60[i, sig_t]:
            new_w[cash_idx] += w_raw[idx_c] * gross
        else:
            new_w[i] += w_raw[idx_c] * gross
    new_w[cash_idx] += (1.0 - gross)

    ranked_info = [
        (i, float(score_col[i]), bool(np.isfinite(ma60[i, sig_t]) and hc[i, sig_t] < ma60[i, sig_t]))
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

        # Step B: REBALANCE AT open[t] using sig_t = t - 1 close
        iso = pd.Timestamp(dates[t]).isocalendar()
        dt_w = int(iso[0]) * 100 + int(iso[1])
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


def fast_score_us(score_mat: np.ndarray, panel: dict[str, Any], tr_s: int, tr_e: int) -> float:
    sim = simulate_us_rotation(score_mat, panel, tr_s, tr_e, rebalance_freq="weekly")
    return fast_yearly_score(sim["nav"].values, _prepare_us_cache(panel)["years"][tr_s : tr_e + 1], sim["turnovers"].values, sim["dominance_ratio"], dominance_limit=0.80, to_limit=10.0, to_coef=0.10, rf_annual=0.03)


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
