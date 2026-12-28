"""Shared P1 validation primitives: tie-safe rank averaging, purged Walk-Forward folds,
anti-clone greedy ensemble selection, and zero-Blind-Test-peek deployment gating.
"""
from __future__ import annotations

from typing import Any, Callable

import numpy as np


def _average_rank_1d(vals: np.ndarray) -> np.ndarray:
    """Return symmetric average ranks normalized to [0, 1] (0.5 when all tied)."""
    m = len(vals)
    if m <= 1:
        return np.full(m, 0.5, dtype=np.float64)
    order = np.argsort(vals, kind="mergesort")
    sorted_v = vals[order]
    ranks = np.empty(m, dtype=np.float64)
    i = 0
    while i < m:
        j = i
        while j + 1 < m and sorted_v[j + 1] == sorted_v[i]:
            j += 1
        avg_r = 0.5 * (i + j)
        ranks[order[i : j + 1]] = avg_r
        i = j + 1
    if float(np.max(sorted_v) - np.min(sorted_v)) <= 1e-12:
        return np.full(m, 0.5, dtype=np.float64)
    return ranks / float(m - 1)


def rank_average_scores(
    mats: list[np.ndarray],
    mask_np: np.ndarray | None = None,
) -> np.ndarray:
    """Tie-safe cross-sectional average-rank ensemble combiner across [N, T] matrices."""
    if not mats:
        raise ValueError("rank_average_scores requires at least one score matrix")
    n, t_len = mats[0].shape
    acc = np.zeros((n, t_len), dtype=np.float64)
    for raw in mats:
        arr = np.nan_to_num(np.asarray(raw, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
        rk = np.zeros((n, t_len), dtype=np.float64)
        for t in range(t_len):
            if mask_np is not None:
                m = mask_np[:, t]
                cnt = int(m.sum())
                if cnt <= 0:
                    continue
                if cnt == 1:
                    rk[m, t] = 0.5
                else:
                    rk[m, t] = _average_rank_1d(arr[m, t])
            else:
                rk[:, t] = _average_rank_1d(arr[:, t])
        acc += rk
    return acc / float(len(mats))


def _date_idx(dates: list[str], target: str, is_end: bool = False) -> int:
    if is_end:
        idxs = [i for i, d in enumerate(dates) if d <= target]
        return idxs[-1] if idxs else len(dates) - 1
    idxs = [i for i, d in enumerate(dates) if d >= target]
    return idxs[0] if idxs else 0


def build_walk_forward_folds(
    dates: list[str],
    train_start: str,
    val_end: str,
    embargo_days: int = 5,
) -> list[dict[str, Any]]:
    """Build 3 purged expanding Walk-Forward folds STRICTLY inside [train_start .. val_end].
    Never includes any date > val_end so Blind Test (2024-2026) stays 100% untouched.
    """
    tr_s0 = _date_idx(dates, train_start, is_end=False)
    ve0 = _date_idx(dates, val_end, is_end=True)
    span_days = max(0, ve0 - tr_s0)

    # Full multi-year tracks (>= ~4.5 trading years -> ~1100+ bars): validate on 2021, 2022, 2023
    if span_days >= 1050 and dates[tr_s0] <= "2019-06-30":
        windows = [
            ("WF-2021", "2021-01-01", "2021-12-31"),
            ("WF-2022", "2022-01-01", "2022-12-31"),
            ("WF-2023", "2023-01-01", "2023-12-31"),
        ]
    else:
        # Shorter tracks (e.g. cb_enhance 2020-06..2023-12): 3 sequential 6-month folds
        windows = [
            ("WF-2022H2", "2022-07-01", "2022-12-31"),
            ("WF-2023H1", "2023-01-01", "2023-06-30"),
            ("WF-2023H2", "2023-07-01", "2023-12-31"),
        ]

    folds: list[dict[str, Any]] = []
    for name, ws, we in windows:
        if we > val_end:
            we = val_end
        vs = _date_idx(dates, ws, is_end=False)
        ve = _date_idx(dates, we, is_end=True)
        # Purge embargo gap strictly before val_s
        te = vs - int(embargo_days) - 1
        if ve <= vs + 10 or te <= tr_s0 + 60:
            continue
        folds.append({
            "name": name,
            "train_s": tr_s0,
            "train_e": te,
            "val_s": vs,
            "val_e": ve,
            "val_start_date": dates[vs],
            "val_end_date": dates[ve],
        })
    return folds


def compute_wf_objective(
    fold_metrics: list[dict[str, Any]],
    to_cap: float = 15.0,
    to_pen: float = 0.04,
    dom_cap: float = 0.85,
) -> dict[str, Any]:
    """Aggregate Walk-Forward fold metrics penalizing cross-fold variance, bad years & high turnover."""
    if not fold_metrics:
        return {
            "wf_score": -5.0, "mean_sharpe": -5.0, "min_sharpe": -5.0,
            "mean_calmar": -5.0, "mean_turnover": 0.0,
            "fold_objs": [], "fold_sharpes": [], "fold_returns": [],
        }
    objs: list[float] = []
    sharpes: list[float] = []
    calmars: list[float] = []
    tos: list[float] = []
    rets: list[float] = []
    for fm in fold_metrics:
        sh = float(fm.get("sharpe", 0.0))
        cm = min(float(fm.get("calmar", 0.0)), 4.0)
        to = float(fm.get("ann_turnover", 0.0))
        dom = float(fm.get("dominance_ratio", 0.0))
        tr = float(fm.get("total_return", 0.0))
        obj = 0.55 * sh + 0.45 * cm - max(0.0, to - to_cap) * to_pen - (0.8 if dom > dom_cap else 0.0)
        objs.append(float(obj))
        sharpes.append(sh)
        calmars.append(cm)
        tos.append(to)
        rets.append(tr)
    wf_score = float(np.mean(objs) - 0.50 * np.std(objs) + 0.35 * min(objs))
    return {
        "wf_score": round(wf_score, 4),
        "mean_sharpe": round(float(np.mean(sharpes)), 3),
        "min_sharpe": round(float(np.min(sharpes)), 3),
        "mean_calmar": round(float(np.mean(calmars)), 3),
        "mean_turnover": round(float(np.mean(tos)), 2),
        "fold_objs": [round(x, 3) for x in objs],
        "fold_sharpes": [round(x, 3) for x in sharpes],
        "fold_returns": [round(x, 4) for x in rets],
    }


def score_matrix_corr(
    a: np.ndarray,
    b: np.ndarray,
    mask_np: np.ndarray | None,
    s_idx: int,
    e_idx: int,
    stride: int = 3,
) -> float:
    """Average cross-sectional (or time-series for 1-asset tracks) correlation between two score matrices."""
    a_arr = np.nan_to_num(np.asarray(a, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    b_arr = np.nan_to_num(np.asarray(b, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    s_i = max(0, int(s_idx))
    e_i = min(a_arr.shape[1], int(e_idx) + 1)
    if a_arr.shape[0] <= 1:
        va = a_arr[0, s_i:e_i]
        vb = b_arr[0, s_i:e_i]
        if np.std(va) < 1e-8 or np.std(vb) < 1e-8:
            return 1.0 if np.allclose(va, vb, atol=1e-6) else 0.0
        c = float(np.corrcoef(va, vb)[0, 1])
        return c if np.isfinite(c) else 0.0

    corrs: list[float] = []
    a_stds: list[float] = []
    b_stds: list[float] = []
    for t in range(s_i, e_i, max(1, stride)):
        if mask_np is not None:
            m = mask_np[:, t]
            if m.sum() < 3:
                continue
            va = a_arr[m, t]
            vb = b_arr[m, t]
        else:
            va = a_arr[:, t]
            vb = b_arr[:, t]
        sa = float(np.std(va))
        sb = float(np.std(vb))
        a_stds.append(sa)
        b_stds.append(sb)
        if sa < 1e-8 or sb < 1e-8:
            continue
        c = float(np.corrcoef(va, vb)[0, 1])
        if np.isfinite(c):
            corrs.append(c)
    if (a_stds and float(np.mean(a_stds)) < 1e-4) or (b_stds and float(np.mean(b_stds)) < 1e-4):
        return 1.0  # Constant-cross-section formula treated as clone!
    return float(np.mean(corrs)) if corrs else 0.0


def _mean_cs_std(mat: np.ndarray, mask_np: np.ndarray | None, s_idx: int, e_idx: int, stride: int = 3) -> float:
    arr = np.nan_to_num(np.asarray(mat, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    if arr.shape[0] <= 1:
        return float(np.std(arr[0, max(0, int(s_idx)) : min(arr.shape[1], int(e_idx) + 1)]))
    stds: list[float] = []
    for t in range(max(0, int(s_idx)), min(arr.shape[1], int(e_idx) + 1), max(1, stride)):
        if mask_np is not None:
            m = mask_np[:, t]
            if m.sum() < 2:
                continue
            stds.append(float(np.std(arr[m, t])))
        else:
            stds.append(float(np.std(arr[:, t])))
    return float(np.mean(stds)) if stds else 0.0


def select_diverse_ensemble(
    candidates: list[dict[str, Any]],
    eval_wf_fn: Callable[[np.ndarray], dict[str, Any]],
    combine_fn: Callable[[list[np.ndarray]], np.ndarray],
    mask_np: np.ndarray | None,
    wf_s: int,
    wf_e: int,
    max_size: int = 4,
    max_ret_corr: float = 0.65,
    max_score_corr: float = 0.85,
    min_val_sharpe: float = 0.20,
    min_size: int = 1,
    degrade_tol: float = 0.01,
    min_cs_std: float = 1e-4,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Anti-clone greedy forward-stepwise Walk-Forward ensemble builder.
    Each candidate dict must have: `tokens`, `arch`, `train_score`, `mat`.
    Never accepts a constant-output formula or a clone, and guards against WF degradation!
    """
    evaluated: list[dict[str, Any]] = []
    non_const: list[dict[str, Any]] = []
    seen: set[tuple[int, ...]] = set()
    for cand in candidates:
        key = tuple(int(x) for x in cand["tokens"])
        if key in seen:
            continue
        seen.add(key)
        cs_s = _mean_cs_std(cand["mat"], mask_np, wf_s, wf_e)
        if cs_s < min_cs_std:
            continue
        non_const.append(cand)
        ev = eval_wf_fn(cand["mat"])
        item = dict(cand)
        item.update({
            "wf_score": float(ev["wf_score"]),
            "mean_sharpe": float(ev["mean_sharpe"]),
            "wf_eval": ev,
            "val_metrics": ev.get("val_metrics", {}),
            "val_rets": np.asarray(ev.get("val_rets", []), dtype=np.float64),
        })
        evaluated.append(item)

    if not evaluated:
        return [], {"wf_score": -5.0, "mean_sharpe": -5.0, "quality_gate_passed": False, "fold_details": []}

    evaluated.sort(key=lambda x: (x["wf_score"], x["mean_sharpe"]), reverse=True)
    passing = [c for c in evaluated if c["mean_sharpe"] >= min_val_sharpe]
    quality_ok = len(passing) > 0
    if min_size > 1:
        pos_pool = [c for c in evaluated if c["mean_sharpe"] > 0.0]
        pool = pos_pool if len(pos_pool) >= min_size else (passing if passing else evaluated)
    else:
        pool = passing if passing else evaluated[:1]

    chosen: list[dict[str, Any]] = [pool[0]]
    cur_eval = dict(pool[0]["wf_eval"])
    best_wf = float(cur_eval["wf_score"])

    for cand in pool[1:]:
        if len(chosen) >= max_size:
            break
        # Reject return-series or score-matrix clones (including negated clones via abs!)
        is_clone = False
        for prev in chosen:
            sc_c = score_matrix_corr(cand["mat"], prev["mat"], mask_np, wf_s, wf_e)
            if abs(sc_c) > max_score_corr:
                is_clone = True
                break
            r1, r2 = cand["val_rets"], prev["val_rets"]
            ln = min(len(r1), len(r2))
            if ln > 20 and np.std(r1[:ln]) > 1e-8 and np.std(r2[:ln]) > 1e-8:
                rc = float(np.corrcoef(r1[:ln], r2[:ln])[0, 1])
                if np.isfinite(rc) and abs(rc) > max_ret_corr:
                    is_clone = True
                    break
        if is_clone:
            continue

        trial_mat = combine_fn([x["mat"] for x in chosen] + [cand["mat"]])
        trial_eval = eval_wf_fn(trial_mat)
        tol = 0.15 if (len(chosen) < min_size and cand["mean_sharpe"] > 0.0) else degrade_tol
        if float(trial_eval["wf_score"]) >= best_wf - tol:
            chosen.append(cand)
            cur_eval = trial_eval
            if float(trial_eval["wf_score"]) > best_wf:
                best_wf = float(trial_eval["wf_score"])

    cur_eval["quality_gate_passed"] = quality_ok
    return chosen, cur_eval


def evaluate_deployment_gate(
    wf_ai: dict[str, Any],
    wf_baseline: dict[str, Any],
    seed_runs: list[dict[str, Any]],
    min_wf_sharpe: float = 0.25,
    research_only: bool = False,
) -> dict[str, Any]:
    """STRICTLY zero-Blind-Test-peek deployment gate using Walk-Forward & multi-seed Val stability."""
    ai_wf_sc = float(wf_ai.get("wf_score", -5.0))
    ai_sh = float(wf_ai.get("mean_sharpe", -5.0))
    bl_wf_sc = float(wf_baseline.get("wf_score", 0.0))
    bl_sh = float(wf_baseline.get("mean_sharpe", 0.0))
    bl_name = str(wf_baseline.get("label", "基准"))

    beats_bl = (ai_wf_sc >= bl_wf_sc - 0.05) or (ai_sh >= bl_sh - 0.05)
    meets_floor = ai_sh >= min_wf_sharpe
    total_seeds = len(seed_runs)
    pos_seeds = sum(1 for s in seed_runs if float(s.get("val_sharpe", 0.0)) > 0.0)
    beat_bl_seeds = sum(1 for s in seed_runs if float(s.get("val_sharpe", 0.0)) >= bl_sh - 0.05)
    need_seeds = max(2, (total_seeds + 1) // 2) if total_seeds >= 2 else 1

    if research_only:
        status = "RESEARCH_ONLY"
        label = "🔬 研究实验(数据受限)"
        reason = "可转债历史下修转股价数据受限，仅作研究实验观察，不建议直接实盘。"
    elif meets_floor and beats_bl and pos_seeds >= need_seeds and beat_bl_seeds >= need_seeds:
        status = "DEPLOY_AI"
        label = "✅ 推荐运行 AI"
        reason = f"滚动验证均值夏普 {ai_sh:.2f}≥{min_wf_sharpe:.2f}，与「{bl_name}」持平或更优（WF {ai_wf_sc:.2f} vs {bl_wf_sc:.2f}），{pos_seeds}/{total_seeds} 种子正夏普，{beat_bl_seeds}/{total_seeds} 种子跑赢基线。"
    elif meets_floor and pos_seeds >= need_seeds:
        status = "WATCHLIST"
        label = "⚠️ 观察名单(小幅弱于基线或种子稳定性不足)"
        reason = f"滚动验证均值夏普 {ai_sh:.2f}（{pos_seeds}/{total_seeds} 种子正夏普，仅 {beat_bl_seeds}/{total_seeds} 种子跑赢基线「{bl_name}」夏普 {bl_sh:.2f} / WF {bl_wf_sc:.2f}）。"
    else:
        status = "BASELINE_RECOMMENDED"
        label = "🛡️ 建议改用傻瓜基线"
        reason = f"滚动验证稳定性不足（均值夏普 {ai_sh:.2f}，{pos_seeds}/{total_seeds} 种子正夏普，{beat_bl_seeds}/{total_seeds} 种子跑赢基线「{bl_name}」夏普 {bl_sh:.2f}），建议优先使用低成本傻瓜基线。"

    return {
        "status": status,
        "label": label,
        "beats_baseline_wf": bool(beats_bl),
        "meets_sharpe_floor": bool(meets_floor),
        "pos_val_seeds": int(pos_seeds),
        "beat_bl_val_seeds": int(beat_bl_seeds),
        "total_seeds": int(total_seeds),
        "min_wf_sharpe": float(min_wf_sharpe),
        "baseline_label": bl_name,
        "ai_wf_score": round(ai_wf_sc, 3),
        "ai_wf_sharpe": round(ai_sh, 3),
        "baseline_wf_score": round(bl_wf_sc, 3),
        "baseline_wf_sharpe": round(bl_sh, 3),
        "reason": reason,
    }
