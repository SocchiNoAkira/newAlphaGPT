"""Shared P1 validation primitives: tie-safe rank averaging, purged Walk-Forward folds,
anti-clone greedy ensemble selection, and zero-Blind-Test-peek deployment gating.
"""
from __future__ import annotations

from typing import Any, Callable

import numpy as np
import torch

from core_platform.core_utils.causal import cs_rank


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
    """Vectorized tie-safe cross-sectional average-rank ensemble combiner across [N, T] matrices."""
    if not mats:
        raise ValueError("rank_average_scores requires at least one score matrix")
    stacked = np.stack(
        [np.nan_to_num(np.asarray(raw, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0) for raw in mats],
        axis=0,
    )
    t_in = torch.from_numpy(stacked)
    t_mask = None if mask_np is None else torch.from_numpy(np.asarray(mask_np, dtype=bool))
    rk = cs_rank(t_in, t_mask)
    return rk.mean(dim=0).numpy()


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

    step = max(1, stride)
    a_sub = a_arr[:, s_i:e_i:step]
    b_sub = b_arr[:, s_i:e_i:step]
    if mask_np is not None:
        m_sub = np.asarray(mask_np[:, s_i:e_i:step], dtype=bool)
    else:
        m_sub = np.ones_like(a_sub, dtype=bool)

    cnt = m_sub.sum(axis=0)
    ok_cols = cnt >= 3
    if not np.any(ok_cols):
        return 0.0
    m_ok = m_sub[:, ok_cols].astype(np.float64)
    c_ok = cnt[ok_cols].astype(np.float64)
    a_ok = a_sub[:, ok_cols] * m_ok
    b_ok = b_sub[:, ok_cols] * m_ok
    a_mean = a_ok.sum(axis=0, keepdims=True) / c_ok[None, :]
    b_mean = b_ok.sum(axis=0, keepdims=True) / c_ok[None, :]
    da = (a_ok - a_mean) * m_ok
    db = (b_ok - b_mean) * m_ok
    sa = np.sqrt((da * da).sum(axis=0) / c_ok)
    sb = np.sqrt((db * db).sum(axis=0) / c_ok)
    if float(np.mean(sa)) < 1e-4 or float(np.mean(sb)) < 1e-4:
        return 1.0  # Constant-cross-section formula treated as clone!
    valid_pair = (sa >= 1e-8) & (sb >= 1e-8)
    if not np.any(valid_pair):
        return 0.0
    cov = (da[:, valid_pair] * db[:, valid_pair]).sum(axis=0) / c_ok[valid_pair]
    corrs = cov / (sa[valid_pair] * sb[valid_pair])
    corrs = corrs[np.isfinite(corrs)]
    return float(np.mean(corrs)) if len(corrs) else 0.0


def _mean_cs_std(mat: np.ndarray, mask_np: np.ndarray | None, s_idx: int, e_idx: int, stride: int = 3) -> float:
    arr = np.nan_to_num(np.asarray(mat, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    s_i = max(0, int(s_idx))
    e_i = min(arr.shape[1], int(e_idx) + 1)
    if arr.shape[0] <= 1:
        return float(np.std(arr[0, s_i:e_i]))
    step = max(1, stride)
    sub = arr[:, s_i:e_i:step]
    m_sub = np.ones_like(sub, dtype=bool) if mask_np is None else np.asarray(mask_np[:, s_i:e_i:step], dtype=bool)
    cnt = m_sub.sum(axis=0)
    ok_cols = cnt >= 2
    if not np.any(ok_cols):
        return 0.0
    m_ok = m_sub[:, ok_cols].astype(np.float64)
    c_ok = cnt[ok_cols].astype(np.float64)
    s_ok = sub[:, ok_cols] * m_ok
    mean = s_ok.sum(axis=0, keepdims=True) / c_ok[None, :]
    var = (((s_ok - mean) * m_ok) ** 2).sum(axis=0) / c_ok
    return float(np.mean(np.sqrt(np.maximum(var, 0.0))))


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
    eval_cache: dict[tuple[int, ...], dict[str, Any]] | None = None,
    cross_seed_bagging: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Anti-clone greedy forward-stepwise Walk-Forward ensemble builder.
    Each candidate dict must have: `tokens`, `arch`, `train_score`, `mat`.
    Never accepts a constant-output formula or a clone, and guards against WF degradation!
    When `cross_seed_bagging=True`, interleaves top candidates across independent seeds to
    reduce single-formula selection variance while keeping signal-clone checks strict.
    """
    evaluated: list[dict[str, Any]] = []
    seen: set[tuple[int, ...]] = set()
    for cand in candidates:
        key = tuple(int(x) for x in cand["tokens"])
        if key in seen:
            continue
        seen.add(key)
        cs_s = _mean_cs_std(cand["mat"], mask_np, wf_s, wf_e)
        if cs_s < min_cs_std:
            continue
        if eval_cache is not None and key in eval_cache:
            ev = eval_cache[key]
        else:
            ev = eval_wf_fn(cand["mat"])
            if eval_cache is not None:
                eval_cache[key] = ev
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
    if cross_seed_bagging:
        # Interleave top candidates across distinct seeds starting from overall best
        by_seed: dict[Any, list[dict[str, Any]]] = {}
        for c in evaluated:
            by_seed.setdefault(c.get("seed", 0), []).append(c)
        seed_order = sorted(by_seed.keys(), key=lambda sd: (by_seed[sd][0]["wf_score"], by_seed[sd][0]["mean_sharpe"]), reverse=True)
        pool: list[dict[str, Any]] = []
        max_len = max(len(v) for v in by_seed.values())
        for r_i in range(max_len):
            for sd in seed_order:
                if r_i < len(by_seed[sd]):
                    pool.append(by_seed[sd][r_i])
    elif min_size > 1:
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
        if cross_seed_bagging and len(chosen) < min_size:
            if not (cand["mean_sharpe"] > -0.10 or cand["mean_sharpe"] >= chosen[0]["mean_sharpe"] - 0.50):
                continue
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
        if cross_seed_bagging:
            tol = max(0.35, 0.25 * abs(best_wf)) if len(chosen) < min_size else max(degrade_tol, 0.03)
        else:
            tol = 0.15 if (len(chosen) < min_size and cand["mean_sharpe"] > 0.0) else degrade_tol
        if float(trial_eval["wf_score"]) >= best_wf - tol:
            chosen.append(cand)
            cur_eval = trial_eval
            if float(trial_eval["wf_score"]) > best_wf:
                best_wf = float(trial_eval["wf_score"])

    cur_eval["quality_gate_passed"] = quality_ok
    return chosen, cur_eval


def evaluate_nested_a_oof(
    pooled_cands: list[dict[str, Any]],
    in_folds: list[dict[str, Any]],
    sim_single_fold_fn: Callable[[np.ndarray, dict[str, Any]], dict[str, Any]],
    combine_fn: Callable[[list[np.ndarray]], np.ndarray],
    mask_np: np.ndarray | None,
    wf_s: int,
    wf_e: int,
    wf_obj_kwargs: dict[str, Any],
    select_kwargs: dict[str, Any],
    bm_fold_navs: list[Any] | None = None,
    min_cs_std: float = 1e-4,
) -> tuple[list[dict[str, Any]], dict[str, Any], list[float], list[float]]:
    """True nested leave-one-fold-out OOF evaluation for Contestant A.

    Precomputes each unique non-constant candidate's per-fold simulation ONCE, then for
    every held-out fold `j`, selects a cross-seed ensemble using ONLY the other K-1 folds
    and measures its blind Sharpe (and excess IR) on fold `j`. Zero fold-j selection bias!
    """
    from core_platform.core_utils.v2_engine import compute_fold_excess_ir

    k_folds = len(in_folds)
    cand_fold_sim: dict[tuple[int, ...], list[dict[str, Any]]] = {}
    for cand in pooled_cands:
        key = tuple(int(x) for x in cand["tokens"])
        if key in cand_fold_sim:
            continue
        if _mean_cs_std(cand["mat"], mask_np, wf_s, wf_e) < min_cs_std:
            continue
        cand_fold_sim[key] = [sim_single_fold_fn(cand["mat"], fd) for fd in in_folds]

    def _agg_from_sims(sims: list[dict[str, Any]], folds_sub: list[dict[str, Any]]) -> dict[str, Any]:
        f_metrics, f_details, rets_parts = [], [], []
        for sv, fd in zip(sims, folds_sub):
            md = sv["metrics"].to_dict()
            f_metrics.append(md)
            f_details.append({
                "name": fd["name"],
                "val_range": f"{fd['val_start_date']}~{fd['val_end_date']}",
                "ai_return": md["total_return"],
                "ai_sharpe": md["sharpe"],
                "ai_turnover": md["ann_turnover"],
            })
            rets_parts.append(sv["nav"].pct_change().fillna(0.0).values)
        agg = compute_wf_objective(f_metrics, **wf_obj_kwargs)
        agg["fold_details"] = f_details
        agg["val_metrics"] = f_metrics[-1] if f_metrics else {}
        agg["val_rets"] = np.concatenate(rets_parts) if rets_parts else np.array([])
        return agg

    def _make_subset_eval(idxs: list[int]) -> tuple[Callable[[np.ndarray], dict[str, Any]], dict[tuple[int, ...], dict[str, Any]]]:
        folds_sub = [in_folds[i] for i in idxs]
        ec: dict[tuple[int, ...], dict[str, Any]] = {}
        for key, sims in cand_fold_sim.items():
            ec[key] = _agg_from_sims([sims[i] for i in idxs], folds_sub)

        def _eval_mat(mat: np.ndarray) -> dict[str, Any]:
            return _agg_from_sims([sim_single_fold_fn(mat, in_folds[i]) for i in idxs], folds_sub)

        return _eval_mat, ec

    sel_kw = dict(select_kwargs)
    sel_kw.pop("eval_cache", None)
    sel_kw.pop("cross_seed_bagging", None)

    all_idxs = list(range(k_folds))
    eval_all, ec_all = _make_subset_eval(all_idxs)
    chosen_a, ev_a = select_diverse_ensemble(
        pooled_cands, eval_all, combine_fn, mask_np, wf_s, wf_e,
        cross_seed_bagging=True, eval_cache=ec_all, **sel_kw,
    )

    nested_sharpes: list[float] = []
    nested_excess_irs: list[float] = []
    if k_folds >= 2 and chosen_a:
        for j in range(k_folds):
            other = [i for i in range(k_folds) if i != j]
            eval_oj, ec_oj = _make_subset_eval(other)
            ch_oj, _ = select_diverse_ensemble(
                pooled_cands, eval_oj, combine_fn, mask_np, wf_s, wf_e,
                cross_seed_bagging=True, eval_cache=ec_oj, **sel_kw,
            )
            if ch_oj:
                mat_oj = combine_fn([x["mat"] for x in ch_oj])
                sim_j = sim_single_fold_fn(mat_oj, in_folds[j])
                nested_sharpes.append(float(sim_j["metrics"].sharpe))
                if bm_fold_navs is not None and j < len(bm_fold_navs):
                    nested_excess_irs.append(compute_fold_excess_ir(sim_j["nav"], bm_fold_navs[j]))
            else:
                nested_sharpes.append(0.0)
                if bm_fold_navs is not None and j < len(bm_fold_navs):
                    nested_excess_irs.append(0.0)
    else:
        nested_sharpes = [float(x) for x in ev_a.get("fold_sharpes", [])]
        if bm_fold_navs is not None and chosen_a:
            mat_all = combine_fn([x["mat"] for x in chosen_a])
            for j in range(k_folds):
                if j < len(bm_fold_navs):
                    sim_j = sim_single_fold_fn(mat_all, in_folds[j])
                    nested_excess_irs.append(compute_fold_excess_ir(sim_j["nav"], bm_fold_navs[j]))

    return chosen_a, ev_a, nested_sharpes, nested_excess_irs


def enrich_fresh_contestant_a(
    chosen_s1: list[dict[str, Any]],
    fresh_cands: list[dict[str, Any]],
    last_fold: dict[str, Any],
    sim_single_fold_fn: Callable[[np.ndarray, dict[str, Any]], dict[str, Any]],
    combine_fn: Callable[[list[np.ndarray]], np.ndarray],
    mask_np: np.ndarray | None,
    max_total: int = 6,
    max_fresh_add: int = 2,
    max_score_corr: float = 0.72,
    min_fresh_sharpe: float = 0.10,
    min_cs_std: float = 1e-4,
) -> list[dict[str, Any]]:
    """Leak-free Stage-2 Contestant A enrichment strictly OOS-validated on `last_fold`.

    `fresh_cands` must come from an RL search strictly `<= last_fold['train_e']` (purged before
    `last_fold['val_s']`), so evaluating on `last_fold` is 100% out-of-sample. Merges up to
    `max_fresh_add` non-clone positive-OOS fresh formulas into `chosen_s1` (capped at `max_total`),
    eliminating 3-year staleness and single-formula (`ens=1`) collapse without peeking at blind tests.
    """
    merged = [dict(x) for x in chosen_s1]
    if not fresh_cands:
        return merged

    vs, ve = int(last_fold["val_s"]), int(last_fold["val_e"])
    existing_keys = {tuple(int(t) for t in x["tokens"]) for x in merged}

    # Baseline OOS Sharpe of Stage-1 ensemble on last_fold
    if merged:
        base_mat = combine_fn([x["mat"] for x in merged])
        cur_sh = float(sim_single_fold_fn(base_mat, last_fold)["metrics"].sharpe)
    else:
        cur_sh = -999.0

    # Deduplicate and score fresh candidates strictly OOS on last_fold
    scored_fresh: list[dict[str, Any]] = []
    seen_fresh: set[tuple[int, ...]] = set()
    for cand in fresh_cands:
        key = tuple(int(t) for t in cand["tokens"])
        if key in existing_keys or key in seen_fresh:
            continue
        seen_fresh.add(key)
        if _mean_cs_std(cand["mat"], mask_np, vs, ve) < min_cs_std:
            continue
        sim_c = sim_single_fold_fn(cand["mat"], last_fold)
        md_c = sim_c["metrics"].to_dict()
        sh_c = float(md_c.get("sharpe", -999.0))
        if np.isfinite(sh_c) and sh_c >= min_fresh_sharpe:
            item = dict(cand)
            item["val_metrics"] = md_c
            item["_last_fold_sharpe"] = sh_c
            item["stage"] = "fresh_refit"
            scored_fresh.append(item)

    scored_fresh.sort(key=lambda x: (x["_last_fold_sharpe"], float(x.get("train_score", 0.0))), reverse=True)

    added = 0
    for cand in scored_fresh:
        if added >= max_fresh_add or len(merged) >= max_total:
            break
        is_clone = False
        for prev in merged:
            sc_c = score_matrix_corr(cand["mat"], prev["mat"], mask_np, vs, ve)
            if abs(sc_c) > max_score_corr:
                is_clone = True
                break
        if is_clone:
            continue
        trial_list = merged + [cand]
        trial_mat = combine_fn([x["mat"] for x in trial_list])
        trial_sh = float(sim_single_fold_fn(trial_mat, last_fold)["metrics"].sharpe)
        tol = 0.15 if (len(merged) < 2 and trial_sh > 0.0) else 0.05
        if trial_sh >= cur_sh - tol:
            merged.append(cand)
            added += 1
            if trial_sh > cur_sh:
                cur_sh = trial_sh

    for item in merged:
        item.pop("_last_fold_sharpe", None)
    return merged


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
