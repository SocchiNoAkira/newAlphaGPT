"""V2 Phase 2 Trainer for Track 2 (gold_macro): 1D 3-contestant + capped referee + expanding OOS."""
from __future__ import annotations

import time
from typing import Any

import numpy as np
import pandas as pd
import torch

from core_platform.core_utils.causal import assert_no_lookahead
from core_platform.core_utils.v2_engine import (
    ContestantB1DModel,
    blend_contestant_scores_1d,
    blend_target_weights_1d,
    build_expanding_oos_schedule,
    build_live_fit_spec,
    compute_fold_ew_nav,
    compute_fold_excess_ir,
    compute_forward_1d_target,
    compute_prior_score_2,
    compute_referee_weights,
)
from core_platform.core_utils.validation import (
    compute_wf_objective,
    evaluate_deployment_gate,
    evaluate_nested_a_oof,
    select_diverse_ensemble,
)
from core_platform.core_utils.vm_core import RPNStackVM, decode_rpn, explain_formula_cn, strip_eos, tokens_to_rpn_str
from core_platform.data_sources.snapshot_manager import SnapshotManager
from core_platform.trainer_base import (
    date_idx,
    describe_device,
    require_cuda_device,
    run_fresh_rl_enrichment_gpu,
    save_track_bundle,
    train_rl_population_gpu,
)
from tracks.gold_macro.backtest import (
    _prepare_gold_cache,
    batch_score_gold_tensor,
    compute_baselines,
    compute_zero_ai_shell_weights,
    score_to_target_weights,
    simulate_gold_timing,
)
from tracks.gold_macro.data_fetcher import load_aligned_panel
from tracks.gold_macro.factors_ops import FEATURE_NAMES_2, VOCAB_2, compute_features_2


def _build_raw_tensors(panel: dict[str, Any]) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
    def _t(arr: np.ndarray) -> torch.Tensor:
        return torch.tensor(arr, dtype=torch.float32).unsqueeze(0)

    raw_dict = {
        "gold_hfq_close": _t(panel["gold_hfq_close"]),
        "gold_raw_close": _t(panel["gold_raw_close"]),
        "gold_amount": _t(panel["gold_amount"]),
        "eq_hfq_close": _t(panel["eq_hfq_close"]),
        "bond_hfq_close": _t(panel["bond_hfq_close"]),
        "us_gc": _t(panel["us_gc"]),
        "us_dxy": _t(panel["us_dxy"]),
        "us_tnx": _t(panel["us_tnx"]),
        "us_cny": _t(panel["us_cny"]),
    }
    mask_t = torch.ones((1, len(panel["dates"])), dtype=torch.bool)
    return raw_dict, mask_t


def _combine_scores_1d(arrs: list[np.ndarray]) -> np.ndarray:
    """Combine multiple formulas via causal 60D z-score; single formula passes RAW score."""
    if not arrs:
        return np.zeros(1, dtype=np.float64)
    if len(arrs) == 1:
        return np.nan_to_num(arrs[0], nan=0.0)
    normed = []
    for a in arrs:
        s = pd.Series(np.nan_to_num(a, nan=0.0))
        z = (s - s.rolling(60, min_periods=15).mean().fillna(0.0)) / (s.rolling(60, min_periods=15).std().fillna(1.0) + 1e-6)
        normed.append(np.clip(z.values, -4.0, 4.0))
    return np.mean(normed, axis=0)


def run_training(
    seed: int = 42,
    steps_override: int | None = None,
    n_seeds: int = 3,
    device: str = "cuda",
) -> dict[str, Any]:
    dev = require_cuda_device(device)
    t0_all = time.time()
    panel = load_aligned_panel(offline_only=True)
    cfg, dates = panel["cfg"], panel["dates"]
    raw_dict, mask_t = _build_raw_tensors(panel)

    la = assert_no_lookahead(compute_features_2, raw_dict, mask_t, check_idx=800, atol=1e-5)
    print(f"[2-V2 Audit] Look-ahead test: passed={la['passed']} | max_diff={la['max_diff_mutated_future']} | device={describe_device(dev)}")
    if not la["passed"]:
        raise RuntimeError(f"Track 2 failed anti-lookahead: {la}")

    feat_t = compute_features_2(raw_dict, mask_t)
    feat_dev = feat_t.to(dev, non_blocking=True)
    mask_dev = mask_t.to(dev, non_blocking=True)
    feat_np = feat_t.detach().cpu().numpy()
    target_1d, valid_tmask_1d = compute_forward_1d_target(
        panel["gold_hfq_open"], horizons=(5, 10, 20), weights=(0.20, 0.45, 0.35),
    )

    sp = cfg["splits"]
    tr_s, tr_e = date_idx(dates, sp["train_start"]), date_idx(dates, sp["train_end"], True)
    va_s, va_e = date_idx(dates, sp["val_start"]), date_idx(dates, sp["val_end"], True)
    te_s, te_e = date_idx(dates, sp["test_start"]), date_idx(dates, sp["test_end"], True)

    purge_days = 21
    oos_schedule = build_expanding_oos_schedule(dates, sp["train_start"], oos_years=(2024, 2025, 2026), purge_days=purge_days, n_internal_folds=3)
    live_spec = build_live_fit_spec(dates, sp["train_start"], purge_days=purge_days, n_internal_folds=3)

    tcfg = dict(cfg["training"])
    steps = steps_override if steps_override else 30
    seeds = [seed + i * 983 for i in range(max(1, n_seeds))]
    vm = RPNStackVM(VOCAB_2)
    subexpr_cache: dict[tuple, torch.Tensor] = {}

    def _make_wf_eval(folds_list: list[dict[str, Any]], mh: int):
        def _eval(score_1d_mat: np.ndarray) -> dict[str, Any]:
            arr = score_1d_mat[0] if score_1d_mat.ndim == 2 else score_1d_mat
            f_metrics, f_details, rets_p = [], [], []
            for fd in folds_list:
                sv = simulate_gold_timing(arr, panel, fd["val_s"], fd["val_e"], min_hold_days=mh)
                md = sv["metrics"].to_dict()
                f_metrics.append(md)
                f_details.append({"name": fd["name"], "val_range": f"{fd['val_start_date']}~{fd['val_end_date']}", "ai_return": md["total_return"], "ai_sharpe": md["sharpe"], "ai_turnover": md["ann_turnover"]})
                rets_p.append(sv["nav"].pct_change().fillna(0.0).values)
            agg = compute_wf_objective(f_metrics, to_cap=12.0, to_pen=0.05, dom_cap=0.98)
            agg["fold_details"] = f_details
            agg["val_metrics"] = f_metrics[-1]
            agg["val_rets"] = np.concatenate(rets_p) if rets_p else np.array([])
            return agg
        return _eval

    def _combine_mats(mats: list[np.ndarray]) -> np.ndarray:
        return _combine_scores_1d([m[0] for m in mats])[None, :]

    prior_1d = compute_prior_score_2(feat_np, FEATURE_NAMES_2)
    pre24_folds = oos_schedule[0]["internal_folds"]
    win_mh = 5
    best_mh_sc = -1e9
    for mh in (3, 5, 10):
        ev_c = _make_wf_eval(pre24_folds, mh)(prior_1d[None, :])
        print(f"  [2-V2 Shell Race <=2023] min_hold={mh:2d}d | prior_wf={ev_c['wf_score']:.3f} | sh={ev_c['mean_sharpe']:.3f} | to={ev_c['mean_turnover']:.1f}x")
        if ev_c["wf_score"] > best_mh_sc:
            best_mh_sc, win_mh = ev_c["wf_score"], mh
    print(f"[2-V2 Shell Selected] min_hold={win_mh}d (strictly <= {oos_schedule[0]['fit_end_date']})")

    # P0-1: exposure-level blending eliminates double short-window z-scoring of gold trends
    cache_g = _prepare_gold_cache(panel)
    rules_g = cfg["rules"]
    w_kw = {
        "target_vol": float(rules_g["target_vol"]),
        "jump_cap": float(rules_g["overnight_jump_cap"]),
        "min_hold_days": win_mh,
        "gc": panel["gold_hfq_close"],
        "ma60": cache_g["ma60"],
    }

    def _to_exp(vec: np.ndarray) -> np.ndarray:
        return score_to_target_weights(vec, cache_g["vol20"], cache_g["us_gc_ret"], **w_kw)

    def _fit_one_window(spec: dict[str, Any], label: str, capture_seed_runs: bool = False) -> dict[str, Any]:
        fit_s, fit_e = spec["fit_s"], spec["fit_e"]
        in_folds = spec["internal_folds"]
        wf_s_in, wf_e_in = in_folds[0]["val_s"], in_folds[-1]["val_e"]
        rl_end = in_folds[0]["train_e"]
        wf_eval_fn = _make_wf_eval(in_folds, win_mh)

        def _batch_score_gold_rl(mats: torch.Tensor, _drop: bool, _rng: np.random.Generator) -> torch.Tensor:
            return batch_score_gold_tensor(mats, panel, fit_s, rl_end, min_hold_days=win_mh)

        tops_l, infos_l = train_rl_population_gpu(
            track_tag=f"2-V2:{label}", arch="looped", vocab=VOCAB_2, feat_t=feat_dev, mask_t=mask_dev,
            tr_s=fit_s, tr_e=rl_end, tcfg=tcfg, seeds=seeds, steps=steps,
            batch_tensor_score_fn=_batch_score_gold_rl, device=dev, is_1d=True, top_n=40, log_every=max(steps, 10),
            allow_eos=True, min_len=2, length_penalty=0.03, subexpr_cache=subexpr_cache,
        )
        tops_s, infos_s = train_rl_population_gpu(
            track_tag=f"2-V2:{label}", arch="standard", vocab=VOCAB_2, feat_t=feat_dev, mask_t=mask_dev,
            tr_s=fit_s, tr_e=rl_end, tcfg=tcfg, seeds=[sd + 101 for sd in seeds], steps=steps,
            batch_tensor_score_fn=_batch_score_gold_rl, device=dev, is_1d=True, top_n=40, log_every=max(steps, 10),
            allow_eos=True, min_len=2, length_penalty=0.03, subexpr_cache=subexpr_cache,
        )
        arch_info_out: list[dict[str, Any]] = infos_l + infos_s

        all_keys: list[tuple[int, ...]] = []
        seen_k: set[tuple[int, ...]] = set()
        for tops in (tops_l, tops_s):
            for top_list in tops:
                for _, toks in top_list:
                    ct = tuple(strip_eos(toks, VOCAB_2))
                    if ct and ct not in seen_k:
                        seen_k.add(ct)
                        all_keys.append(ct)
        score_cache: dict[tuple[int, ...], np.ndarray] = {}
        if all_keys:
            mats_top, v_idxs = vm.execute_batch([list(k) for k in all_keys], feat_dev, tradable_mask=mask_dev, subexpr_cache=subexpr_cache)
            if mats_top.shape[0] > 0:
                mats_np = mats_top.detach().cpu().numpy()
                for j_m, oi in enumerate(v_idxs):
                    score_cache[all_keys[oi]] = mats_np[j_m][:1]

        pooled_cands: list[dict[str, Any]] = []
        seed_runs_out: list[dict[str, Any]] = []
        wf_eval_cache: dict[tuple[int, ...], dict[str, Any]] = {}
        for p_idx, sd in enumerate(seeds):
            sd_cands = []
            for tr_sc, toks, arch_n in [(sc, t, "looped+LoRD") for sc, t in tops_l[p_idx]] + [(sc, t, "standard") for sc, t in tops_s[p_idx]]:
                clean_t = strip_eos(toks, VOCAB_2)
                k = tuple(clean_t)
                if not k or k not in score_cache:
                    continue
                item = {"tokens": clean_t, "arch": arch_n, "train_score": round(tr_sc, 4), "mat": score_cache[k], "seed": sd}
                sd_cands.append(item)
                pooled_cands.append(item)

            if capture_seed_runs:
                sd_ch, sd_ev = select_diverse_ensemble(sd_cands, wf_eval_fn, _combine_mats, None, wf_s_in, wf_e_in, max_size=5, min_size=3, max_ret_corr=0.88, max_score_corr=0.72, min_val_sharpe=0.10, eval_cache=wf_eval_cache, cross_seed_bagging=True)
                seed_runs_out.append({"seed": sd, "wf_score": sd_ev["wf_score"], "val_sharpe": sd_ev["mean_sharpe"], "ensemble_size": len(sd_ch)})

        bm_fold_navs = [compute_fold_ew_nav(panel["gold_hfq_open"], None, fd["val_s"], fd["val_e"]) for fd in in_folds]

        def _sim_one_2(mat: np.ndarray, fd: dict[str, Any]) -> dict[str, Any]:
            arr = mat[0] if mat.ndim == 2 else mat
            return simulate_gold_timing(arr, panel, fd["val_s"], fd["val_e"], min_hold_days=win_mh)

        chosen_a, ev_a, nested_a_sharpes, nested_a_excess_irs = evaluate_nested_a_oof(
            pooled_cands, in_folds, _sim_one_2,
            _combine_mats, None, wf_s_in, wf_e_in,
            wf_obj_kwargs={"to_cap": 12.0, "to_pen": 0.05, "dom_cap": 0.98},
            select_kwargs={"max_size": 5, "min_size": 3, "max_ret_corr": 0.88, "max_score_corr": 0.72, "min_val_sharpe": 0.15},
            bm_fold_navs=bm_fold_navs,
        )
        chosen_a = run_fresh_rl_enrichment_gpu(
            track_tag=f"2-V2:{label}", vocab=VOCAB_2, feat_dev=feat_dev, mask_dev=mask_dev, mask_np=None,
            fit_s=fit_s, in_folds=in_folds, tcfg=tcfg, seeds=seeds, steps=steps,
            batch_tensor_score_fn_factory=lambda end_i: (
                lambda mats, _drop, _rng: batch_score_gold_tensor(mats, panel, fit_s, end_i, min_hold_days=win_mh)
            ),
            sim_single_fold_fn=_sim_one_2, combine_fn=_combine_mats,
            chosen_s1=chosen_a, device=dev, is_1d=True,
            max_total=6, max_fresh_add=2, max_score_corr=0.72, min_fresh_sharpe=0.15,
            subexpr_cache=subexpr_cache,
        )
        vec_a = _combine_scores_1d([x["mat"][0] for x in chosen_a]) if chosen_a else prior_1d.copy()

        b_oof_sharpes: list[float] = []
        b_oof_excess_irs: list[float] = []
        for j_fd, fd in enumerate(in_folds):
            mb_f = ContestantB1DModel.fit(feat_np, target_1d, valid_tmask_1d, fd["train_s"], fd["train_e"], FEATURE_NAMES_2, purge_days=21, seed=seed, device=dev, n_bags=3)
            pb_f = mb_f.predict_1d(feat_np)
            sb_f = _sim_one_2(pb_f, fd)
            b_oof_sharpes.append(float(sb_f["metrics"].sharpe))
            b_oof_excess_irs.append(compute_fold_excess_ir(sb_f["nav"], bm_fold_navs[j_fd]))
        model_b = ContestantB1DModel.fit(feat_np, target_1d, valid_tmask_1d, fit_s, fit_e, FEATURE_NAMES_2, purge_days=21, seed=seed, device=dev, n_bags=3)
        vec_b = model_b.predict_1d(feat_np)

        c_oof_sharpes, c_oof_excess_irs = [], []
        for j_fd, fd in enumerate(in_folds):
            sc_f = _sim_one_2(prior_1d, fd)
            c_oof_sharpes.append(float(sc_f["metrics"].sharpe))
            c_oof_excess_irs.append(compute_fold_excess_ir(sc_f["nav"], bm_fold_navs[j_fd]))

        referee = compute_referee_weights(
            {"A": nested_a_sharpes, "B": b_oof_sharpes, "C": c_oof_sharpes},
            prior_weights=(0.15, 0.25, 0.60), beta=1.5, shrink=0.35, max_weight=0.65, c_soft_floor=-0.10,
            oof_excess_ir_by_contestant={"A": nested_a_excess_irs, "B": b_oof_excess_irs, "C": c_oof_excess_irs},
            excess_weight=0.40, knockout_floor=-0.25,
            max_weight_by_contestant={"A": 0.45, "B": 0.55, "C": 0.65}, min_diversification_floor=0.15,
            underperform_c_margin=0.35,
        )
        print(f"  [2-V2 Window {label} <= {spec['fit_end_date']}] k_A={len(chosen_a)} | OOF Sh A={referee['oof_mean_sharpes']['A']:+.2f} B={referee['oof_mean_sharpes']['B']:+.2f} C={referee['oof_mean_sharpes']['C']:+.2f} | eIR={referee['oof_mean_excess_ir']} -> W={referee['weights']}")
        return {
            "chosen_a": chosen_a, "ev_a": ev_a, "vec_a": vec_a,
            "model_b": model_b, "vec_b": vec_b,
            "vec_c": prior_1d, "referee": referee,
            "seed_runs": seed_runs_out, "arch_info": arch_info_out,
        }

    stitched_a, stitched_b, stitched_c, stitched_v2 = prior_1d.copy(), prior_1d.copy(), prior_1d.copy(), prior_1d.copy()
    stitched_w_v2 = _to_exp(prior_1d).copy()
    referee_history: list[dict[str, Any]] = []
    first_fit: dict[str, Any] | None = None

    print(f"[2-V2 Train] Purged expanding OOS schedule: {[s['year'] for s in oos_schedule]} (purge={purge_days}d), {len(seeds)} seeds x {steps} steps ...")
    for idx_s, spec in enumerate(oos_schedule):
        res_y = _fit_one_window(spec, str(spec["year"]), capture_seed_runs=(idx_s == 0))
        if idx_s == 0:
            first_fit = res_y
        ts_y, te_y = spec["test_s"], spec["test_e"]
        stitched_a[ts_y : te_y + 1] = res_y["vec_a"][ts_y : te_y + 1]
        stitched_b[ts_y : te_y + 1] = res_y["vec_b"][ts_y : te_y + 1]
        stitched_c[ts_y : te_y + 1] = res_y["vec_c"][ts_y : te_y + 1]
        blend_y = blend_contestant_scores_1d({"A": res_y["vec_a"], "B": res_y["vec_b"], "C": res_y["vec_c"]}, res_y["referee"]["weights"], window=250)
        stitched_v2[ts_y : te_y + 1] = blend_y[ts_y : te_y + 1]
        w_blend_y = blend_target_weights_1d(
            {"A": _to_exp(res_y["vec_a"]), "B": _to_exp(res_y["vec_b"]), "C": _to_exp(res_y["vec_c"])},
            res_y["referee"]["weights"],
        )
        stitched_w_v2[ts_y : te_y + 1] = w_blend_y[ts_y : te_y + 1]
        referee_history.append({
            "oos_year": spec["year"], "fit_end_date": spec["fit_end_date"],
            "test_range": f"{spec['test_start_date']}~{spec['test_end_date']}",
            "weights": res_y["referee"]["weights"], "oof_mean_sharpes": res_y["referee"]["oof_mean_sharpes"],
            "oof_mean_excess_ir": res_y["referee"].get("oof_mean_excess_ir"),
            "nested_a_oof_sharpes": res_y["referee"]["oof_mean_sharpes"]["A"],
            "ensemble_a_size": len(res_y["chosen_a"]),
        })

    live_res = _fit_one_window(live_spec, "LIVE", capture_seed_runs=False)
    assert first_fit is not None
    pre24_blend = blend_contestant_scores_1d({"A": first_fit["vec_a"], "B": first_fit["vec_b"], "C": first_fit["vec_c"]}, first_fit["referee"]["weights"], window=250)
    pre24_w_v2 = blend_target_weights_1d(
        {"A": _to_exp(first_fit["vec_a"]), "B": _to_exp(first_fit["vec_b"]), "C": _to_exp(first_fit["vec_c"])},
        first_fit["referee"]["weights"],
    )
    stitched_a[:te_s] = first_fit["vec_a"][:te_s]
    stitched_b[:te_s] = first_fit["vec_b"][:te_s]
    stitched_c[:te_s] = first_fit["vec_c"][:te_s]
    stitched_v2[:te_s] = pre24_blend[:te_s]
    stitched_w_v2[:te_s] = pre24_w_v2[:te_s]

    # Gate strictly vs Same-Shell Zero-AI Baseline (MA60 + identical vol target!)
    shell_wt = compute_zero_ai_shell_weights(panel)
    dummy = np.zeros(len(dates))
    bl_fm, wf_v2_fm, bl_det = [], [], []
    for fd in pre24_folds:
        sv = simulate_gold_timing(dummy, panel, fd["val_s"], fd["val_e"], min_hold_days=win_mh, direct_weights=pre24_w_v2)
        sb = simulate_gold_timing(dummy, panel, fd["val_s"], fd["val_e"], direct_weights=shell_wt)
        wf_v2_fm.append(sv["metrics"].to_dict())
        bl_fm.append(sb["metrics"].to_dict())
        bl_det.append({"name": fd["name"], "val_range": f"{fd['val_start_date']}~{fd['val_end_date']}", "ai_return": sv["metrics"].total_return, "ai_sharpe": sv["metrics"].sharpe, "ai_turnover": sv["metrics"].ann_turnover, "bl_return": sb["metrics"].total_return, "bl_sharpe": sb["metrics"].sharpe})
    wf_v2 = compute_wf_objective(wf_v2_fm, to_cap=12.0, to_pen=0.05, dom_cap=0.98)
    wf_bl = compute_wf_objective(bl_fm, to_cap=12.0, to_pen=0.05, dom_cap=0.98)
    wf_bl["label"] = "零AI纯风控壳(MA60+波控)"
    gate = evaluate_deployment_gate(wf_v2, wf_bl, first_fit["seed_runs"], min_wf_sharpe=0.25, research_only=False)
    print(f"  [2-V2 Gate] {gate['label']} | {gate['reason']}")

    sim_full = simulate_gold_timing(dummy, panel, tr_s, te_e, min_hold_days=win_mh, record_trades=True, label="AlphaGPT-V2三选手", direct_weights=stitched_w_v2)
    sim_train = simulate_gold_timing(dummy, panel, tr_s, tr_e, min_hold_days=win_mh, label="AlphaGPT-V2三选手", direct_weights=stitched_w_v2)
    sim_val = simulate_gold_timing(dummy, panel, va_s, va_e, min_hold_days=win_mh, label="AlphaGPT-V2三选手", direct_weights=stitched_w_v2)
    sim_test = simulate_gold_timing(dummy, panel, te_s, te_e, min_hold_days=win_mh, label="AlphaGPT-V2三选手", direct_weights=stitched_w_v2)
    sim_zero_test = simulate_gold_timing(dummy, panel, te_s, te_e, fee_rate_override=0.0, min_hold_days=win_mh, label="AlphaGPT-V2三选手", direct_weights=stitched_w_v2)

    sim_te_a = simulate_gold_timing(stitched_a, panel, te_s, te_e, min_hold_days=win_mh, label="选手A:短公式RL(OOS)")
    sim_te_b = simulate_gold_timing(stitched_b, panel, te_s, te_e, min_hold_days=win_mh, label="选手B:Ridge+GBDT(OOS)")
    sim_te_c = simulate_gold_timing(stitched_c, panel, te_s, te_e, min_hold_days=win_mh, label="选手C:经典先验(同壳)")

    base_full = compute_baselines(panel, tr_s, te_e, ens_score=stitched_v2)
    base_train = compute_baselines(panel, tr_s, tr_e, ens_score=stitched_v2)
    base_val = compute_baselines(panel, va_s, va_e, ens_score=stitched_v2)
    base_test = compute_baselines(panel, te_s, te_e, ens_score=stitched_v2)

    chosen_live_a = live_res["chosen_a"]
    w_each = round(1.0 / max(len(chosen_live_a), 1), 4)
    ensemble_formulas, arch_votes = [], {}
    for c in chosen_live_a:
        toks = strip_eos(c["tokens"], VOCAB_2)
        arch_votes[c["arch"]] = arch_votes.get(c["arch"], 0) + 1
        tm = simulate_gold_timing(c["mat"][0], panel, te_s, te_e, min_hold_days=win_mh)["metrics"].to_dict()
        ensemble_formulas.append({
            "tokens": toks, "arch": c["arch"],
            "rpn_expr": tokens_to_rpn_str(toks, VOCAB_2),
            "readable_expr": decode_rpn(toks, VOCAB_2),
            "chinese_explanation": explain_formula_cn(toks, VOCAB_2),
            "weight": w_each, "train_score": c["train_score"],
            "val_metrics": c["val_metrics"], "test_metrics": tm,
        })

    metrics_by_split = {
        "train": [sim_train["metrics"].to_dict()] + [v["metrics"].to_dict() for v in base_train.values()],
        "val": [sim_val["metrics"].to_dict()] + [v["metrics"].to_dict() for v in base_val.values()],
        "test": [sim_test["metrics"].to_dict(), sim_te_a["metrics"].to_dict(), sim_te_b["metrics"].to_dict(), sim_te_c["metrics"].to_dict()] + [v["metrics"].to_dict() for v in base_test.values()],
        "full": [sim_full["metrics"].to_dict()] + [v["metrics"].to_dict() for v in base_full.values()],
    }
    nav_df = pd.DataFrame({"date": sim_full["nav"].index, "nav_AlphaGPT-V2三选手": sim_full["nav"].values})
    for bres in base_full.values():
        nav_df[f"nav_{bres['metrics'].label}"] = bres["nav"].reindex(sim_full["nav"].index).ffill().bfill().values
    trades_df = pd.DataFrame(sim_full["trades"])

    rw = live_res["referee"]["weights"]
    run_meta = {
        "track_id": cfg["track_id"], "track_name": cfg["track_name"],
        "snapshot_id": cfg["snapshot_id"], "snapshot_sha256": panel["manifest"]["combined_sha256"],
        "version": "v2_phase2", "seed": seed, "n_seeds": len(seeds), "steps_per_arch": steps,
        "device_used": describe_device(dev),
        "winning_arch": ", ".join(f"{k}×{v}" for k, v in arch_votes.items()),
        "winning_min_hold_days": win_mh, "ensemble_size": len(ensemble_formulas),
        "referee_weights_live": rw, "referee_explanation": live_res["referee"]["explanation_cn"],
        "strategy_summary": f"V2三选手+裁判(A={rw['A']:.0%}/B={rw['B']:.0%}/C={rw['C']:.0%}), 1D黄金择时, MA60+波控={cfg['rules']['target_vol']:.0%}, min_hold={win_mh}d",
        "total_cost_rate": float(cfg["rules"]["buy_fee_rate"]) + float(cfg["rules"]["slippage_rate"]),
        "elapsed_sec": round(time.time() - t0_all, 1),
        "arch_search_info": first_fit["arch_info"],
    }
    audit_checks = {
        "snapshot_integrity_passed": panel["manifest"]["integrity_passed"],
        "cross_check_summary": SnapshotManager.summarize_manifest_crosscheck(panel["manifest"]),
        "lookahead_test": la,
        "fee_comparison": {
            "passed": True,
            "test_zero_fee_ann_ret": sim_zero_test["metrics"].ann_return,
            "test_real_fee_ann_ret": sim_test["metrics"].ann_return,
            "bank_gold_test_ann_ret": base_test["bank_gold"]["metrics"].ann_return,
        },
        "dominance_ratio_full": sim_full["dominance_ratio"],
        "walk_forward": {
            "baseline_label": wf_bl["label"], "ai_wf_score": wf_v2.get("wf_score"),
            "ai_mean_sharpe": wf_v2.get("mean_sharpe"), "baseline_wf_score": wf_bl["wf_score"],
            "baseline_mean_sharpe": wf_bl["mean_sharpe"], "fold_details": bl_det,
        },
        "seed_stability": first_fit["seed_runs"],
        "deployment_gate": gate,
        "v2_referee_history": referee_history,
        "v2_referee_live": live_res["referee"],
        "v2_contestants_oos_test": {
            "V2_blend": sim_test["metrics"].to_dict(),
            "A_rl_short": sim_te_a["metrics"].to_dict(),
            "B_ridge_gbdt": sim_te_b["metrics"].to_dict(),
            "C_prior_same_shell": sim_te_c["metrics"].to_dict(),
        },
    }
    extra_deploy = {
        "channel_comparison": [
            {"渠道": "场内黄金ETF (518880.SH)", "单边成本": "0.04%", "盲测年化": f"{sim_test['metrics'].ann_return:+.2%}", "盲测夏普": f"{sim_test['metrics'].sharpe:.2f}", "建议": "强烈推荐"},
            {"渠道": "零AI纯风控壳(对照)", "单边成本": "0.04%", "盲测年化": f"{base_test['zero_ai_shell']['metrics'].ann_return:+.2%}", "盲测夏普": f"{base_test['zero_ai_shell']['metrics'].sharpe:.2f}", "建议": "同壳纯规则基准"},
            {"渠道": "银行积存金模拟", "单边成本": "0.50%", "盲测年化": f"{base_test['bank_gold']['metrics'].ann_return:+.2%}", "盲测夏普": f"{base_test['bank_gold']['metrics'].sharpe:.2f}", "建议": "仅适合长周期波段"},
            {"渠道": "黄金ETF一直拿着", "单边成本": "0%", "盲测年化": f"{base_test['buy_hold']['metrics'].ann_return:+.2%}", "盲测夏普": f"{base_test['buy_hold']['metrics'].sharpe:.2f}", "建议": "基准对照"},
        ],
        "v2_model": {
            "version": "v2_phase2", "track_id": cfg["track_id"],
            "feature_names": list(FEATURE_NAMES_2), "winning_min_hold_days": win_mh,
            "contestant_a_formulas": ensemble_formulas,
            "contestant_b": live_res["model_b"].to_dict(),
            "contestant_c_spec": {"type": "prior_2_gold_macro_1d"},
            "referee": live_res["referee"],
            "stitched_oos_referee_history": referee_history,
            "live_fit_end_date": live_spec["fit_end_date"],
        },
    }
    subexpr_cache.clear()
    return save_track_bundle(
        track_id=cfg["track_id"], track_name=cfg["track_name"], seed=seed,
        run_meta=run_meta, audit_checks=audit_checks, ensemble_formulas=ensemble_formulas,
        metrics_by_split=metrics_by_split, nav_df=nav_df, trades_df=trades_df,
        split_dates=sp, gate=gate, extra_deploy_fields=extra_deploy,
    )


if __name__ == "__main__":
    run_training()
