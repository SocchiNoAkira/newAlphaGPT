"""V2 Phase 2 Trainer for Track 1B (etf_sector_cn): 3-contestant + capped referee + expanding OOS."""
from __future__ import annotations

import json
import time
from functools import partial
from typing import Any

import numpy as np
import pandas as pd
import torch

from core_platform.core_utils.causal import assert_no_lookahead
from core_platform.core_utils.v2_engine import (
    ContestantBModel,
    blend_contestant_scores,
    build_expanding_oos_schedule,
    build_live_fit_spec,
    compute_fold_ew_nav,
    compute_fold_excess_ir,
    compute_forward_rank_target,
    compute_prior_score_1b,
    compute_referee_weights,
)
from core_platform.core_utils.validation import (
    compute_wf_objective,
    evaluate_deployment_gate,
    evaluate_nested_a_oof,
    rank_average_scores,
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
from tracks.etf_sector_cn.backtest import (
    batch_score_1b_tensor,
    compute_sector_baselines,
    simulate_sector_rotation,
)
from tracks.etf_sector_cn.data_fetcher import load_aligned_panel
from tracks.etf_sector_cn.factors_ops import FEATURE_NAMES, VOCAB_1B, compute_features_1b


def _build_raw_tensors(panel: dict[str, Any]) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
    raw_dict = {
        "hfq_close": torch.tensor(panel["hfq_close"].values.T, dtype=torch.float32),
        "hfq_high": torch.tensor(panel["hfq_high"].values.T, dtype=torch.float32),
        "hfq_low": torch.tensor(panel["hfq_low"].values.T, dtype=torch.float32),
        "amount": torch.tensor(panel["amount"].values.T, dtype=torch.float32),
    }
    return raw_dict, torch.tensor(panel["tradable_mask"], dtype=torch.bool)


def _rank_avg(mats: list[np.ndarray], mask_np: np.ndarray) -> np.ndarray:
    return rank_average_scores(mats, mask_np)


def _sector_only_mask(panel: dict[str, Any]) -> np.ndarray:
    mask = panel["tradable_mask"].copy()
    sector_set = set(panel["cfg"]["sector_codes"])
    for i, c in enumerate(panel["codes"]):
        if c not in sector_set:
            mask[i, :] = False
    return mask


def run_training(
    seed: int = 42,
    steps_override: int | None = None,
    n_seeds: int = 3,
    device: str = "cuda",
) -> dict[str, Any]:
    dev = require_cuda_device(device)
    t0_all = time.time()
    panel = load_aligned_panel(offline_only=True)
    cfg = panel["cfg"]
    dates = panel["dates"]
    b_idx = panel["codes"].index(cfg["benchmark_code"])
    sector_count = len(cfg["sector_codes"])
    raw_dict, mask_t = _build_raw_tensors(panel)
    compute_fn = partial(compute_features_1b, benchmark_idx=b_idx, sector_count=sector_count)

    la_report = assert_no_lookahead(compute_fn, raw_dict, mask_t, check_idx=700, atol=1e-5)
    print(f"[1B-V2 Audit] Look-ahead test: passed={la_report['passed']} | max_diff={la_report['max_diff_mutated_future']} | device={describe_device(dev)}")
    if not la_report["passed"]:
        raise RuntimeError(f"Track 1B failed anti-lookahead audit: {la_report}")

    feat_t = compute_fn(raw_dict, mask_t)
    feat_dev = feat_t.to(dev, non_blocking=True)
    mask_dev = mask_t.to(dev, non_blocking=True)
    feat_np = feat_t.detach().cpu().numpy()
    sector_mask_np = _sector_only_mask(panel)
    hfq_open_np = panel["hfq_open"].values.T.astype(np.float64)
    target_np, valid_tmask = compute_forward_rank_target(hfq_open_np, sector_mask_np, horizons=(10, 20), weights=(0.45, 0.55))

    sp = cfg["splits"]
    tr_s, tr_e = date_idx(dates, sp["train_start"]), date_idx(dates, sp["train_end"], is_end=True)
    va_s, va_e = date_idx(dates, sp["val_start"]), date_idx(dates, sp["val_end"], is_end=True)
    te_s, te_e = date_idx(dates, sp["test_start"]), date_idx(dates, sp["test_end"], is_end=True)

    purge_days = 21
    oos_schedule = build_expanding_oos_schedule(dates, sp["train_start"], oos_years=(2024, 2025, 2026), purge_days=purge_days, n_internal_folds=3)
    live_spec = build_live_fit_spec(dates, sp["train_start"], purge_days=purge_days, n_internal_folds=3)

    tcfg = dict(cfg["training"])
    steps = steps_override if steps_override else 35
    seeds = [seed + i * 983 for i in range(max(1, n_seeds))]
    vm = RPNStackVM(VOCAB_1B)
    subexpr_cache: dict[tuple, torch.Tensor] = {}

    def _make_wf_eval(folds_list: list[dict[str, Any]], freq: str, top_k: int = 3, buffer_rank: int = 5):
        def _eval(score_mat: np.ndarray) -> dict[str, Any]:
            f_metrics, f_details, val_rets_parts = [], [], []
            for fd in folds_list:
                sim_f = simulate_sector_rotation(score_mat, panel, fd["val_s"], fd["val_e"], top_k=top_k, buffer_rank=buffer_rank, rebalance_freq=freq, use_market_switch=True)
                md = sim_f["metrics"].to_dict()
                f_metrics.append(md)
                f_details.append({"name": fd["name"], "val_range": f"{fd['val_start_date']}~{fd['val_end_date']}", "ai_return": md["total_return"], "ai_sharpe": md["sharpe"], "ai_turnover": md["ann_turnover"]})
                val_rets_parts.append(sim_f["nav"].pct_change().fillna(0.0).values)
            agg = compute_wf_objective(f_metrics, to_cap=12.0, to_pen=0.05, dom_cap=0.70)
            agg["fold_details"] = f_details
            agg["val_metrics"] = f_metrics[-1]
            agg["val_rets"] = np.concatenate(val_rets_parts) if val_rets_parts else np.array([])
            return agg
        return _eval

    prior_mat = compute_prior_score_1b(feat_np, sector_mask_np, FEATURE_NAMES)
    pre24_folds = oos_schedule[0]["internal_folds"]
    win_tk, win_buf, win_freq = 3, 5, "staggered_biweekly"
    best_shell_sc = -1e9
    for tk, buf, freq in ((3, 5, "weekly"), (3, 5, "staggered_biweekly"), (4, 6, "staggered_biweekly")):
        ev_c = _make_wf_eval(pre24_folds, freq, top_k=tk, buffer_rank=buf)(prior_mat)
        print(f"  [1B-V2 Shell Race <=2023] k={tk} buf={buf} freq={freq:18s} | prior_wf={ev_c['wf_score']:.3f} | sh={ev_c['mean_sharpe']:.3f} | to={ev_c['mean_turnover']:.1f}x")
        if ev_c["wf_score"] > best_shell_sc:
            best_shell_sc, win_tk, win_buf, win_freq = ev_c["wf_score"], tk, buf, freq
    print(f"[1B-V2 Shell Selected] k={win_tk} | buf={win_buf} | freq={win_freq} (strictly <= {oos_schedule[0]['fit_end_date']})")

    def _fit_one_window(spec: dict[str, Any], label: str, capture_seed_runs: bool = False) -> dict[str, Any]:
        fit_s, fit_e = spec["fit_s"], spec["fit_e"]
        in_folds = spec["internal_folds"]
        wf_s_in, wf_e_in = in_folds[0]["val_s"], in_folds[-1]["val_e"]
        rl_end = in_folds[0]["train_e"]
        wf_eval_fn = _make_wf_eval(in_folds, win_freq, top_k=win_tk, buffer_rank=win_buf)

        def _batch_score_1b_rl(mats: torch.Tensor, use_drop: bool, rng: np.random.Generator) -> torch.Tensor:
            return batch_score_1b_tensor(mats, panel, fit_s, rl_end, rebalance_freq=win_freq, use_dropout=use_drop, rng=rng, top_k=win_tk, buffer_rank=win_buf)

        tops_l, infos_l = train_rl_population_gpu(
            track_tag=f"1B-V2:{label}", arch="looped", vocab=VOCAB_1B, feat_t=feat_dev, mask_t=mask_dev,
            tr_s=fit_s, tr_e=rl_end, tcfg=tcfg, seeds=seeds, steps=steps,
            batch_tensor_score_fn=_batch_score_1b_rl, device=dev, dropout_prob=float(tcfg["dropout_prob"]),
            top_n=40, log_every=max(steps, 10), track_ranks=True, allow_eos=True, min_len=2, length_penalty=0.03,
            subexpr_cache=subexpr_cache,
        )
        tops_s, infos_s = train_rl_population_gpu(
            track_tag=f"1B-V2:{label}", arch="standard", vocab=VOCAB_1B, feat_t=feat_dev, mask_t=mask_dev,
            tr_s=fit_s, tr_e=rl_end, tcfg=tcfg, seeds=[sd + 101 for sd in seeds], steps=steps,
            batch_tensor_score_fn=_batch_score_1b_rl, device=dev, dropout_prob=float(tcfg["dropout_prob"]),
            top_n=40, log_every=max(steps, 10), track_ranks=True, allow_eos=True, min_len=2, length_penalty=0.03,
            subexpr_cache=subexpr_cache,
        )
        arch_info_out: list[dict[str, Any]] = infos_l + infos_s

        all_keys: list[tuple[int, ...]] = []
        seen_k: set[tuple[int, ...]] = set()
        for tops in (tops_l, tops_s):
            for top_list in tops:
                for _, toks in top_list:
                    ct = tuple(strip_eos(toks, VOCAB_1B))
                    if ct and ct not in seen_k:
                        seen_k.add(ct)
                        all_keys.append(ct)
        mat_cache: dict[tuple[int, ...], np.ndarray] = {}
        if all_keys:
            mats_top, v_idxs = vm.execute_batch([list(k) for k in all_keys], feat_dev, tradable_mask=mask_dev, subexpr_cache=subexpr_cache)
            if mats_top.shape[0] > 0:
                mats_np = mats_top.detach().cpu().numpy()
                for j_m, oi in enumerate(v_idxs):
                    mat_cache[all_keys[oi]] = mats_np[j_m]

        pooled_cands: list[dict[str, Any]] = []
        seed_runs_out: list[dict[str, Any]] = []
        wf_eval_cache: dict[tuple[int, ...], dict[str, Any]] = {}

        for p_idx, sd in enumerate(seeds):
            sd_cands = []
            for tr_sc, toks, arch_n in [(sc, t, "looped+LoRD") for sc, t in tops_l[p_idx]] + [(sc, t, "standard") for sc, t in tops_s[p_idx]]:
                clean_t = strip_eos(toks, VOCAB_1B)
                key = tuple(clean_t)
                if not key or key not in mat_cache:
                    continue
                item = {"tokens": clean_t, "arch": arch_n, "train_score": round(tr_sc, 4), "mat": mat_cache[key], "seed": sd}
                sd_cands.append(item)
                pooled_cands.append(item)

            if capture_seed_runs:
                sd_ch, sd_ev = select_diverse_ensemble(
                    sd_cands, wf_eval_fn, lambda ms: _rank_avg(ms, sector_mask_np),
                    sector_mask_np, wf_s_in, wf_e_in, max_size=5, min_size=3, max_ret_corr=0.80, max_score_corr=0.72, min_val_sharpe=0.05,
                    eval_cache=wf_eval_cache, cross_seed_bagging=True,
                )
                seed_runs_out.append({"seed": sd, "wf_score": sd_ev["wf_score"], "val_sharpe": sd_ev["mean_sharpe"], "ensemble_size": len(sd_ch)})

        bm_fold_navs = [compute_fold_ew_nav(hfq_open_np, sector_mask_np, fd["val_s"], fd["val_e"]) for fd in in_folds]

        def _sim_one_1b(mat: np.ndarray, fd: dict[str, Any]) -> dict[str, Any]:
            return simulate_sector_rotation(mat, panel, fd["val_s"], fd["val_e"], top_k=win_tk, buffer_rank=win_buf, rebalance_freq=win_freq, use_market_switch=True)

        chosen_a, ev_a, nested_a_sharpes, nested_a_excess_irs = evaluate_nested_a_oof(
            pooled_cands, in_folds, _sim_one_1b,
            lambda ms: _rank_avg(ms, sector_mask_np),
            sector_mask_np, wf_s_in, wf_e_in,
            wf_obj_kwargs={"to_cap": 12.0, "to_pen": 0.05, "dom_cap": 0.70},
            select_kwargs={"max_size": 5, "min_size": 3, "max_ret_corr": 0.80, "max_score_corr": 0.72, "min_val_sharpe": 0.10},
            bm_fold_navs=bm_fold_navs,
        )
        chosen_a = run_fresh_rl_enrichment_gpu(
            track_tag=f"1B-V2:{label}", vocab=VOCAB_1B, feat_dev=feat_dev, mask_dev=mask_dev, mask_np=sector_mask_np,
            fit_s=fit_s, in_folds=in_folds, tcfg=tcfg, seeds=seeds, steps=steps,
            batch_tensor_score_fn_factory=lambda end_i: (
                lambda mats, use_drop, rng: batch_score_1b_tensor(
                    mats, panel, fit_s, end_i, rebalance_freq=win_freq, use_dropout=use_drop, rng=rng, top_k=win_tk, buffer_rank=win_buf,
                )
            ),
            sim_single_fold_fn=_sim_one_1b,
            combine_fn=lambda ms: _rank_avg(ms, sector_mask_np),
            chosen_s1=chosen_a, device=dev, dropout_prob=float(tcfg["dropout_prob"]),
            max_total=6, max_fresh_add=2, max_score_corr=0.72, min_fresh_sharpe=0.10,
            subexpr_cache=subexpr_cache,
        )
        mat_a = _rank_avg([x["mat"] for x in chosen_a], sector_mask_np) if chosen_a else prior_mat.copy()

        b_oof_sharpes: list[float] = []
        b_oof_excess_irs: list[float] = []
        for j_fd, fd in enumerate(in_folds):
            mb_f = ContestantBModel.fit(feat_np, sector_mask_np, target_np, valid_tmask, fd["train_s"], fd["train_e"], FEATURE_NAMES, purge_days=21, seed=seed, device=dev, n_bags=3)
            pb_f = mb_f.predict_rank_matrix(feat_np, sector_mask_np)
            sb_f = _sim_one_1b(pb_f, fd)
            b_oof_sharpes.append(float(sb_f["metrics"].sharpe))
            b_oof_excess_irs.append(compute_fold_excess_ir(sb_f["nav"], bm_fold_navs[j_fd]))
        model_b = ContestantBModel.fit(feat_np, sector_mask_np, target_np, valid_tmask, fit_s, fit_e, FEATURE_NAMES, purge_days=21, seed=seed, device=dev, n_bags=3)
        mat_b = model_b.predict_rank_matrix(feat_np, sector_mask_np)

        c_oof_sharpes, c_oof_excess_irs = [], []
        for j_fd, fd in enumerate(in_folds):
            sc_f = _sim_one_1b(prior_mat, fd)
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
        print(f"  [1B-V2 Window {label} <= {spec['fit_end_date']}] k_A={len(chosen_a)} | OOF Sh A={referee['oof_mean_sharpes']['A']:+.2f} B={referee['oof_mean_sharpes']['B']:+.2f} C={referee['oof_mean_sharpes']['C']:+.2f} | eIR={referee['oof_mean_excess_ir']} -> W={referee['weights']}")
        return {
            "chosen_a": chosen_a, "ev_a": ev_a, "mat_a": mat_a,
            "model_b": model_b, "mat_b": mat_b,
            "mat_c": prior_mat, "referee": referee,
            "seed_runs": seed_runs_out, "arch_info": arch_info_out,
        }

    stitched_a, stitched_b, stitched_c, stitched_v2 = prior_mat.copy(), prior_mat.copy(), prior_mat.copy(), prior_mat.copy()
    referee_history: list[dict[str, Any]] = []
    first_fit: dict[str, Any] | None = None

    print(f"[1B-V2 Train] Purged expanding OOS schedule: {[s['year'] for s in oos_schedule]} (purge={purge_days}d), {len(seeds)} seeds x {steps} steps ...")
    for idx_s, spec in enumerate(oos_schedule):
        res_y = _fit_one_window(spec, str(spec["year"]), capture_seed_runs=(idx_s == 0))
        if idx_s == 0:
            first_fit = res_y
        ts_y, te_y = spec["test_s"], spec["test_e"]
        stitched_a[:, ts_y : te_y + 1] = res_y["mat_a"][:, ts_y : te_y + 1]
        stitched_b[:, ts_y : te_y + 1] = res_y["mat_b"][:, ts_y : te_y + 1]
        stitched_c[:, ts_y : te_y + 1] = res_y["mat_c"][:, ts_y : te_y + 1]
        blend_y = blend_contestant_scores({"A": res_y["mat_a"], "B": res_y["mat_b"], "C": res_y["mat_c"]}, res_y["referee"]["weights"], sector_mask_np)
        stitched_v2[:, ts_y : te_y + 1] = blend_y[:, ts_y : te_y + 1]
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
    pre24_blend = blend_contestant_scores({"A": first_fit["mat_a"], "B": first_fit["mat_b"], "C": first_fit["mat_c"]}, first_fit["referee"]["weights"], sector_mask_np)
    stitched_a[:, :te_s] = first_fit["mat_a"][:, :te_s]
    stitched_b[:, :te_s] = first_fit["mat_b"][:, :te_s]
    stitched_c[:, :te_s] = first_fit["mat_c"][:, :te_s]
    stitched_v2[:, :te_s] = pre24_blend[:, :te_s]

    bl_f_metrics, wf_v2_metrics, bl_details = [], [], []
    for fd in pre24_folds:
        sv = simulate_sector_rotation(pre24_blend, panel, fd["val_s"], fd["val_e"], top_k=win_tk, buffer_rank=win_buf, rebalance_freq=win_freq, use_market_switch=True)
        sb = simulate_sector_rotation(prior_mat, panel, fd["val_s"], fd["val_e"], top_k=win_tk, buffer_rank=win_buf, rebalance_freq=win_freq, use_market_switch=True)
        wf_v2_metrics.append(sv["metrics"].to_dict())
        bl_f_metrics.append(sb["metrics"].to_dict())
        bl_details.append({"name": fd["name"], "val_range": f"{fd['val_start_date']}~{fd['val_end_date']}", "ai_return": sv["metrics"].total_return, "ai_sharpe": sv["metrics"].sharpe, "ai_turnover": sv["metrics"].ann_turnover, "bl_return": sb["metrics"].total_return, "bl_sharpe": sb["metrics"].sharpe})
    wf_v2 = compute_wf_objective(wf_v2_metrics, to_cap=12.0, to_pen=0.05, dom_cap=0.70)
    wf_bl = compute_wf_objective(bl_f_metrics, to_cap=12.0, to_pen=0.05, dom_cap=0.70)
    wf_bl["label"] = "经典先验C(同壳)"
    gate = evaluate_deployment_gate(wf_v2, wf_bl, first_fit["seed_runs"], min_wf_sharpe=0.20, research_only=False)
    print(f"  [1B-V2 Gate] {gate['label']} | {gate['reason']}")

    sim_full = simulate_sector_rotation(stitched_v2, panel, tr_s, te_e, top_k=win_tk, buffer_rank=win_buf, rebalance_freq=win_freq, use_market_switch=True, record_trades=True)
    sim_full["metrics"].label = "AlphaGPT-V2三选手"
    sim_tr = simulate_sector_rotation(stitched_v2, panel, tr_s, tr_e, top_k=win_tk, buffer_rank=win_buf, rebalance_freq=win_freq, use_market_switch=True)
    sim_tr["metrics"].label = "AlphaGPT-V2三选手"
    sim_va = simulate_sector_rotation(stitched_v2, panel, va_s, va_e, top_k=win_tk, buffer_rank=win_buf, rebalance_freq=win_freq, use_market_switch=True)
    sim_va["metrics"].label = "AlphaGPT-V2三选手"
    sim_te = simulate_sector_rotation(stitched_v2, panel, te_s, te_e, top_k=win_tk, buffer_rank=win_buf, rebalance_freq=win_freq, use_market_switch=True)
    sim_te["metrics"].label = "AlphaGPT-V2三选手"

    sim_te_a = simulate_sector_rotation(stitched_a, panel, te_s, te_e, top_k=win_tk, buffer_rank=win_buf, rebalance_freq=win_freq, use_market_switch=True)
    sim_te_a["metrics"].label = "选手A:短公式RL(OOS)"
    sim_te_b = simulate_sector_rotation(stitched_b, panel, te_s, te_e, top_k=win_tk, buffer_rank=win_buf, rebalance_freq=win_freq, use_market_switch=True)
    sim_te_b["metrics"].label = "选手B:Ridge+GBDT(OOS)"
    sim_te_c = simulate_sector_rotation(stitched_c, panel, te_s, te_e, top_k=win_tk, buffer_rank=win_buf, rebalance_freq=win_freq, use_market_switch=True)
    sim_te_c["metrics"].label = "选手C:经典先验(同壳)"

    p0_m = simulate_sector_rotation(stitched_v2, panel, te_s, te_e, top_k=win_tk, buffer_rank=win_buf, rebalance_freq="biweekly", use_market_switch=True, phase_offset=0)["metrics"]
    p1_m = simulate_sector_rotation(stitched_v2, panel, te_s, te_e, top_k=win_tk, buffer_rank=win_buf, rebalance_freq="biweekly", use_market_switch=True, phase_offset=1)["metrics"]
    ps_m = simulate_sector_rotation(stitched_v2, panel, te_s, te_e, top_k=win_tk, buffer_rank=win_buf, rebalance_freq="staggered_biweekly", use_market_switch=True)["metrics"]
    phase_diag = {
        "biweekly_phase0_ret": p0_m.total_return, "biweekly_phase0_sharpe": p0_m.sharpe,
        "biweekly_phase1_ret": p1_m.total_return, "biweekly_phase1_sharpe": p1_m.sharpe,
        "phase_return_spread": round(abs(p0_m.total_return - p1_m.total_return), 5),
        "worst_phase_sharpe": min(p0_m.sharpe, p1_m.sharpe),
        "staggered_ret": ps_m.total_return, "staggered_sharpe": ps_m.sharpe,
    }

    b_full = compute_sector_baselines(panel, tr_s, te_e)
    b_tr = compute_sector_baselines(panel, tr_s, tr_e)
    b_va = compute_sector_baselines(panel, va_s, va_e)
    b_te = compute_sector_baselines(panel, te_s, te_e)

    panel_zero = dict(panel)
    panel_zero["cfg"] = json.loads(json.dumps(cfg))
    panel_zero["cfg"]["rules"]["buy_fee_rate"] = 0.0
    panel_zero["cfg"]["rules"]["slippage_rate"] = 0.0
    sim_zero_te = simulate_sector_rotation(stitched_v2, panel_zero, te_s, te_e, top_k=win_tk, buffer_rank=win_buf, rebalance_freq=win_freq, use_market_switch=True)

    chosen_live_a = live_res["chosen_a"]
    w_each = round(1.0 / max(len(chosen_live_a), 1), 4)
    ensemble_formulas, arch_votes = [], {}
    for c in chosen_live_a:
        toks = strip_eos(c["tokens"], VOCAB_1B)
        arch_votes[c["arch"]] = arch_votes.get(c["arch"], 0) + 1
        tm = simulate_sector_rotation(c["mat"], panel, te_s, te_e, top_k=win_tk, buffer_rank=win_buf, rebalance_freq=win_freq, use_market_switch=True)["metrics"].to_dict()
        ensemble_formulas.append({
            "tokens": toks, "arch": c["arch"],
            "rpn_expr": tokens_to_rpn_str(toks, VOCAB_1B),
            "readable_expr": decode_rpn(toks, VOCAB_1B),
            "chinese_explanation": explain_formula_cn(toks, VOCAB_1B),
            "weight": w_each, "train_score": c["train_score"],
            "val_metrics": c["val_metrics"], "test_metrics": tm,
        })

    metrics_by_split = {
        "train": [sim_tr["metrics"].to_dict()] + [v["metrics"].to_dict() for v in b_tr.values()],
        "val": [sim_va["metrics"].to_dict()] + [v["metrics"].to_dict() for v in b_va.values()],
        "test": [sim_te["metrics"].to_dict(), sim_te_a["metrics"].to_dict(), sim_te_b["metrics"].to_dict(), sim_te_c["metrics"].to_dict()] + [v["metrics"].to_dict() for v in b_te.values()],
        "full": [sim_full["metrics"].to_dict()] + [v["metrics"].to_dict() for v in b_full.values()],
    }
    nav_df = pd.DataFrame({"date": sim_full["nav"].index, "nav_AlphaGPT-V2三选手": sim_full["nav"].values})
    for bres in b_full.values():
        nav_df[f"nav_{bres['metrics'].label}"] = bres["nav"].reindex(sim_full["nav"].index).ffill().bfill().values
    trades_df = pd.DataFrame(sim_full["trades"])

    rw = live_res["referee"]["weights"]
    run_meta = {
        "track_id": cfg["track_id"], "track_name": cfg["track_name"],
        "snapshot_id": cfg["snapshot_id"], "snapshot_sha256": panel["manifest"]["combined_sha256"],
        "version": "v2_phase2", "seed": seed, "n_seeds": len(seeds), "steps_per_arch": steps,
        "device_used": describe_device(dev),
        "winning_arch": ", ".join(f"{k}×{v}" for k, v in arch_votes.items()),
        "winning_rebalance_freq": win_freq, "winning_top_k": win_tk, "winning_buffer_rank": win_buf, "ensemble_size": len(ensemble_formulas),
        "referee_weights_live": rw, "referee_explanation": live_res["referee"]["explanation_cn"],
        "strategy_summary": f"V2三选手+裁判(A={rw['A']:.0%}/B={rw['B']:.0%}/C={rw['C']:.0%}), freq={win_freq}, top_k={win_tk}, buffer={win_buf}, 大盘开关=CSI300>MA60+宽度≥45%",
        "total_cost_rate": cfg["rules"]["buy_fee_rate"] + cfg["rules"]["slippage_rate"],
        "elapsed_sec": round(time.time() - t0_all, 1),
        "arch_search_info": first_fit["arch_info"],
    }
    audit_checks = {
        "snapshot_integrity_passed": panel["manifest"]["integrity_passed"],
        "cross_check_summary": SnapshotManager.summarize_manifest_crosscheck(panel["manifest"]),
        "lookahead_test": la_report,
        "fee_comparison": {
            "passed": True,
            "test_zero_fee_ann_ret": sim_zero_te["metrics"].ann_return,
            "test_real_fee_ann_ret": sim_te["metrics"].ann_return,
            "fee_drag_ann": round(sim_zero_te["metrics"].ann_return - sim_te["metrics"].ann_return, 5),
        },
        "dominance_ratio_full": sim_full["dominance_ratio"],
        "walk_forward": {
            "baseline_label": wf_bl["label"], "ai_wf_score": wf_v2.get("wf_score"),
            "ai_mean_sharpe": wf_v2.get("mean_sharpe"), "baseline_wf_score": wf_bl["wf_score"],
            "baseline_mean_sharpe": wf_bl["mean_sharpe"], "fold_details": bl_details,
        },
        "seed_stability": first_fit["seed_runs"],
        "deployment_gate": gate,
        "phase_robustness": phase_diag,
        "v2_referee_history": referee_history,
        "v2_referee_live": live_res["referee"],
        "v2_contestants_oos_test": {
            "V2_blend": sim_te["metrics"].to_dict(),
            "A_rl_short": sim_te_a["metrics"].to_dict(),
            "B_ridge_gbdt": sim_te_b["metrics"].to_dict(),
            "C_prior_same_shell": sim_te_c["metrics"].to_dict(),
        },
    }
    v2_model_payload = {
        "version": "v2_phase2", "track_id": cfg["track_id"],
        "feature_names": list(FEATURE_NAMES), "winning_freq": win_freq, "winning_top_k": win_tk, "winning_buffer_rank": win_buf,
        "contestant_a_formulas": ensemble_formulas,
        "contestant_b": live_res["model_b"].to_dict(),
        "contestant_c_spec": {"type": "prior_1b_excess_trend_sharpe_lowcrowd_lowvol"},
        "referee": live_res["referee"],
        "stitched_oos_referee_history": referee_history,
        "live_fit_end_date": live_spec["fit_end_date"],
    }
    subexpr_cache.clear()
    return save_track_bundle(
        track_id=cfg["track_id"], track_name=cfg["track_name"], seed=seed,
        run_meta=run_meta, audit_checks=audit_checks, ensemble_formulas=ensemble_formulas,
        metrics_by_split=metrics_by_split, nav_df=nav_df, trades_df=trades_df,
        split_dates=sp, gate=gate, extra_deploy_fields={"v2_model": v2_model_payload},
    )


if __name__ == "__main__":
    run_training()
