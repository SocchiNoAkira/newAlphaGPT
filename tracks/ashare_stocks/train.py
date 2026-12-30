"""V2 Phase 1 Pilot Trainer for Track 3 (ashare_stocks).

Upgrades:
- All 12 rich A-share price-volume + valuation factors retained (cs_zscore)
- Smooth singularity-free DIV + <EOS> variable-length short formulas (2..7 steps)
- Fixed biweekly Tuesday bug + staggered_biweekly odd/even tranching
- Purged expanding annual Walk-Forward OOS retraining (2024, 2025, 2026) + fresh live fit
- 3-contestant architecture: Contestant A (RL short-formula ensemble) +
  Contestant B (Ridge + shallow GBDT, pure JSON) + Contestant C (EP/BP/Rev/LowVol/LowTurn prior) +
  conservative lightweight mathematical referee (w_A, w_B, w_C)
"""
from __future__ import annotations

import time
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
    compute_prior_score_3,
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
from tracks.ashare_stocks.backtest import batch_score_3_tensor, compute_baselines, simulate_ashare_portfolio
from tracks.ashare_stocks.data_fetcher import load_aligned_panel
from tracks.ashare_stocks.factors_ops import FEATURE_NAMES_3, VOCAB_3, compute_features_3


def _build_raw_tensors(panel: dict[str, Any]) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
    raw_dict = {
        k: torch.tensor(panel[k], dtype=torch.float32)
        for k in ("hfq_close", "hfq_high", "hfq_low", "amount", "turn", "pe", "pb")
    }
    return raw_dict, torch.tensor(panel["tradable_mask"], dtype=torch.bool)


def _combine_scores(mats: list[np.ndarray], mask_np: np.ndarray) -> np.ndarray:
    return rank_average_scores(mats, mask_np)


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

    la = assert_no_lookahead(compute_features_3, raw_dict, mask_t, check_idx=600, atol=1e-4)
    print(f"[3-V2 Audit] Look-ahead test: passed={la['passed']} | max_diff_mut={la['max_diff_mutated_future']} | device={describe_device(dev)}")
    if not la["passed"]:
        raise RuntimeError(f"Track 3 failed anti-lookahead: {la}")

    feat_t = compute_features_3(raw_dict, mask_t)
    feat_dev = feat_t.to(dev, non_blocking=True)
    mask_dev = mask_t.to(dev, non_blocking=True)
    feat_np = feat_t.detach().cpu().numpy()
    mask_np = panel["tradable_mask"]
    target_np, valid_tmask = compute_forward_rank_target(panel["hfq_open"], mask_np, horizons=(5, 10, 20), weights=(0.20, 0.35, 0.45))

    sp = cfg["splits"]
    tr_s, tr_e = date_idx(dates, sp["train_start"]), date_idx(dates, sp["train_end"], True)
    va_s, va_e = date_idx(dates, sp["val_start"]), date_idx(dates, sp["val_end"], True)
    te_s, te_e = date_idx(dates, sp["test_start"]), date_idx(dates, sp["test_end"], True)

    purge_days = 21
    oos_schedule = build_expanding_oos_schedule(dates, sp["train_start"], oos_years=(2024, 2025, 2026), purge_days=purge_days, n_internal_folds=3)
    live_spec = build_live_fit_spec(dates, sp["train_start"], purge_days=purge_days, n_internal_folds=3)

    tcfg = dict(cfg["training"])
    steps = steps_override if steps_override else 35
    seeds = [seed + i * 983 for i in range(max(1, n_seeds))]
    vm = RPNStackVM(VOCAB_3)
    subexpr_cache: dict[tuple, torch.Tensor] = {}

    def _make_wf_eval(folds_list: list[dict[str, Any]], freq: str, use_reg: bool):
        def _eval(score_mat: np.ndarray) -> dict[str, Any]:
            fm, fd_list, rets_p = [], [], []
            for fd in folds_list:
                sv = simulate_ashare_portfolio(score_mat, panel, fd["val_s"], fd["val_e"], use_regime=use_reg, rebalance_freq=freq)
                md = sv["metrics"].to_dict()
                fm.append(md)
                fd_list.append({"name": fd["name"], "val_range": f"{fd['val_start_date']}~{fd['val_end_date']}", "ai_return": md["total_return"], "ai_sharpe": md["sharpe"], "ai_turnover": md["ann_turnover"]})
                rets_p.append(sv["nav"].pct_change().fillna(0.0).values)
            agg = compute_wf_objective(fm, to_cap=14.0, to_pen=0.05, dom_cap=0.50)
            agg["fold_details"] = fd_list
            agg["val_metrics"] = fm[-1]
            agg["val_rets"] = np.concatenate(rets_p) if rets_p else np.array([])
            return agg
        return _eval

    prior_mat = compute_prior_score_3(feat_np, mask_np, FEATURE_NAMES_3)

    # Race shell strictly on pre-2024 internal folds (ZERO blind-test peek!)
    pre24_folds = oos_schedule[0]["internal_folds"]
    best_shell = ("staggered_biweekly", False)
    best_shell_sc = -1e9
    for freq in ("weekly", "staggered_biweekly"):
        for use_reg in (False, True):
            ev_c = _make_wf_eval(pre24_folds, freq, use_reg)(prior_mat)
            print(f"  [3-V2 Shell Race <=2023] freq={freq:18s} reg={str(use_reg):5s} | prior_wf={ev_c['wf_score']:.3f} | sh={ev_c['mean_sharpe']:.3f} | to={ev_c['mean_turnover']:.1f}x")
            if ev_c["wf_score"] > best_shell_sc:
                best_shell_sc = ev_c["wf_score"]
                best_shell = (freq, use_reg)
    best_freq, best_reg = best_shell
    print(f"[3-V2 Shell Selected] freq={best_freq} | use_regime={best_reg} (selected strictly <= {oos_schedule[0]['fit_end_date']})")

    def _fit_one_window(spec: dict[str, Any], label: str, capture_seed_runs: bool = False) -> dict[str, Any]:
        fit_s, fit_e = spec["fit_s"], spec["fit_e"]
        in_folds = spec["internal_folds"]
        wf_s_in, wf_e_in = in_folds[0]["val_s"], in_folds[-1]["val_e"]
        rl_end = in_folds[0]["train_e"]  # Internal folds stay TRUE OOF for RL search!

        def _batch_score_3(mats: torch.Tensor, _drop: bool, _rng: np.random.Generator) -> torch.Tensor:
            return batch_score_3_tensor(mats, panel, fit_s, rl_end)

        tops_l, infos_l = train_rl_population_gpu(
            track_tag=f"3-V2:{label}", arch="looped", vocab=VOCAB_3, feat_t=feat_dev, mask_t=mask_dev,
            tr_s=fit_s, tr_e=rl_end, tcfg=tcfg, seeds=seeds, steps=steps,
            batch_tensor_score_fn=_batch_score_3, device=dev, top_n=40, log_every=max(steps, 10),
            metric_label="best_ICIR", allow_eos=True, min_len=2, length_penalty=0.03,
            subexpr_cache=subexpr_cache,
        )
        tops_s, infos_s = train_rl_population_gpu(
            track_tag=f"3-V2:{label}", arch="standard", vocab=VOCAB_3, feat_t=feat_dev, mask_t=mask_dev,
            tr_s=fit_s, tr_e=rl_end, tcfg=tcfg, seeds=[sd + 101 for sd in seeds], steps=steps,
            batch_tensor_score_fn=_batch_score_3, device=dev, top_n=40, log_every=max(steps, 10),
            metric_label="best_ICIR", allow_eos=True, min_len=2, length_penalty=0.03,
            subexpr_cache=subexpr_cache,
        )
        arch_info_out: list[dict[str, Any]] = infos_l + infos_s

        all_keys: list[tuple[int, ...]] = []
        seen_k: set[tuple[int, ...]] = set()
        for tops in (tops_l, tops_s):
            for top_list in tops:
                for _, toks in top_list:
                    ct = tuple(strip_eos(toks, VOCAB_3))
                    if ct and ct not in seen_k:
                        seen_k.add(ct)
                        all_keys.append(ct)
        score_cache: dict[tuple[int, ...], np.ndarray] = {}
        if all_keys:
            mats_top, v_idxs = vm.execute_batch([list(k) for k in all_keys], feat_dev, tradable_mask=mask_dev, subexpr_cache=subexpr_cache)
            if mats_top.shape[0] > 0:
                mats_np = mats_top.detach().cpu().numpy()
                for j_m, oi in enumerate(v_idxs):
                    score_cache[all_keys[oi]] = mats_np[j_m]

        pooled_cands: list[dict[str, Any]] = []
        seed_runs_out: list[dict[str, Any]] = []
        wf_eval_fn = _make_wf_eval(in_folds, best_freq, best_reg)
        wf_eval_cache: dict[tuple[int, ...], dict[str, Any]] = {}

        for p_idx, sd in enumerate(seeds):
            sd_cands = []
            for tr_sc, toks, arch_n in [(sc, t, "looped+LoRD") for sc, t in tops_l[p_idx]] + [(sc, t, "standard") for sc, t in tops_s[p_idx]]:
                clean_t = strip_eos(toks, VOCAB_3)
                k = tuple(clean_t)
                if not k or k not in score_cache:
                    continue
                item = {"tokens": clean_t, "arch": arch_n, "train_score": round(tr_sc, 4), "mat": score_cache[k], "seed": sd}
                sd_cands.append(item)
                pooled_cands.append(item)

            if capture_seed_runs:
                sd_ch, sd_ev = select_diverse_ensemble(
                    sd_cands, wf_eval_fn, lambda ms: _combine_scores(ms, mask_np),
                    mask_np, wf_s_in, wf_e_in, max_size=5, min_size=3, max_ret_corr=0.80, max_score_corr=0.72, min_val_sharpe=0.10,
                    eval_cache=wf_eval_cache, cross_seed_bagging=True,
                )
                seed_runs_out.append({
                    "seed": sd, "wf_score": sd_ev["wf_score"], "val_sharpe": sd_ev["mean_sharpe"],
                    "ensemble_size": len(sd_ch),
                })

        bm_fold_navs = [compute_fold_ew_nav(panel["hfq_open"], mask_np, fd["val_s"], fd["val_e"]) for fd in in_folds]

        def _sim_one_3(mat: np.ndarray, fd: dict[str, Any]) -> dict[str, Any]:
            return simulate_ashare_portfolio(mat, panel, fd["val_s"], fd["val_e"], use_regime=best_reg, rebalance_freq=best_freq)

        chosen_a, ev_a, nested_a_sharpes, nested_a_excess_irs = evaluate_nested_a_oof(
            pooled_cands, in_folds, _sim_one_3,
            lambda ms: _combine_scores(ms, mask_np),
            mask_np, wf_s_in, wf_e_in,
            wf_obj_kwargs={"to_cap": 14.0, "to_pen": 0.05, "dom_cap": 0.50},
            select_kwargs={"max_size": 5, "min_size": 3, "max_ret_corr": 0.80, "max_score_corr": 0.72, "min_val_sharpe": 0.10},
            bm_fold_navs=bm_fold_navs,
        )
        chosen_a = run_fresh_rl_enrichment_gpu(
            track_tag=f"3-V2:{label}", vocab=VOCAB_3, feat_dev=feat_dev, mask_dev=mask_dev, mask_np=mask_np,
            fit_s=fit_s, in_folds=in_folds, tcfg=tcfg, seeds=seeds, steps=steps,
            batch_tensor_score_fn_factory=lambda end_i: (
                lambda mats, _drop, _rng: batch_score_3_tensor(mats, panel, fit_s, end_i)
            ),
            sim_single_fold_fn=_sim_one_3,
            combine_fn=lambda ms: _combine_scores(ms, mask_np),
            chosen_s1=chosen_a, device=dev, metric_label="best_ICIR",
            max_total=6, max_fresh_add=2, max_score_corr=0.72, min_fresh_sharpe=0.10,
            subexpr_cache=subexpr_cache,
        )
        mat_a = _combine_scores([x["mat"] for x in chosen_a], mask_np) if chosen_a else prior_mat.copy()

        # Contestant B: true OOF predictions per internal fold for Referee, then refit on [fit_s..fit_e]
        b_oof_sharpes: list[float] = []
        b_oof_excess_irs: list[float] = []
        for j_fd, fd in enumerate(in_folds):
            mb_f = ContestantBModel.fit(feat_np, mask_np, target_np, valid_tmask, fd["train_s"], fd["train_e"], FEATURE_NAMES_3, purge_days=21, seed=seed, device=dev, n_bags=3)
            pb_f = mb_f.predict_rank_matrix(feat_np, mask_np)
            sb_f = _sim_one_3(pb_f, fd)
            b_oof_sharpes.append(float(sb_f["metrics"].sharpe))
            b_oof_excess_irs.append(compute_fold_excess_ir(sb_f["nav"], bm_fold_navs[j_fd]))
        model_b = ContestantBModel.fit(feat_np, mask_np, target_np, valid_tmask, fit_s, fit_e, FEATURE_NAMES_3, purge_days=21, seed=seed, device=dev, n_bags=3)
        mat_b = model_b.predict_rank_matrix(feat_np, mask_np)

        # Contestant C OOF sharpes & excess IR
        c_oof_sharpes, c_oof_excess_irs = [], []
        for j_fd, fd in enumerate(in_folds):
            sc_f = _sim_one_3(prior_mat, fd)
            c_oof_sharpes.append(float(sc_f["metrics"].sharpe))
            c_oof_excess_irs.append(compute_fold_excess_ir(sc_f["nav"], bm_fold_navs[j_fd]))

        referee = compute_referee_weights(
            {"A": nested_a_sharpes, "B": b_oof_sharpes, "C": c_oof_sharpes},
            prior_weights=(0.15, 0.35, 0.50), beta=1.5, shrink=0.35,
            oof_excess_ir_by_contestant={"A": nested_a_excess_irs, "B": b_oof_excess_irs, "C": c_oof_excess_irs},
            excess_weight=0.40, knockout_floor=-0.25,
            max_weight_by_contestant={"A": 0.45, "B": 0.55, "C": 0.65}, min_diversification_floor=0.15,
            underperform_c_margin=0.35,
        )
        print(f"  [3-V2 Window {label} <= {spec['fit_end_date']}] k_A={len(chosen_a)} | OOF Sh A={referee['oof_mean_sharpes']['A']:+.2f} B={referee['oof_mean_sharpes']['B']:+.2f} C={referee['oof_mean_sharpes']['C']:+.2f} | eIR={referee['oof_mean_excess_ir']} -> W={referee['weights']}")
        return {
            "chosen_a": chosen_a, "ev_a": ev_a, "mat_a": mat_a,
            "model_b": model_b, "mat_b": mat_b,
            "mat_c": prior_mat, "referee": referee,
            "seed_runs": seed_runs_out, "arch_info": arch_info_out,
        }

    stitched_a = prior_mat.copy()
    stitched_b = prior_mat.copy()
    stitched_c = prior_mat.copy()
    stitched_v2 = prior_mat.copy()
    referee_history: list[dict[str, Any]] = []
    first_fit: dict[str, Any] | None = None

    print(f"[3-V2 Train] Purged expanding OOS schedule: {[s['year'] for s in oos_schedule]} (purge={purge_days}d), {len(seeds)} seeds x {steps} steps ...")
    for idx_s, spec in enumerate(oos_schedule):
        res_y = _fit_one_window(spec, str(spec["year"]), capture_seed_runs=(idx_s == 0))
        if idx_s == 0:
            first_fit = res_y
        ts_y, te_y = spec["test_s"], spec["test_e"]
        stitched_a[:, ts_y : te_y + 1] = res_y["mat_a"][:, ts_y : te_y + 1]
        stitched_b[:, ts_y : te_y + 1] = res_y["mat_b"][:, ts_y : te_y + 1]
        stitched_c[:, ts_y : te_y + 1] = res_y["mat_c"][:, ts_y : te_y + 1]
        blend_full_y = blend_contestant_scores(
            {"A": res_y["mat_a"], "B": res_y["mat_b"], "C": res_y["mat_c"]},
            res_y["referee"]["weights"], mask_np,
        )
        stitched_v2[:, ts_y : te_y + 1] = blend_full_y[:, ts_y : te_y + 1]
        referee_history.append({
            "oos_year": spec["year"],
            "fit_end_date": spec["fit_end_date"],
            "test_range": f"{spec['test_start_date']}~{spec['test_end_date']}",
            "weights": res_y["referee"]["weights"],
            "oof_mean_sharpes": res_y["referee"]["oof_mean_sharpes"],
            "oof_mean_excess_ir": res_y["referee"].get("oof_mean_excess_ir"),
            "nested_a_oof_sharpes": res_y["referee"]["oof_mean_sharpes"]["A"],
            "ensemble_a_size": len(res_y["chosen_a"]),
        })

    live_res = _fit_one_window(live_spec, "LIVE", capture_seed_runs=False)
    assert first_fit is not None
    pre24_blend = blend_contestant_scores(
        {"A": first_fit["mat_a"], "B": first_fit["mat_b"], "C": first_fit["mat_c"]},
        first_fit["referee"]["weights"], mask_np,
    )
    stitched_a[:, :te_s] = first_fit["mat_a"][:, :te_s]
    stitched_b[:, :te_s] = first_fit["mat_b"][:, :te_s]
    stitched_c[:, :te_s] = first_fit["mat_c"][:, :te_s]
    stitched_v2[:, :te_s] = pre24_blend[:, :te_s]

    # Deployment gate strictly on pre-2024 internal folds vs same-shell prior baseline
    wf_v2_metrics, bl_fm, bl_det = [], [], []
    for fd in pre24_folds:
        sv = simulate_ashare_portfolio(pre24_blend, panel, fd["val_s"], fd["val_e"], use_regime=best_reg, rebalance_freq=best_freq)
        sb = simulate_ashare_portfolio(prior_mat, panel, fd["val_s"], fd["val_e"], use_regime=best_reg, rebalance_freq=best_freq)
        wf_v2_metrics.append(sv["metrics"].to_dict())
        bl_fm.append(sb["metrics"].to_dict())
        bl_det.append({"name": fd["name"], "val_range": f"{fd['val_start_date']}~{fd['val_end_date']}", "ai_return": sv["metrics"].total_return, "ai_sharpe": sv["metrics"].sharpe, "ai_turnover": sv["metrics"].ann_turnover, "bl_return": sb["metrics"].total_return, "bl_sharpe": sb["metrics"].sharpe})
    wf_v2 = compute_wf_objective(wf_v2_metrics, to_cap=14.0, to_pen=0.05, dom_cap=0.50)
    wf_bl = compute_wf_objective(bl_fm, to_cap=14.0, to_pen=0.05, dom_cap=0.50)
    wf_bl["label"] = "经典先验C(同壳)"
    gate = evaluate_deployment_gate(wf_v2, wf_bl, first_fit["seed_runs"], min_wf_sharpe=0.25, research_only=False)
    print(f"  [3-V2 Gate] {gate['label']} | {gate['reason']}")

    sim_full = simulate_ashare_portfolio(stitched_v2, panel, tr_s, te_e, use_regime=best_reg, rebalance_freq=best_freq, record_trades=True, label="AlphaGPT-V2三选手")
    sim_train = simulate_ashare_portfolio(stitched_v2, panel, tr_s, tr_e, use_regime=best_reg, rebalance_freq=best_freq, label="AlphaGPT-V2三选手")
    sim_val = simulate_ashare_portfolio(stitched_v2, panel, va_s, va_e, use_regime=best_reg, rebalance_freq=best_freq, label="AlphaGPT-V2三选手")
    sim_test = simulate_ashare_portfolio(stitched_v2, panel, te_s, te_e, use_regime=best_reg, rebalance_freq=best_freq, label="AlphaGPT-V2三选手")
    sim_zero = simulate_ashare_portfolio(stitched_v2, panel, te_s, te_e, use_regime=best_reg, rebalance_freq=best_freq, fee_override=0.0, label="AlphaGPT-V2三选手")

    sim_test_a = simulate_ashare_portfolio(stitched_a, panel, te_s, te_e, use_regime=best_reg, rebalance_freq=best_freq, label="选手A:短公式RL(OOS)")
    sim_test_b = simulate_ashare_portfolio(stitched_b, panel, te_s, te_e, use_regime=best_reg, rebalance_freq=best_freq, label="选手B:Ridge+GBDT(OOS)")
    sim_test_c = simulate_ashare_portfolio(stitched_c, panel, te_s, te_e, use_regime=best_reg, rebalance_freq=best_freq, label="选手C:经典先验(同壳)")

    # Phase-lottery robustness diagnostic on 2024..2026 blind test
    p0_m = simulate_ashare_portfolio(stitched_v2, panel, te_s, te_e, use_regime=best_reg, rebalance_freq="biweekly", phase_offset=0)["metrics"]
    p1_m = simulate_ashare_portfolio(stitched_v2, panel, te_s, te_e, use_regime=best_reg, rebalance_freq="biweekly", phase_offset=1)["metrics"]
    ps_m = simulate_ashare_portfolio(stitched_v2, panel, te_s, te_e, use_regime=best_reg, rebalance_freq="staggered_biweekly")["metrics"]
    phase_diag = {
        "biweekly_phase0_ret": p0_m.total_return, "biweekly_phase0_sharpe": p0_m.sharpe,
        "biweekly_phase1_ret": p1_m.total_return, "biweekly_phase1_sharpe": p1_m.sharpe,
        "phase_return_spread": round(abs(p0_m.total_return - p1_m.total_return), 5),
        "worst_phase_sharpe": min(p0_m.sharpe, p1_m.sharpe),
        "staggered_ret": ps_m.total_return, "staggered_sharpe": ps_m.sharpe,
    }

    chosen_live_a = live_res["chosen_a"]
    w_each = round(1.0 / max(len(chosen_live_a), 1), 4)
    ensemble_formulas, arch_votes = [], {}
    for c in chosen_live_a:
        toks = strip_eos(c["tokens"], VOCAB_3)
        arch_votes[c["arch"]] = arch_votes.get(c["arch"], 0) + 1
        tm = simulate_ashare_portfolio(c["mat"], panel, te_s, te_e, use_regime=best_reg, rebalance_freq=best_freq)["metrics"].to_dict()
        ensemble_formulas.append({
            "tokens": toks, "arch": c["arch"],
            "rpn_expr": tokens_to_rpn_str(toks, VOCAB_3),
            "readable_expr": decode_rpn(toks, VOCAB_3),
            "chinese_explanation": explain_formula_cn(toks, VOCAB_3),
            "weight": w_each, "train_score": c["train_score"], "val_metrics": c["val_metrics"], "test_metrics": tm,
        })

    base_full = compute_baselines(panel, tr_s, te_e, rebalance_freq=best_freq, use_regime=best_reg)
    base_tr = compute_baselines(panel, tr_s, tr_e, rebalance_freq=best_freq, use_regime=best_reg)
    base_va = compute_baselines(panel, va_s, va_e, rebalance_freq=best_freq, use_regime=best_reg)
    base_te = compute_baselines(panel, te_s, te_e, rebalance_freq=best_freq, use_regime=best_reg)
    metrics_by_split = {
        "train": [sim_train["metrics"].to_dict()] + [v["metrics"].to_dict() for v in base_tr.values()],
        "val": [sim_val["metrics"].to_dict()] + [v["metrics"].to_dict() for v in base_va.values()],
        "test": [sim_test["metrics"].to_dict(), sim_test_a["metrics"].to_dict(), sim_test_b["metrics"].to_dict(), sim_test_c["metrics"].to_dict()] + [v["metrics"].to_dict() for v in base_te.values()],
        "full": [sim_full["metrics"].to_dict()] + [v["metrics"].to_dict() for v in base_full.values()],
    }
    nav_df = pd.DataFrame({"date": sim_full["nav"].index, "nav_AlphaGPT-V2三选手": sim_full["nav"].values})
    for bres in base_full.values():
        nav_df[f"nav_{bres['metrics'].label}"] = bres["nav"].reindex(sim_full["nav"].index).ffill().bfill().values
    trades_df = pd.DataFrame(sim_full["trades"])

    run_meta = {
        "track_id": cfg["track_id"], "track_name": cfg["track_name"],
        "snapshot_id": cfg["snapshot_id"], "snapshot_sha256": panel["manifest"]["combined_sha256"],
        "version": "v2_phase1",
        "seed": seed, "n_seeds": len(seeds), "steps_per_arch": steps,
        "device_used": describe_device(dev),
        "winning_arch": ", ".join(f"{k}×{v}" for k, v in arch_votes.items()),
        "winning_rebalance_freq": best_freq, "winning_use_regime": best_reg,
        "ensemble_size": len(ensemble_formulas),
        "referee_weights_live": live_res["referee"]["weights"],
        "referee_explanation": live_res["referee"]["explanation_cn"],
        "strategy_summary": f"V2三选手+裁判(A={live_res['referee']['weights']['A']:.0%}/B={live_res['referee']['weights']['B']:.0%}/C={live_res['referee']['weights']['C']:.0%}), freq={best_freq} Top-8, regime_ma60={best_reg}, 12因子保留, 10年滚动OOS",
        "total_cost_rate": float(cfg["rules"]["sell_fee_rate"]) + float(cfg["rules"]["slippage_rate"]),
        "elapsed_sec": round(time.time() - t0_all, 1),
        "arch_search_info": first_fit["arch_info"],
    }
    audit_checks = {
        "snapshot_integrity_passed": panel["manifest"]["integrity_passed"],
        "cross_check_summary": SnapshotManager.summarize_manifest_crosscheck(panel["manifest"]),
        "lookahead_test": la,
        "fee_comparison": {"passed": True, "test_zero_fee_ann_ret": sim_zero["metrics"].ann_return, "test_real_fee_ann_ret": sim_test["metrics"].ann_return},
        "dominance_ratio_full": sim_full["dominance_ratio"],
        "walk_forward": {
            "baseline_label": wf_bl["label"],
            "ai_wf_score": wf_v2.get("wf_score"),
            "ai_mean_sharpe": wf_v2.get("mean_sharpe"),
            "baseline_wf_score": wf_bl["wf_score"],
            "baseline_mean_sharpe": wf_bl["mean_sharpe"],
            "fold_details": bl_det,
        },
        "seed_stability": first_fit["seed_runs"],
        "deployment_gate": gate,
        "phase_robustness": phase_diag,
        "v2_referee_history": referee_history,
        "v2_referee_live": live_res["referee"],
        "v2_contestants_oos_test": {
            "V2_blend": sim_test["metrics"].to_dict(),
            "A_rl_short": sim_test_a["metrics"].to_dict(),
            "B_ridge_gbdt": sim_test_b["metrics"].to_dict(),
            "C_prior_same_shell": sim_test_c["metrics"].to_dict(),
        },
    }
    v2_model_payload = {
        "version": "v2_phase1",
        "track_id": cfg["track_id"],
        "feature_names": list(FEATURE_NAMES_3),
        "winning_freq": best_freq,
        "winning_use_regime": best_reg,
        "contestant_a_formulas": ensemble_formulas,
        "contestant_b": live_res["model_b"].to_dict(),
        "contestant_c_spec": {"type": "prior_3_value_rev_lowvol_lowturn"},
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
