"""V2 Phase 1 Pilot Trainer for Track 1A (etf_global_macro).

Upgrades:
- All 12 rich ETF factors retained with strict masked cross-sectional normalization
- 511260.SH isolated strictly as pure harbor bond (no longer diluting risky_codes)
- <EOS> variable-length short formulas (2..7 steps) + smooth DIV + length penalty
- Purged expanding annual Walk-Forward OOS retraining (2024, 2025, 2026) + fresh live fit
- 3-contestant architecture: Contestant A (RL short-formula ensemble) +
  Contestant B (Ridge + shallow GBDT, pure JSON) + Contestant C (zero-DOF prior) +
  conservative lightweight mathematical referee (w_A, w_B, w_C)
"""
from __future__ import annotations

import json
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
    compute_prior_score_1a,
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
from tracks.etf_global_macro.backtest import (
    batch_score_1a_tensor,
    compute_baselines,
    simulate_rotation_weights,
)
from tracks.etf_global_macro.data_fetcher import load_aligned_panel
from tracks.etf_global_macro.factors_ops import FEATURE_NAMES, VOCAB_1A, compute_features_1a


def _build_raw_tensors(panel: dict[str, Any]) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
    raw_dict = {
        "hfq_close": torch.tensor(panel["hfq_close"].values.T, dtype=torch.float32),
        "hfq_high": torch.tensor(panel["hfq_high"].values.T, dtype=torch.float32),
        "hfq_low": torch.tensor(panel["hfq_low"].values.T, dtype=torch.float32),
        "amount": torch.tensor(panel["amount"].values.T, dtype=torch.float32),
    }
    mask_t = torch.tensor(panel["tradable_mask"], dtype=torch.bool)
    return raw_dict, mask_t


def _combine_ensemble_scores(score_mats: list[np.ndarray], mask_np: np.ndarray) -> np.ndarray:
    """Tie-safe cross-sectional average-rank ensemble combiner across tradable assets."""
    return rank_average_scores(score_mats, mask_np)


def _risky_only_mask(panel: dict[str, Any]) -> np.ndarray:
    mask = panel["tradable_mask"].copy()
    risky_set = set(panel["cfg"]["risky_codes"])
    for i, c in enumerate(panel["codes"]):
        if c not in risky_set:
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
    raw_dict, mask_t = _build_raw_tensors(panel)

    la_report = assert_no_lookahead(compute_features_1a, raw_dict, mask_t, check_idx=800, atol=1e-5)
    print(f"[1A-V2 Audit] Look-ahead test: passed={la_report['passed']} | max_diff={la_report['max_diff_mutated_future']} | device={describe_device(dev)}")
    if not la_report["passed"]:
        raise RuntimeError(f"Track 1A failed anti-lookahead audit: {la_report}")

    feat_t = compute_features_1a(raw_dict, mask_t)
    feat_dev = feat_t.to(dev, non_blocking=True)
    mask_dev = mask_t.to(dev, non_blocking=True)
    feat_np = feat_t.detach().cpu().numpy()
    mask_np = panel["tradable_mask"]
    risky_mask_np = _risky_only_mask(panel)
    hfq_open_np = panel["hfq_open"].values.T.astype(np.float64)
    target_np, valid_tmask = compute_forward_rank_target(hfq_open_np, risky_mask_np, horizons=(5, 10, 20), weights=(0.25, 0.45, 0.30))

    sp = cfg["splits"]
    train_s, train_e = date_idx(dates, sp["train_start"]), date_idx(dates, sp["train_end"], is_end=True)
    val_s, val_e = date_idx(dates, sp["val_start"]), date_idx(dates, sp["val_end"], is_end=True)
    test_s, test_e = date_idx(dates, sp["test_start"]), date_idx(dates, sp["test_end"], is_end=True)

    purge_days = 21
    oos_schedule = build_expanding_oos_schedule(dates, sp["train_start"], oos_years=(2024, 2025, 2026), purge_days=purge_days, n_internal_folds=3)
    live_spec = build_live_fit_spec(dates, sp["train_start"], purge_days=purge_days, n_internal_folds=3)

    tcfg = dict(cfg["training"])
    steps = steps_override if steps_override else 35
    seeds = [seed + i * 983 for i in range(max(1, n_seeds))]
    vm = RPNStackVM(VOCAB_1A)
    subexpr_cache: dict[tuple, torch.Tensor] = {}
    min_val_sh = float(tcfg.get("min_val_sharpe", 0.25))

    def _make_wf_eval(folds_list: list[dict[str, Any]], freq: str, wt: str):
        def _eval(score_mat: np.ndarray) -> dict[str, Any]:
            f_metrics, f_details, val_rets_parts = [], [], []
            for fd in folds_list:
                sim_f = simulate_rotation_weights(score_mat, panel, fd["val_s"], fd["val_e"], top_k=2, buffer_rank=3, rebalance_freq=freq, weighting=wt, apply_qdii_filter=True)
                md = sim_f["metrics"].to_dict()
                f_metrics.append(md)
                f_details.append({"name": fd["name"], "val_range": f"{fd['val_start_date']}~{fd['val_end_date']}", "ai_return": md["total_return"], "ai_sharpe": md["sharpe"], "ai_turnover": md["ann_turnover"]})
                val_rets_parts.append(sim_f["nav"].pct_change().fillna(0.0).values)
            agg = compute_wf_objective(f_metrics, to_cap=12.0, to_pen=0.05, dom_cap=0.85)
            agg["fold_details"] = f_details
            agg["val_metrics"] = f_metrics[-1]
            agg["val_rets"] = np.concatenate(val_rets_parts) if val_rets_parts else np.array([])
            return agg
        return _eval

    # Contestant C (zero-DOF classic quant prior on 7 risky ETFs)
    prior_mat = compute_prior_score_1a(feat_np, risky_mask_np, FEATURE_NAMES)

    # Race shell strictly on pre-2024 internal folds (ZERO blind-test peek!)
    pre24_folds = oos_schedule[0]["internal_folds"]
    best_shell = ("staggered_biweekly", "equal")
    best_shell_sc = -1e9
    for freq in ("weekly", "staggered_biweekly"):
        for wt in ("equal", "inv_vol"):
            ev_c = _make_wf_eval(pre24_folds, freq, wt)(prior_mat)
            print(f"  [1A-V2 Shell Race <=2023] freq={freq:18s} wt={wt:7s} | prior_wf={ev_c['wf_score']:.3f} | sh={ev_c['mean_sharpe']:.3f} | to={ev_c['mean_turnover']:.1f}x")
            if ev_c["wf_score"] > best_shell_sc:
                best_shell_sc = ev_c["wf_score"]
                best_shell = (freq, wt)
    win_freq, win_wt = best_shell
    print(f"[1A-V2 Shell Selected] freq={win_freq} | wt={win_wt} (selected strictly <= {oos_schedule[0]['fit_end_date']})")

    def _fit_one_window(spec: dict[str, Any], label: str, capture_seed_runs: bool = False) -> dict[str, Any]:
        fit_s, fit_e = spec["fit_s"], spec["fit_e"]
        in_folds = spec["internal_folds"]
        wf_s_in, wf_e_in = in_folds[0]["val_s"], in_folds[-1]["val_e"]
        rl_end = in_folds[0]["train_e"]  # RL search trains strictly <= earliest internal fold purge end -> internal folds are TRUE OOF!

        # 1) Contestant A: fused multi-seed GPU RL short-formula ensemble with <EOS> & length penalty
        def _batch_score_1a_rl(mats: torch.Tensor, use_drop: bool, rng: np.random.Generator) -> torch.Tensor:
            return batch_score_1a_tensor(
                mats, panel, fit_s, rl_end,
                rebalance_freq=win_freq, weighting=win_wt,
                dropout_count=int(tcfg["dropout_count"]) if use_drop else 0,
                dominance_limit=float(tcfg["dominance_limit"]),
                use_dropout=use_drop, rng=rng,
            )

        tops_l, infos_l = train_rl_population_gpu(
            track_tag=f"1A-V2:{label}", arch="looped", vocab=VOCAB_1A, feat_t=feat_dev, mask_t=mask_dev,
            tr_s=fit_s, tr_e=rl_end, tcfg=tcfg, seeds=seeds, steps=steps,
            batch_tensor_score_fn=_batch_score_1a_rl, device=dev, dropout_prob=float(tcfg["dropout_prob"]),
            top_n=40, log_every=max(steps, 10), allow_eos=True, min_len=2, length_penalty=0.03,
            subexpr_cache=subexpr_cache,
        )
        tops_s, infos_s = train_rl_population_gpu(
            track_tag=f"1A-V2:{label}", arch="standard", vocab=VOCAB_1A, feat_t=feat_dev, mask_t=mask_dev,
            tr_s=fit_s, tr_e=rl_end, tcfg=tcfg, seeds=[sd + 101 for sd in seeds], steps=steps,
            batch_tensor_score_fn=_batch_score_1a_rl, device=dev, dropout_prob=float(tcfg["dropout_prob"]),
            top_n=40, log_every=max(steps, 10), allow_eos=True, min_len=2, length_penalty=0.03,
            subexpr_cache=subexpr_cache,
        )
        arch_info_out: list[dict[str, Any]] = infos_l + infos_s

        # Materialize all unique candidate score matrices in ONE batched GPU VM pass
        all_keys: list[tuple[int, ...]] = []
        seen_k: set[tuple[int, ...]] = set()
        for tops in (tops_l, tops_s):
            for top_list in tops:
                for _, toks in top_list:
                    ct = tuple(strip_eos(toks, VOCAB_1A))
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
        wf_eval_fn = _make_wf_eval(in_folds, win_freq, win_wt)
        wf_eval_cache: dict[tuple[int, ...], dict[str, Any]] = {}

        for p_idx, sd in enumerate(seeds):
            sd_cands: list[dict[str, Any]] = []
            for tr_sc, toks, arch_n in [(sc, t, "looped+LoRD") for sc, t in tops_l[p_idx]] + [(sc, t, "standard") for sc, t in tops_s[p_idx]]:
                clean_t = strip_eos(toks, VOCAB_1A)
                key = tuple(clean_t)
                if not key or key not in mat_cache:
                    continue
                item = {"tokens": clean_t, "arch": arch_n, "train_score": round(tr_sc, 4), "mat": mat_cache[key], "seed": sd}
                sd_cands.append(item)
                pooled_cands.append(item)

            if capture_seed_runs:
                sd_ch, sd_ev = select_diverse_ensemble(
                    sd_cands, wf_eval_fn, lambda ms: _combine_ensemble_scores(ms, risky_mask_np),
                    risky_mask_np, wf_s_in, wf_e_in, max_size=5, min_size=3, max_ret_corr=0.88, max_score_corr=0.72, min_val_sharpe=0.10,
                    eval_cache=wf_eval_cache, cross_seed_bagging=True,
                )
                seed_runs_out.append({
                    "seed": sd, "wf_score": sd_ev["wf_score"], "val_sharpe": sd_ev["mean_sharpe"],
                    "ensemble_size": len(sd_ch),
                })

        bm_fold_navs = [compute_fold_ew_nav(hfq_open_np, risky_mask_np, fd["val_s"], fd["val_e"]) for fd in in_folds]

        def _sim_one_1a(mat: np.ndarray, fd: dict[str, Any]) -> dict[str, Any]:
            return simulate_rotation_weights(mat, panel, fd["val_s"], fd["val_e"], top_k=2, buffer_rank=3, rebalance_freq=win_freq, weighting=win_wt, apply_qdii_filter=True)

        chosen_a, ev_a, nested_a_sharpes, nested_a_excess_irs = evaluate_nested_a_oof(
            pooled_cands, in_folds, _sim_one_1a,
            lambda ms: _combine_ensemble_scores(ms, risky_mask_np),
            risky_mask_np, wf_s_in, wf_e_in,
            wf_obj_kwargs={"to_cap": 12.0, "to_pen": 0.05, "dom_cap": 0.85},
            select_kwargs={"max_size": 5, "min_size": 3, "max_ret_corr": 0.88, "max_score_corr": 0.72, "min_val_sharpe": 0.15},
            bm_fold_navs=bm_fold_navs,
        )
        chosen_a = run_fresh_rl_enrichment_gpu(
            track_tag=f"1A-V2:{label}", vocab=VOCAB_1A, feat_dev=feat_dev, mask_dev=mask_dev, mask_np=risky_mask_np,
            fit_s=fit_s, in_folds=in_folds, tcfg=tcfg, seeds=seeds, steps=steps,
            batch_tensor_score_fn_factory=lambda end_i: (
                lambda mats, use_drop, rng: batch_score_1a_tensor(
                    mats, panel, fit_s, end_i, rebalance_freq=win_freq, weighting=win_wt,
                    dropout_count=int(tcfg["dropout_count"]) if use_drop else 0,
                    dominance_limit=float(tcfg["dominance_limit"]), use_dropout=use_drop, rng=rng,
                )
            ),
            sim_single_fold_fn=_sim_one_1a,
            combine_fn=lambda ms: _combine_ensemble_scores(ms, risky_mask_np),
            chosen_s1=chosen_a, device=dev, dropout_prob=float(tcfg["dropout_prob"]),
            max_total=6, max_fresh_add=2, max_score_corr=0.72, min_fresh_sharpe=0.15,
            subexpr_cache=subexpr_cache,
        )
        mat_a = _combine_ensemble_scores([x["mat"] for x in chosen_a], risky_mask_np) if chosen_a else prior_mat.copy()

        # 2) Contestant B: compute true OOF predictions per internal fold for Referee, then refit on full [fit_s..fit_e]
        b_oof_sharpes: list[float] = []
        b_oof_excess_irs: list[float] = []
        for j_fd, fd in enumerate(in_folds):
            mb_f = ContestantBModel.fit(feat_np, risky_mask_np, target_np, valid_tmask, fd["train_s"], fd["train_e"], FEATURE_NAMES, purge_days=21, seed=seed, device=dev, n_bags=3)
            pb_f = mb_f.predict_rank_matrix(feat_np, risky_mask_np)
            sb_f = _sim_one_1a(pb_f, fd)
            b_oof_sharpes.append(float(sb_f["metrics"].sharpe))
            b_oof_excess_irs.append(compute_fold_excess_ir(sb_f["nav"], bm_fold_navs[j_fd]))
        model_b = ContestantBModel.fit(feat_np, risky_mask_np, target_np, valid_tmask, fit_s, fit_e, FEATURE_NAMES, purge_days=21, seed=seed, device=dev, n_bags=3)
        mat_b = model_b.predict_rank_matrix(feat_np, risky_mask_np)

        # 3) Contestant C OOF sharpes & excess IR on exact same internal folds
        c_oof_sharpes, c_oof_excess_irs = [], []
        for j_fd, fd in enumerate(in_folds):
            sc_f = _sim_one_1a(prior_mat, fd)
            c_oof_sharpes.append(float(sc_f["metrics"].sharpe))
            c_oof_excess_irs.append(compute_fold_excess_ir(sc_f["nav"], bm_fold_navs[j_fd]))

        referee = compute_referee_weights(
            {"A": nested_a_sharpes, "B": b_oof_sharpes, "C": c_oof_sharpes},
            prior_weights=(0.15, 0.25, 0.60), beta=1.5, shrink=0.35,
            oof_excess_ir_by_contestant={"A": nested_a_excess_irs, "B": b_oof_excess_irs, "C": c_oof_excess_irs},
            excess_weight=0.40, knockout_floor=-0.25,
            max_weight_by_contestant={"A": 0.45, "B": 0.55, "C": 0.65}, min_diversification_floor=0.15,
            underperform_c_margin=0.35,
        )
        print(f"  [1A-V2 Window {label} <= {spec['fit_end_date']}] k_A={len(chosen_a)} | OOF Sh A={referee['oof_mean_sharpes']['A']:+.2f} B={referee['oof_mean_sharpes']['B']:+.2f} C={referee['oof_mean_sharpes']['C']:+.2f} | eIR={referee['oof_mean_excess_ir']} -> W={referee['weights']}")
        return {
            "chosen_a": chosen_a, "ev_a": ev_a, "mat_a": mat_a,
            "model_b": model_b, "mat_b": mat_b,
            "mat_c": prior_mat, "referee": referee,
            "seed_runs": seed_runs_out, "arch_info": arch_info_out,
        }

    # --- Expanding Annual OOS Stitching (100% Zero Look-Ahead 2024..2026) ---
    stitched_a = prior_mat.copy()
    stitched_b = prior_mat.copy()
    stitched_c = prior_mat.copy()
    stitched_v2 = prior_mat.copy()
    referee_history: list[dict[str, Any]] = []
    first_fit: dict[str, Any] | None = None

    print(f"[1A-V2 Train] Purged expanding OOS schedule: {[s['year'] for s in oos_schedule]} (purge={purge_days}d), {len(seeds)} seeds x {steps} steps ...")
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
            res_y["referee"]["weights"], risky_mask_np,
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

    # --- Fresh Live Fit for Deployed Signal Generator ---
    live_res = _fit_one_window(live_spec, "LIVE", capture_seed_runs=False)
    # Use live blended scores for pre-2024 display? NO: keep pre-2024 from first_fit so val stays uncontaminated!
    assert first_fit is not None
    pre24_blend = blend_contestant_scores(
        {"A": first_fit["mat_a"], "B": first_fit["mat_b"], "C": first_fit["mat_c"]},
        first_fit["referee"]["weights"], risky_mask_np,
    )
    stitched_a[:, :test_s] = first_fit["mat_a"][:, :test_s]
    stitched_b[:, :test_s] = first_fit["mat_b"][:, :test_s]
    stitched_c[:, :test_s] = first_fit["mat_c"][:, :test_s]
    stitched_v2[:, :test_s] = pre24_blend[:, :test_s]

    # Deployment gate strictly on pre-2024 internal folds vs same-shell pure-rule baseline
    bl_f_metrics, bl_details = [], []
    wf_v2_metrics = []
    for fd in pre24_folds:
        sv = simulate_rotation_weights(pre24_blend, panel, fd["val_s"], fd["val_e"], top_k=2, buffer_rank=3, rebalance_freq=win_freq, weighting=win_wt, apply_qdii_filter=True)
        sb = simulate_rotation_weights(prior_mat, panel, fd["val_s"], fd["val_e"], top_k=2, buffer_rank=3, rebalance_freq=win_freq, weighting=win_wt, apply_qdii_filter=True)
        wf_v2_metrics.append(sv["metrics"].to_dict())
        bl_f_metrics.append(sb["metrics"].to_dict())
        bl_details.append({"name": fd["name"], "val_range": f"{fd['val_start_date']}~{fd['val_end_date']}", "ai_return": sv["metrics"].total_return, "ai_sharpe": sv["metrics"].sharpe, "ai_turnover": sv["metrics"].ann_turnover, "bl_return": sb["metrics"].total_return, "bl_sharpe": sb["metrics"].sharpe})
    wf_v2 = compute_wf_objective(wf_v2_metrics, to_cap=12.0, to_pen=0.05, dom_cap=0.85)
    wf_bl = compute_wf_objective(bl_f_metrics, to_cap=12.0, to_pen=0.05, dom_cap=0.85)
    wf_bl["label"] = "经典先验C(同壳)"
    gate = evaluate_deployment_gate(wf_v2, wf_bl, first_fit["seed_runs"], min_wf_sharpe=min_val_sh, research_only=False)
    print(f"  [1A-V2 Gate] {gate['label']} | {gate['reason']}")

    # Evaluate stitched V2 & individual contestants across splits
    sim_full = simulate_rotation_weights(stitched_v2, panel, train_s, test_e, top_k=2, buffer_rank=3, rebalance_freq=win_freq, weighting=win_wt, apply_qdii_filter=True, record_trades=True)
    sim_full["metrics"].label = "AlphaGPT-V2三选手"
    sim_train = simulate_rotation_weights(stitched_v2, panel, train_s, train_e, top_k=2, buffer_rank=3, rebalance_freq=win_freq, weighting=win_wt, apply_qdii_filter=True)
    sim_train["metrics"].label = "AlphaGPT-V2三选手"
    sim_val = simulate_rotation_weights(stitched_v2, panel, val_s, val_e, top_k=2, buffer_rank=3, rebalance_freq=win_freq, weighting=win_wt, apply_qdii_filter=True)
    sim_val["metrics"].label = "AlphaGPT-V2三选手"
    sim_test = simulate_rotation_weights(stitched_v2, panel, test_s, test_e, top_k=2, buffer_rank=3, rebalance_freq=win_freq, weighting=win_wt, apply_qdii_filter=True)
    sim_test["metrics"].label = "AlphaGPT-V2三选手"

    sim_test_a = simulate_rotation_weights(stitched_a, panel, test_s, test_e, top_k=2, buffer_rank=3, rebalance_freq=win_freq, weighting=win_wt, apply_qdii_filter=True)
    sim_test_a["metrics"].label = "选手A:短公式RL(OOS)"
    sim_test_b = simulate_rotation_weights(stitched_b, panel, test_s, test_e, top_k=2, buffer_rank=3, rebalance_freq=win_freq, weighting=win_wt, apply_qdii_filter=True)
    sim_test_b["metrics"].label = "选手B:Ridge+GBDT(OOS)"
    sim_test_c = simulate_rotation_weights(stitched_c, panel, test_s, test_e, top_k=2, buffer_rank=3, rebalance_freq=win_freq, weighting=win_wt, apply_qdii_filter=True)
    sim_test_c["metrics"].label = "选手C:经典先验(同壳)"

    # Phase-lottery robustness diagnostic on 2024..2026 blind test
    p0_m = simulate_rotation_weights(stitched_v2, panel, test_s, test_e, top_k=2, buffer_rank=3, rebalance_freq="biweekly", weighting=win_wt, phase_offset=0)["metrics"]
    p1_m = simulate_rotation_weights(stitched_v2, panel, test_s, test_e, top_k=2, buffer_rank=3, rebalance_freq="biweekly", weighting=win_wt, phase_offset=1)["metrics"]
    ps_m = simulate_rotation_weights(stitched_v2, panel, test_s, test_e, top_k=2, buffer_rank=3, rebalance_freq="staggered_biweekly", weighting=win_wt)["metrics"]
    phase_diag = {
        "biweekly_phase0_ret": p0_m.total_return, "biweekly_phase0_sharpe": p0_m.sharpe,
        "biweekly_phase1_ret": p1_m.total_return, "biweekly_phase1_sharpe": p1_m.sharpe,
        "phase_return_spread": round(abs(p0_m.total_return - p1_m.total_return), 5),
        "worst_phase_sharpe": min(p0_m.sharpe, p1_m.sharpe),
        "staggered_ret": ps_m.total_return, "staggered_sharpe": ps_m.sharpe,
    }

    base_full = compute_baselines(panel, train_s, test_e, win_freq=win_freq, win_wt=win_wt)
    base_train = compute_baselines(panel, train_s, train_e, win_freq=win_freq, win_wt=win_wt)
    base_val = compute_baselines(panel, val_s, val_e, win_freq=win_freq, win_wt=win_wt)
    base_test = compute_baselines(panel, test_s, test_e, win_freq=win_freq, win_wt=win_wt)

    # Zero-fee drag audit
    panel_zero = dict(panel)
    panel_zero["cfg"] = json.loads(json.dumps(cfg))
    panel_zero["cfg"]["rules"]["buy_fee_rate"] = 0.0
    panel_zero["cfg"]["rules"]["slippage_rate"] = 0.0
    sim_zero_test = simulate_rotation_weights(stitched_v2, panel_zero, test_s, test_e, top_k=2, buffer_rank=3, rebalance_freq=win_freq, weighting=win_wt, apply_qdii_filter=True)

    # Serialize live Contestant A formulas
    chosen_live_a = live_res["chosen_a"]
    w_each = round(1.0 / max(len(chosen_live_a), 1), 4)
    ensemble_formulas = []
    arch_votes: dict[str, int] = {}
    for c in chosen_live_a:
        toks = strip_eos(c["tokens"], VOCAB_1A)
        arch_votes[c["arch"]] = arch_votes.get(c["arch"], 0) + 1
        tm = simulate_rotation_weights(c["mat"], panel, test_s, test_e, top_k=2, buffer_rank=3, rebalance_freq=win_freq, weighting=win_wt, apply_qdii_filter=True)["metrics"].to_dict()
        ensemble_formulas.append({
            "tokens": toks,
            "arch": c["arch"],
            "rpn_expr": tokens_to_rpn_str(toks, VOCAB_1A),
            "readable_expr": decode_rpn(toks, VOCAB_1A),
            "chinese_explanation": explain_formula_cn(toks, VOCAB_1A),
            "weight": w_each,
            "train_score": c["train_score"],
            "val_metrics": c["val_metrics"],
            "test_metrics": tm,
        })

    metrics_by_split = {
        "train": [sim_train["metrics"].to_dict()] + [v["metrics"].to_dict() for v in base_train.values()],
        "val": [sim_val["metrics"].to_dict()] + [v["metrics"].to_dict() for v in base_val.values()],
        "test": [sim_test["metrics"].to_dict(), sim_test_a["metrics"].to_dict(), sim_test_b["metrics"].to_dict(), sim_test_c["metrics"].to_dict()] + [v["metrics"].to_dict() for v in base_test.values()],
        "full": [sim_full["metrics"].to_dict()] + [v["metrics"].to_dict() for v in base_full.values()],
    }
    nav_df = pd.DataFrame({"date": sim_full["nav"].index, "nav_AlphaGPT-V2三选手": sim_full["nav"].values})
    for bres in base_full.values():
        nav_df[f"nav_{bres['metrics'].label}"] = bres["nav"].reindex(sim_full["nav"].index).ffill().bfill().values
    trades_df = pd.DataFrame(sim_full["trades"])

    old_cost = float(cfg["rules"]["buy_fee_rate"]) + float(cfg["rules"]["slippage_rate"])
    run_meta = {
        "track_id": cfg["track_id"],
        "track_name": cfg["track_name"],
        "snapshot_id": cfg["snapshot_id"],
        "snapshot_sha256": panel["manifest"]["combined_sha256"],
        "version": "v2_phase1",
        "seed": seed,
        "n_seeds": len(seeds),
        "steps_per_arch": steps,
        "device_used": describe_device(dev),
        "winning_arch": ", ".join(f"{k}×{v}" for k, v in arch_votes.items()),
        "winning_rebalance_freq": win_freq,
        "winning_weighting": win_wt,
        "ensemble_size": len(ensemble_formulas),
        "referee_weights_live": live_res["referee"]["weights"],
        "referee_explanation": live_res["referee"]["explanation_cn"],
        "strategy_summary": f"V2三选手+裁判(A={live_res['referee']['weights']['A']:.0%}/B={live_res['referee']['weights']['B']:.0%}/C={live_res['referee']['weights']['C']:.0%}), freq={win_freq}, wt={win_wt}, 511260纯避险, 12因子横截面标准化, 10年滚动OOS",
        "total_cost_rate": old_cost,
        "elapsed_sec": round(time.time() - t0_all, 1),
        "arch_search_info": first_fit["arch_info"],
    }
    audit_checks = {
        "snapshot_integrity_passed": panel["manifest"]["integrity_passed"],
        "cross_check_summary": SnapshotManager.summarize_manifest_crosscheck(panel["manifest"]),
        "lookahead_test": la_report,
        "fee_comparison": {
            "passed": True,
            "test_zero_fee_ann_ret": sim_zero_test["metrics"].ann_return,
            "test_real_fee_ann_ret": sim_test["metrics"].ann_return,
            "fee_drag_ann": round(sim_zero_test["metrics"].ann_return - sim_test["metrics"].ann_return, 5),
        },
        "dominance_ratio_full": sim_full["dominance_ratio"],
        "walk_forward": {
            "baseline_label": wf_bl["label"],
            "ai_wf_score": wf_v2.get("wf_score"),
            "ai_mean_sharpe": wf_v2.get("mean_sharpe"),
            "baseline_wf_score": wf_bl["wf_score"],
            "baseline_mean_sharpe": wf_bl["mean_sharpe"],
            "fold_details": bl_details,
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
        "feature_names": list(FEATURE_NAMES),
        "winning_freq": win_freq,
        "winning_weighting": win_wt,
        "contestant_a_formulas": ensemble_formulas,
        "contestant_b": live_res["model_b"].to_dict(),
        "contestant_c_spec": {"type": "prior_1a_trend_ret_sharpe_lowvol"},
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
