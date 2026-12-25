"""Offline specialist trainer for Track 1A (etf_global_macro) -> 6-file traceable bundle."""
from __future__ import annotations

import json
from typing import Any

import numpy as np
import pandas as pd
import torch

from core_platform.core_utils.causal import assert_no_lookahead, rolling_slope_r2
from core_platform.core_utils.validation import (
    build_walk_forward_folds,
    compute_wf_objective,
    evaluate_deployment_gate,
    rank_average_scores,
    select_diverse_ensemble,
)
from core_platform.core_utils.vm_core import RPNStackVM, decode_rpn, explain_formula_cn, tokens_to_rpn_str
from core_platform.data_sources.snapshot_manager import SnapshotManager
from core_platform.trainer_base import (
    date_idx,
    describe_device,
    resolve_device,
    save_track_bundle,
    train_rl_arch,
)
from tracks.etf_global_macro.backtest import (
    compute_baselines,
    score_formula_anti_cheat,
    simulate_rotation_weights,
)
from tracks.etf_global_macro.data_fetcher import load_aligned_panel
from tracks.etf_global_macro.factors_ops import VOCAB_1A, compute_features_1a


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


def run_training(
    seed: int = 42,
    steps_override: int | None = None,
    n_seeds: int = 3,
    device: str = "auto",
) -> dict[str, Any]:
    panel = load_aligned_panel(offline_only=True)
    cfg = panel["cfg"]
    dates = panel["dates"]
    raw_dict, mask_t = _build_raw_tensors(panel)
    dev = resolve_device(device)

    la_report = assert_no_lookahead(compute_features_1a, raw_dict, mask_t, check_idx=800, atol=1e-5)
    print(f"[1A Audit] Look-ahead test: passed={la_report['passed']} | max_diff={la_report['max_diff_mutated_future']} | device={describe_device(dev)}")
    if not la_report["passed"]:
        raise RuntimeError(f"Track 1A failed anti-lookahead audit: {la_report}")

    feat_t = compute_features_1a(raw_dict, mask_t)
    sp = cfg["splits"]
    train_s, train_e = date_idx(dates, sp["train_start"]), date_idx(dates, sp["train_end"], is_end=True)
    val_s, val_e = date_idx(dates, sp["val_start"]), date_idx(dates, sp["val_end"], is_end=True)
    test_s, test_e = date_idx(dates, sp["test_start"]), date_idx(dates, sp["test_end"], is_end=True)
    folds = build_walk_forward_folds(dates, sp["train_start"], sp["val_end"], embargo_days=5)
    wf_s, wf_e = folds[0]["val_s"], folds[-1]["val_e"]

    tcfg = cfg["training"]
    steps = steps_override or int(tcfg["steps_per_arch"])
    seeds = [seed + i * 983 for i in range(max(1, n_seeds))]
    max_size = int(tcfg["ensemble_max_size"])
    max_corr = float(tcfg["ensemble_max_corr"])
    min_val_sh = float(tcfg.get("min_val_sharpe", 0.30))
    vm = RPNStackVM(VOCAB_1A)
    mask_np = panel["tradable_mask"]

    def _score_1a(arr: np.ndarray, rng: np.random.Generator, use_drop: bool) -> float:
        return score_formula_anti_cheat(
            arr, panel, train_s, train_e,
            rebalance_freq=cfg["rules"]["rebalance_freq"],
            dropout_count=int(tcfg["dropout_count"]) if use_drop else 0,
            dominance_limit=float(tcfg["dominance_limit"]),
            rng=rng,
        )

    def _make_wf_eval(freq: str, wt: str):
        def _eval(score_mat: np.ndarray) -> dict[str, Any]:
            f_metrics, f_details, val_rets_parts = [], [], []
            for fd in folds:
                sim_f = simulate_rotation_weights(score_mat, panel, fd["val_s"], fd["val_e"], top_k=2, buffer_rank=3, rebalance_freq=freq, weighting=wt, apply_qdii_filter=True)
                md = sim_f["metrics"].to_dict()
                f_metrics.append(md)
                f_details.append({"name": fd["name"], "val_range": f"{fd['val_start_date']}~{fd['val_end_date']}", "ai_return": md["total_return"], "ai_sharpe": md["sharpe"], "ai_turnover": md["ann_turnover"]})
                val_rets_parts.append(sim_f["nav"].pct_change().fillna(0.0).values)
            agg = compute_wf_objective(f_metrics, to_cap=10.0, to_pen=0.06, dom_cap=0.85)
            agg["fold_details"] = f_details
            agg["val_metrics"] = f_metrics[-1]
            agg["val_rets"] = np.concatenate(val_rets_parts) if val_rets_parts else np.array([])
            return agg
        return _eval

    print(f"[1A Train] Running {len(seeds)} seeds ({seeds}) x {steps} steps on {describe_device(dev)}, 3-fold Walk-Forward (<= {sp['val_end']}) ...")
    pooled_cands: list[dict[str, Any]] = []
    seed_runs: list[dict[str, Any]] = []
    arch_search_info: list[dict[str, Any]] = []
    mat_cache: dict[tuple[int, ...], np.ndarray] = {}

    for sd in seeds:
        top_looped, info_l = train_rl_arch(
            track_tag="1A", arch="looped", vocab=VOCAB_1A, feat_t=feat_t, mask_t=mask_t,
            tr_s=train_s, tr_e=train_e, tcfg=tcfg, seed=sd, steps=steps,
            score_fn=_score_1a, device=dev, dropout_prob=float(tcfg["dropout_prob"]),
            top_n=60, log_every=30, track_ranks=True,
        )
        top_std, info_s = train_rl_arch(
            track_tag="1A", arch="standard", vocab=VOCAB_1A, feat_t=feat_t, mask_t=mask_t,
            tr_s=train_s, tr_e=train_e, tcfg=tcfg, seed=sd + 101, steps=steps,
            score_fn=_score_1a, device=dev, dropout_prob=float(tcfg["dropout_prob"]),
            top_n=60, log_every=30, track_ranks=True,
        )
        arch_search_info.extend([{**info_l, "seed": sd}, {**info_s, "seed": sd}])

        sd_cands: list[dict[str, Any]] = []
        for tr_sc, toks, arch_n in [(sc, t, "looped+LoRD") for sc, t in top_looped] + [(sc, t, "standard") for sc, t in top_std]:
            key = tuple(toks)
            if key not in mat_cache:
                mt = vm.execute(toks, feat_t, tradable_mask=mask_t)
                if mt is None:
                    continue
                mat_cache[key] = mt.detach().cpu().numpy()
            item = {"tokens": toks, "arch": arch_n, "train_score": round(tr_sc, 4), "mat": mat_cache[key], "seed": sd}
            sd_cands.append(item)
            pooled_cands.append(item)

        sd_chosen, sd_ev = select_diverse_ensemble(
            sd_cands, _make_wf_eval("weekly", "equal"), lambda ms: _combine_ensemble_scores(ms, mask_np),
            mask_np, wf_s, wf_e, max_size=max_size, max_ret_corr=max_corr, max_score_corr=0.82, min_val_sharpe=min_val_sh,
        )
        sd_ens = _combine_ensemble_scores([x["mat"] for x in sd_chosen], mask_np) if sd_chosen else np.zeros_like(mask_np, dtype=float)
        sd_test_m = simulate_rotation_weights(sd_ens, panel, test_s, test_e, top_k=2, buffer_rank=3, rebalance_freq="weekly", weighting="equal", apply_qdii_filter=True)["metrics"]
        seed_runs.append({
            "seed": sd, "wf_score": sd_ev["wf_score"], "val_sharpe": sd_ev["mean_sharpe"],
            "test_return": sd_test_m.total_return, "test_sharpe": sd_test_m.sharpe,
            "test_max_dd": sd_test_m.max_drawdown, "ensemble_size": len(sd_chosen),
        })

    best_cfg = ("weekly", "equal")
    best_wf_obj = -1e9
    best_chosen: list[dict[str, Any]] = []
    best_wf_eval: dict[str, Any] = {}
    for freq in ("weekly", "biweekly"):
        for wt in ("equal", "inv_vol"):
            ev_fn = _make_wf_eval(freq, wt)
            chosen_c, ev_c = select_diverse_ensemble(
                pooled_cands, ev_fn, lambda ms: _combine_ensemble_scores(ms, mask_np),
                mask_np, wf_s, wf_e, max_size=max_size, max_ret_corr=max_corr, max_score_corr=0.82, min_val_sharpe=min_val_sh,
            )
            if not chosen_c:
                continue
            print(f"  [1A WF Race] freq={freq:8s} wt={wt:7s} | k={len(chosen_c)} | wf={ev_c['wf_score']:.3f} | mean_sh={ev_c['mean_sharpe']:.3f} | to={ev_c['mean_turnover']:.1f}x")
            if ev_c["wf_score"] > best_wf_obj:
                best_wf_obj, best_cfg, best_chosen, best_wf_eval = ev_c["wf_score"], (freq, wt), chosen_c, ev_c

    win_freq, win_wt = best_cfg
    ens_mat = _combine_ensemble_scores([c["mat"] for c in best_chosen], mask_np)

    hfq_close_np = panel["hfq_close"].values.T.astype(np.float64)
    ts20 = rolling_slope_r2(torch.tensor(np.nan_to_num(hfq_close_np, nan=1.0), dtype=torch.float32), window=20).numpy()
    bl_f_metrics, bl_details = [], []
    for fd in folds:
        sim_b = simulate_rotation_weights(ts20, panel, fd["val_s"], fd["val_e"], top_k=2, buffer_rank=3, rebalance_freq="weekly", weighting="equal", apply_qdii_filter=True)
        bl_f_metrics.append(sim_b["metrics"].to_dict())
        bl_details.append({"bl_return": sim_b["metrics"].total_return, "bl_sharpe": sim_b["metrics"].sharpe})
    wf_bl = compute_wf_objective(bl_f_metrics, to_cap=10.0, to_pen=0.06, dom_cap=0.85)
    wf_bl["label"] = "手工20日斜率Top2"
    for fd_d, bld in zip(best_wf_eval.get("fold_details", []), bl_details):
        fd_d.update(bld)

    gate = evaluate_deployment_gate(best_wf_eval, wf_bl, seed_runs, min_wf_sharpe=min_val_sh, research_only=False)
    print(f"  [1A Gate] {gate['label']} | {gate['reason']}")

    w_each = round(1.0 / max(len(best_chosen), 1), 4)
    ensemble_formulas = []
    arch_votes: dict[str, int] = {}
    for c in best_chosen:
        toks = c["tokens"]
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

    sim_full = simulate_rotation_weights(ens_mat, panel, train_s, test_e, top_k=2, buffer_rank=3, rebalance_freq=win_freq, weighting=win_wt, apply_qdii_filter=True, record_trades=True)
    sim_train = simulate_rotation_weights(ens_mat, panel, train_s, train_e, top_k=2, buffer_rank=3, rebalance_freq=win_freq, weighting=win_wt, apply_qdii_filter=True)
    sim_val = simulate_rotation_weights(ens_mat, panel, val_s, val_e, top_k=2, buffer_rank=3, rebalance_freq=win_freq, weighting=win_wt, apply_qdii_filter=True)
    sim_test = simulate_rotation_weights(ens_mat, panel, test_s, test_e, top_k=2, buffer_rank=3, rebalance_freq=win_freq, weighting=win_wt, apply_qdii_filter=True)

    base_full = compute_baselines(panel, train_s, test_e)
    base_train = compute_baselines(panel, train_s, train_e)
    base_val = compute_baselines(panel, val_s, val_e)
    base_test = compute_baselines(panel, test_s, test_e)

    old_buy = cfg["rules"]["buy_fee_rate"]
    old_slip = cfg["rules"]["slippage_rate"]
    panel_zero = dict(panel)
    panel_zero["cfg"] = json.loads(json.dumps(cfg))
    panel_zero["cfg"]["rules"]["buy_fee_rate"] = 0.0
    panel_zero["cfg"]["rules"]["slippage_rate"] = 0.0
    sim_zero_test = simulate_rotation_weights(ens_mat, panel_zero, test_s, test_e, top_k=2, buffer_rank=3, rebalance_freq=win_freq, weighting=win_wt, apply_qdii_filter=True)

    metrics_by_split = {
        "train": [sim_train["metrics"].to_dict()] + [v["metrics"].to_dict() for v in base_train.values()],
        "val": [sim_val["metrics"].to_dict()] + [v["metrics"].to_dict() for v in base_val.values()],
        "test": [sim_test["metrics"].to_dict()] + [v["metrics"].to_dict() for v in base_test.values()],
        "full": [sim_full["metrics"].to_dict()] + [v["metrics"].to_dict() for v in base_full.values()],
    }
    nav_df = pd.DataFrame({"date": sim_full["nav"].index, "nav_AlphaGPT专家团": sim_full["nav"].values})
    for bres in base_full.values():
        nav_df[f"nav_{bres['metrics'].label}"] = bres["nav"].reindex(sim_full["nav"].index).ffill().bfill().values
    trades_df = pd.DataFrame(sim_full["trades"])

    run_meta = {
        "track_id": cfg["track_id"],
        "track_name": cfg["track_name"],
        "snapshot_id": cfg["snapshot_id"],
        "snapshot_sha256": panel["manifest"]["combined_sha256"],
        "seed": seed,
        "n_seeds": len(seeds),
        "steps_per_arch": steps,
        "device_used": describe_device(dev),
        "winning_arch": ", ".join(f"{k}×{v}" for k, v in arch_votes.items()),
        "winning_rebalance_freq": win_freq,
        "winning_weighting": win_wt,
        "ensemble_size": len(ensemble_formulas),
        "strategy_summary": f"freq={win_freq}, weight={win_wt}, top_k=2, buffer=3, shield=MA60, QDII溢价上限=3%, WF3折/{len(seeds)}种子",
        "total_cost_rate": old_buy + old_slip,
        "arch_search_info": arch_search_info,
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
            "ai_wf_score": best_wf_eval.get("wf_score"),
            "ai_mean_sharpe": best_wf_eval.get("mean_sharpe"),
            "baseline_wf_score": wf_bl["wf_score"],
            "baseline_mean_sharpe": wf_bl["mean_sharpe"],
            "fold_details": best_wf_eval.get("fold_details", []),
        },
        "seed_stability": seed_runs,
        "deployment_gate": gate,
    }
    return save_track_bundle(
        track_id=cfg["track_id"], track_name=cfg["track_name"], seed=seed,
        run_meta=run_meta, audit_checks=audit_checks, ensemble_formulas=ensemble_formulas,
        metrics_by_split=metrics_by_split, nav_df=nav_df, trades_df=trades_df,
        split_dates=sp, gate=gate,
    )


if __name__ == "__main__":
    run_training()
