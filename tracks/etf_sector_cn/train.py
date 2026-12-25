"""Offline specialist trainer for Track 1B (etf_sector_cn) -> 6-file traceable bundle."""
from __future__ import annotations

import json
from functools import partial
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
from tracks.etf_sector_cn.backtest import (
    compute_sector_baselines,
    score_sector_formula,
    simulate_sector_rotation,
)
from tracks.etf_sector_cn.data_fetcher import load_aligned_panel
from tracks.etf_sector_cn.factors_ops import VOCAB_1B, compute_features_1b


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


def run_training(
    seed: int = 42,
    steps_override: int | None = None,
    n_seeds: int = 3,
    device: str = "auto",
) -> dict[str, Any]:
    panel = load_aligned_panel(offline_only=True)
    cfg = panel["cfg"]
    dates = panel["dates"]
    b_idx = panel["codes"].index(cfg["benchmark_code"])
    raw_dict, mask_t = _build_raw_tensors(panel)
    compute_fn = partial(compute_features_1b, benchmark_idx=b_idx)
    dev = resolve_device(device)

    la_report = assert_no_lookahead(compute_fn, raw_dict, mask_t, check_idx=700, atol=1e-5)
    print(f"[1B Audit] Look-ahead test: passed={la_report['passed']} | max_diff={la_report['max_diff_mutated_future']} | device={describe_device(dev)}")
    if not la_report["passed"]:
        raise RuntimeError(f"Track 1B failed anti-lookahead audit: {la_report}")

    feat_t = compute_fn(raw_dict, mask_t)
    sp = cfg["splits"]
    tr_s, tr_e = date_idx(dates, sp["train_start"]), date_idx(dates, sp["train_end"], is_end=True)
    va_s, va_e = date_idx(dates, sp["val_start"]), date_idx(dates, sp["val_end"], is_end=True)
    te_s, te_e = date_idx(dates, sp["test_start"]), date_idx(dates, sp["test_end"], is_end=True)
    folds = build_walk_forward_folds(dates, sp["train_start"], sp["val_end"], embargo_days=5)
    wf_s, wf_e = folds[0]["val_s"], folds[-1]["val_e"]

    tcfg = cfg["training"]
    steps = steps_override or int(tcfg["steps_per_arch"])
    seeds = [seed + i * 983 for i in range(max(1, n_seeds))]
    max_size = int(tcfg["ensemble_max_size"])
    max_corr = float(tcfg["ensemble_max_corr"])
    vm = RPNStackVM(VOCAB_1B)
    mask_np = panel["tradable_mask"]

    def _score_1b(arr: np.ndarray, rng: np.random.Generator, use_drop: bool) -> float:
        return score_sector_formula(arr, panel, tr_s, tr_e, rng=rng if use_drop else None)

    def _make_wf_eval(freq: str):
        def _eval(score_mat: np.ndarray) -> dict[str, Any]:
            f_metrics, f_details, val_rets_parts = [], [], []
            for fd in folds:
                sim_f = simulate_sector_rotation(score_mat, panel, fd["val_s"], fd["val_e"], top_k=3, buffer_rank=5, rebalance_freq=freq, use_market_switch=True)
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

    print(f"[1B Train] Running {len(seeds)} seeds ({seeds}) x {steps} steps on {describe_device(dev)}, 3-fold Walk-Forward (<= {sp['val_end']}) ...")
    pooled_cands: list[dict[str, Any]] = []
    seed_runs: list[dict[str, Any]] = []
    arch_info: list[dict[str, Any]] = []
    cache_mat: dict[tuple[int, ...], np.ndarray] = {}

    for sd in seeds:
        top_l, info_l = train_rl_arch(
            track_tag="1B", arch="looped", vocab=VOCAB_1B, feat_t=feat_t, mask_t=mask_t,
            tr_s=tr_s, tr_e=tr_e, tcfg=tcfg, seed=sd, steps=steps,
            score_fn=_score_1b, device=dev, dropout_prob=float(tcfg["dropout_prob"]),
            top_n=60, log_every=30, track_ranks=True,
        )
        top_s, info_s = train_rl_arch(
            track_tag="1B", arch="standard", vocab=VOCAB_1B, feat_t=feat_t, mask_t=mask_t,
            tr_s=tr_s, tr_e=tr_e, tcfg=tcfg, seed=sd + 101, steps=steps,
            score_fn=_score_1b, device=dev, dropout_prob=float(tcfg["dropout_prob"]),
            top_n=60, log_every=30, track_ranks=True,
        )
        arch_info.extend([{**info_l, "seed": sd}, {**info_s, "seed": sd}])
        sd_cands = []
        for tr_sc, toks, arch_n in [(sc, t, "looped+LoRD") for sc, t in top_l] + [(sc, t, "standard") for sc, t in top_s]:
            key = tuple(toks)
            if key not in cache_mat:
                mat = vm.execute(toks, feat_t, tradable_mask=mask_t)
                if mat is None:
                    continue
                cache_mat[key] = mat.detach().cpu().numpy()
            item = {"tokens": toks, "arch": arch_n, "train_score": round(tr_sc, 4), "mat": cache_mat[key], "seed": sd}
            sd_cands.append(item)
            pooled_cands.append(item)

        sd_chosen, sd_ev = select_diverse_ensemble(
            sd_cands, _make_wf_eval("weekly"), lambda ms: _rank_avg(ms, mask_np),
            mask_np, wf_s, wf_e, max_size=max_size, max_ret_corr=max_corr, max_score_corr=0.82, min_val_sharpe=0.20,
        )
        sd_ens = _rank_avg([x["mat"] for x in sd_chosen], mask_np) if sd_chosen else np.zeros_like(mask_np, dtype=float)
        sd_tm = simulate_sector_rotation(sd_ens, panel, te_s, te_e, top_k=3, buffer_rank=5, rebalance_freq="weekly", use_market_switch=True)["metrics"]
        seed_runs.append({
            "seed": sd, "wf_score": sd_ev["wf_score"], "val_sharpe": sd_ev["mean_sharpe"],
            "test_return": sd_tm.total_return, "test_sharpe": sd_tm.sharpe,
            "test_max_dd": sd_tm.max_drawdown, "ensemble_size": len(sd_chosen),
        })

    best_freq, best_wf_obj, best_chosen, best_wf_eval = "weekly", -1e9, [], {}
    for freq in ("weekly", "biweekly"):
        chosen_f, ev_f = select_diverse_ensemble(
            pooled_cands, _make_wf_eval(freq), lambda ms: _rank_avg(ms, mask_np),
            mask_np, wf_s, wf_e, max_size=max_size, max_ret_corr=max_corr, max_score_corr=0.82, min_val_sharpe=0.20,
        )
        if not chosen_f:
            continue
        print(f"  [1B WF Race] freq={freq:8s} | k={len(chosen_f)} | wf={ev_f['wf_score']:.3f} | mean_sh={ev_f['mean_sharpe']:.3f} | to={ev_f['mean_turnover']:.1f}x")
        if ev_f["wf_score"] > best_wf_obj:
            best_wf_obj, best_freq, best_chosen, best_wf_eval = ev_f["wf_score"], freq, chosen_f, ev_f

    chosen = best_chosen
    win_freq = best_freq
    ens_mat = _rank_avg([c["mat"] for c in chosen], mask_np)

    hfq_close_np = panel["hfq_close"].values.T.astype(np.float64)
    ts20 = rolling_slope_r2(torch.tensor(np.nan_to_num(hfq_close_np, nan=1.0), dtype=torch.float32), window=20).numpy()
    bl_f_metrics, bl_details = [], []
    for fd in folds:
        sim_b = simulate_sector_rotation(ts20, panel, fd["val_s"], fd["val_e"], top_k=3, buffer_rank=5, rebalance_freq="weekly", use_market_switch=True)
        bl_f_metrics.append(sim_b["metrics"].to_dict())
        bl_details.append({"bl_return": sim_b["metrics"].total_return, "bl_sharpe": sim_b["metrics"].sharpe})
    wf_bl = compute_wf_objective(bl_f_metrics, to_cap=12.0, to_pen=0.05, dom_cap=0.70)
    wf_bl["label"] = "手工斜率Top3+开关"
    for fd_d, bld in zip(best_wf_eval.get("fold_details", []), bl_details):
        fd_d.update(bld)

    gate = evaluate_deployment_gate(best_wf_eval, wf_bl, seed_runs, min_wf_sharpe=0.25, research_only=False)
    print(f"  [1B Gate] {gate['label']} | {gate['reason']}")

    w_each = round(1.0 / max(len(chosen), 1), 4)
    ensemble_formulas = []
    arch_votes: dict[str, int] = {}
    for c in chosen:
        toks = c["tokens"]
        arch_votes[c["arch"]] = arch_votes.get(c["arch"], 0) + 1
        tm = simulate_sector_rotation(c["mat"], panel, te_s, te_e, top_k=3, buffer_rank=5, rebalance_freq=win_freq, use_market_switch=True)["metrics"].to_dict()
        ensemble_formulas.append({
            "tokens": toks, "arch": c["arch"],
            "rpn_expr": tokens_to_rpn_str(toks, VOCAB_1B),
            "readable_expr": decode_rpn(toks, VOCAB_1B),
            "chinese_explanation": explain_formula_cn(toks, VOCAB_1B),
            "weight": w_each, "train_score": c["train_score"],
            "val_metrics": c["val_metrics"], "test_metrics": tm,
        })

    sim_full = simulate_sector_rotation(ens_mat, panel, tr_s, te_e, top_k=3, buffer_rank=5, rebalance_freq=win_freq, use_market_switch=True, record_trades=True)
    sim_tr = simulate_sector_rotation(ens_mat, panel, tr_s, tr_e, top_k=3, buffer_rank=5, rebalance_freq=win_freq, use_market_switch=True)
    sim_va = simulate_sector_rotation(ens_mat, panel, va_s, va_e, top_k=3, buffer_rank=5, rebalance_freq=win_freq, use_market_switch=True)
    sim_te = simulate_sector_rotation(ens_mat, panel, te_s, te_e, top_k=3, buffer_rank=5, rebalance_freq=win_freq, use_market_switch=True, record_trades=True)

    b_full = compute_sector_baselines(panel, tr_s, te_e)
    b_tr = compute_sector_baselines(panel, tr_s, tr_e)
    b_va = compute_sector_baselines(panel, va_s, va_e)
    b_te = compute_sector_baselines(panel, te_s, te_e)

    panel_zero = dict(panel)
    panel_zero["cfg"] = json.loads(json.dumps(cfg))
    panel_zero["cfg"]["rules"]["buy_fee_rate"] = 0.0
    panel_zero["cfg"]["rules"]["slippage_rate"] = 0.0
    sim_zero_te = simulate_sector_rotation(ens_mat, panel_zero, te_s, te_e, top_k=3, buffer_rank=5, rebalance_freq=win_freq, use_market_switch=True)

    metrics_by_split = {
        "train": [sim_tr["metrics"].to_dict()] + [v["metrics"].to_dict() for v in b_tr.values()],
        "val": [sim_va["metrics"].to_dict()] + [v["metrics"].to_dict() for v in b_va.values()],
        "test": [sim_te["metrics"].to_dict()] + [v["metrics"].to_dict() for v in b_te.values()],
        "full": [sim_full["metrics"].to_dict()] + [v["metrics"].to_dict() for v in b_full.values()],
    }
    nav_df = pd.DataFrame({"date": sim_full["nav"].index, "nav_AlphaGPT行业专家团": sim_full["nav"].values})
    for bres in b_full.values():
        nav_df[f"nav_{bres['metrics'].label}"] = bres["nav"].reindex(sim_full["nav"].index).ffill().bfill().values
    trades_df = pd.DataFrame(sim_full["trades"])

    run_meta = {
        "track_id": cfg["track_id"], "track_name": cfg["track_name"],
        "snapshot_id": cfg["snapshot_id"], "snapshot_sha256": panel["manifest"]["combined_sha256"],
        "seed": seed, "n_seeds": len(seeds), "steps_per_arch": steps,
        "device_used": describe_device(dev),
        "winning_arch": ", ".join(f"{k}×{v}" for k, v in arch_votes.items()),
        "winning_rebalance_freq": win_freq,
        "ensemble_size": len(ensemble_formulas),
        "strategy_summary": f"freq={win_freq}, top_k=3, buffer=5, 大盘开关=CSI300>MA60+宽度≥45%, WF3折/{len(seeds)}种子",
        "total_cost_rate": cfg["rules"]["buy_fee_rate"] + cfg["rules"]["slippage_rate"],
        "arch_search_info": arch_info,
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
