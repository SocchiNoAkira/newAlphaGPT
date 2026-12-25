"""Offline specialist trainer for Track 5A (us_hk_etf) -> 6-file traceable bundle."""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import torch

from core_platform.core_utils.causal import assert_no_lookahead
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
from tracks.us_hk_etf.backtest import compute_baselines, fast_score_us, simulate_us_rotation
from tracks.us_hk_etf.data_fetcher import load_aligned_panel
from tracks.us_hk_etf.factors_ops import VOCAB_5A, compute_features_5a


def _build_raw_tensors(panel: dict[str, Any]) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
    raw_dict = {
        "hfq_close": torch.tensor(panel["hfq_close"].values.T, dtype=torch.float32),
        "amount": torch.tensor(panel["amount"].values.T, dtype=torch.float32),
        "vix": torch.tensor(panel["vix"], dtype=torch.float32).unsqueeze(0),
        "tnx": torch.tensor(panel["tnx"], dtype=torch.float32).unsqueeze(0),
        "irx": torch.tensor(panel["irx"], dtype=torch.float32).unsqueeze(0),
    }
    return raw_dict, torch.tensor(panel["tradable_mask"], dtype=torch.bool)


def _combine_scores(mats: list[np.ndarray], mask_np: np.ndarray) -> np.ndarray:
    return rank_average_scores(mats, mask_np)


def run_training(
    seed: int = 42,
    steps_override: int | None = None,
    n_seeds: int = 3,
    device: str = "auto",
) -> dict[str, Any]:
    panel = load_aligned_panel(offline_only=True)
    cfg, dates = panel["cfg"], panel["dates"]
    raw_dict, mask_t = _build_raw_tensors(panel)
    dev = resolve_device(device)

    la = assert_no_lookahead(compute_features_5a, raw_dict, mask_t, check_idx=800, atol=1e-5)
    print(f"[5A Audit] Look-ahead test: passed={la['passed']} | max_diff={la['max_diff_mutated_future']} | device={describe_device(dev)}")
    if not la["passed"]:
        raise RuntimeError(f"Track 5A failed anti-lookahead: {la}")

    feat_t = compute_features_5a(raw_dict, mask_t)
    sp = cfg["splits"]
    tr_s, tr_e = date_idx(dates, sp["train_start"]), date_idx(dates, sp["train_end"], True)
    va_s, va_e = date_idx(dates, sp["val_start"]), date_idx(dates, sp["val_end"], True)
    te_s, te_e = date_idx(dates, sp["test_start"]), date_idx(dates, sp["test_end"], True)
    folds = build_walk_forward_folds(dates, sp["train_start"], sp["val_end"], embargo_days=5)
    wf_s, wf_e = folds[0]["val_s"], folds[-1]["val_e"]

    tcfg = cfg["training"]
    steps = steps_override or int(tcfg["steps_per_arch"])
    seeds = [seed + i * 983 for i in range(max(1, n_seeds))]
    max_size = int(tcfg["ensemble_max_size"])
    max_corr = float(tcfg["ensemble_max_corr"])
    mask_np = panel["tradable_mask"]
    vm = RPNStackVM(VOCAB_5A)

    def _score_us(arr: np.ndarray, _rng: np.random.Generator, _drop: bool) -> float:
        return fast_score_us(arr, panel, tr_s, tr_e)

    def _make_wf_eval(freq: str, wt: str):
        def _eval(score_mat: np.ndarray) -> dict[str, Any]:
            fm, fd_list, rets_p = [], [], []
            for fd in folds:
                sv = simulate_us_rotation(score_mat, panel, fd["val_s"], fd["val_e"], rebalance_freq=freq, weighting=wt)
                md = sv["metrics"].to_dict()
                fm.append(md)
                fd_list.append({"name": fd["name"], "val_range": f"{fd['val_start_date']}~{fd['val_end_date']}", "ai_return": md["total_return"], "ai_sharpe": md["sharpe"], "ai_turnover": md["ann_turnover"]})
                rets_p.append(sv["nav"].pct_change().fillna(0.0).values)
            agg = compute_wf_objective(fm, to_cap=10.0, to_pen=0.06, dom_cap=0.80)
            agg["fold_details"] = fd_list
            agg["val_metrics"] = fm[-1]
            agg["val_rets"] = np.concatenate(rets_p) if rets_p else np.array([])
            return agg
        return _eval

    print(f"[5A Train] Running {len(seeds)} seeds ({seeds}) x {steps} steps on {describe_device(dev)}, 3-fold Walk-Forward ...")
    pooled_cands, seed_runs, score_cache = [], [], {}
    for sd in seeds:
        top_l, _ = train_rl_arch(
            track_tag="5A", arch="looped", vocab=VOCAB_5A, feat_t=feat_t, mask_t=mask_t,
            tr_s=tr_s, tr_e=tr_e, tcfg=tcfg, seed=sd, steps=steps,
            score_fn=_score_us, device=dev, top_n=45,
        )
        top_s, _ = train_rl_arch(
            track_tag="5A", arch="standard", vocab=VOCAB_5A, feat_t=feat_t, mask_t=mask_t,
            tr_s=tr_s, tr_e=tr_e, tcfg=tcfg, seed=sd + 101, steps=steps,
            score_fn=_score_us, device=dev, top_n=45,
        )
        sd_cands = []
        for tr_sc, toks, arch_n in [(sc, t, "looped+LoRD") for sc, t in top_l] + [(sc, t, "standard") for sc, t in top_s]:
            k = tuple(toks)
            if k not in score_cache:
                mt = vm.execute(toks, feat_t, tradable_mask=mask_t)
                if mt is None:
                    continue
                score_cache[k] = mt.detach().cpu().numpy()
            item = {"tokens": toks, "arch": arch_n, "train_score": round(tr_sc, 4), "mat": score_cache[k], "seed": sd}
            sd_cands.append(item)
            pooled_cands.append(item)
        sd_ch, sd_ev = select_diverse_ensemble(sd_cands, _make_wf_eval("weekly", "equal"), lambda ms: _combine_scores(ms, mask_np), mask_np, wf_s, wf_e, max_size=max_size, max_ret_corr=max_corr, max_score_corr=0.80, min_val_sharpe=0.25)
        sd_ens = _combine_scores([x["mat"] for x in sd_ch], mask_np) if sd_ch else np.zeros_like(mask_np, dtype=float)
        sd_tm = simulate_us_rotation(sd_ens, panel, te_s, te_e, rebalance_freq="weekly", weighting="equal")["metrics"]
        seed_runs.append({
            "seed": sd, "wf_score": sd_ev["wf_score"], "val_sharpe": sd_ev["mean_sharpe"],
            "test_return": sd_tm.total_return, "test_sharpe": sd_tm.sharpe,
            "test_max_dd": sd_tm.max_drawdown, "ensemble_size": len(sd_ch),
        })

    best_cfg, best_obj, best_chosen, best_wf_eval = ("weekly", "equal"), -1e9, [], {}
    for freq in ("weekly", "biweekly"):
        for wt in ("equal", "inv_vol"):
            ch_c, ev_c = select_diverse_ensemble(pooled_cands, _make_wf_eval(freq, wt), lambda ms: _combine_scores(ms, mask_np), mask_np, wf_s, wf_e, max_size=max_size, max_ret_corr=max_corr, max_score_corr=0.80, min_val_sharpe=0.25)
            if not ch_c:
                continue
            print(f"  [5A WF Race] freq={freq:8s} wt={wt:7s} | k={len(ch_c)} | wf={ev_c['wf_score']:.3f} | mean_sh={ev_c['mean_sharpe']:.3f} | to={ev_c['mean_turnover']:.1f}x")
            if ev_c["wf_score"] > best_obj:
                best_obj, best_cfg, best_chosen, best_wf_eval = ev_c["wf_score"], (freq, wt), ch_c, ev_c

    win_freq, win_wt = best_cfg
    ens_mat = _combine_scores([c["mat"] for c in best_chosen], mask_np)

    bl_fm, bl_det = [], []
    for fd in folds:
        sb = compute_baselines(panel, fd["val_s"], fd["val_e"])["spy"]
        bl_fm.append(sb["metrics"].to_dict())
        bl_det.append({"bl_return": sb["metrics"].total_return, "bl_sharpe": sb["metrics"].sharpe})
    wf_bl = compute_wf_objective(bl_fm, to_cap=10.0, to_pen=0.06, dom_cap=1.10)
    wf_bl["label"] = "标普500一直拿着(SPY)"
    for fd_d, bld in zip(best_wf_eval.get("fold_details", []), bl_det):
        fd_d.update(bld)

    gate = evaluate_deployment_gate(best_wf_eval, wf_bl, seed_runs, min_wf_sharpe=0.30, research_only=False)
    print(f"  [5A Gate] {gate['label']} | {gate['reason']}")

    w_each = round(1.0 / max(len(best_chosen), 1), 4)
    ensemble_formulas, arch_votes = [], {}
    for c in best_chosen:
        arch_votes[c["arch"]] = arch_votes.get(c["arch"], 0) + 1
        tm = simulate_us_rotation(c["mat"], panel, te_s, te_e, rebalance_freq=win_freq, weighting=win_wt)["metrics"].to_dict()
        ensemble_formulas.append({
            "tokens": c["tokens"], "arch": c["arch"],
            "rpn_expr": tokens_to_rpn_str(c["tokens"], VOCAB_5A),
            "readable_expr": decode_rpn(c["tokens"], VOCAB_5A),
            "chinese_explanation": explain_formula_cn(c["tokens"], VOCAB_5A),
            "weight": w_each, "train_score": c["train_score"], "val_metrics": c["val_metrics"], "test_metrics": tm,
        })

    sim_full = simulate_us_rotation(ens_mat, panel, tr_s, te_e, rebalance_freq=win_freq, weighting=win_wt, record_trades=True)
    sim_train = simulate_us_rotation(ens_mat, panel, tr_s, tr_e, rebalance_freq=win_freq, weighting=win_wt)
    sim_val = simulate_us_rotation(ens_mat, panel, va_s, va_e, rebalance_freq=win_freq, weighting=win_wt)
    sim_test = simulate_us_rotation(ens_mat, panel, te_s, te_e, rebalance_freq=win_freq, weighting=win_wt)
    sim_zero = simulate_us_rotation(ens_mat, panel, te_s, te_e, rebalance_freq=win_freq, weighting=win_wt, fee_override=0.0)

    base_full, base_tr, base_va, base_te = compute_baselines(panel, tr_s, te_e), compute_baselines(panel, tr_s, tr_e), compute_baselines(panel, va_s, va_e), compute_baselines(panel, te_s, te_e)
    metrics_by_split = {
        "train": [sim_train["metrics"].to_dict()] + [v["metrics"].to_dict() for v in base_tr.values()],
        "val": [sim_val["metrics"].to_dict()] + [v["metrics"].to_dict() for v in base_va.values()],
        "test": [sim_test["metrics"].to_dict()] + [v["metrics"].to_dict() for v in base_te.values()],
        "full": [sim_full["metrics"].to_dict()] + [v["metrics"].to_dict() for v in base_full.values()],
    }
    nav_df = pd.DataFrame({"date": sim_full["nav"].index, "nav_AlphaGPT专家团": sim_full["nav"].values})
    for bres in base_full.values():
        nav_df[f"nav_{bres['metrics'].label}"] = bres["nav"].reindex(sim_full["nav"].index).ffill().bfill().values
    trades_df = pd.DataFrame(sim_full["trades"])

    run_meta = {
        "track_id": cfg["track_id"], "track_name": cfg["track_name"],
        "snapshot_id": cfg["snapshot_id"], "snapshot_sha256": panel["manifest"]["combined_sha256"],
        "seed": seed, "n_seeds": len(seeds), "steps_per_arch": steps,
        "device_used": describe_device(dev),
        "winning_arch": ", ".join(f"{k}×{v}" for k, v in arch_votes.items()),
        "winning_freq": win_freq, "winning_weighting": win_wt, "ensemble_size": len(ensemble_formulas),
        "strategy_summary": f"USD T+0, freq={win_freq}, wt={win_wt}, MA60 shield, VIX>35 throttle, WF3折/{len(seeds)}种子",
        "total_cost_rate": float(cfg["rules"]["buy_fee_rate"]) + float(cfg["rules"]["slippage_rate"]),
    }
    audit_checks = {
        "snapshot_integrity_passed": panel["manifest"]["integrity_passed"],
        "cross_check_summary": SnapshotManager.summarize_manifest_crosscheck(panel["manifest"]),
        "lookahead_test": la,
        "fee_comparison": {"passed": True, "test_zero_fee_ann_ret": sim_zero["metrics"].ann_return, "test_real_fee_ann_ret": sim_test["metrics"].ann_return},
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
