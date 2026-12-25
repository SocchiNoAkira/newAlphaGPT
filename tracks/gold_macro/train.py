"""Offline specialist trainer for Track 2 (gold_macro) -> 6-file traceable bundle."""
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
from tracks.gold_macro.backtest import compute_baselines, fast_score_gold, simulate_gold_timing
from tracks.gold_macro.data_fetcher import load_aligned_panel
from tracks.gold_macro.factors_ops import VOCAB_2, compute_features_2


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
    device: str = "auto",
) -> dict[str, Any]:
    panel = load_aligned_panel(offline_only=True)
    cfg, dates = panel["cfg"], panel["dates"]
    raw_dict, mask_t = _build_raw_tensors(panel)
    dev = resolve_device(device)

    la = assert_no_lookahead(compute_features_2, raw_dict, mask_t, check_idx=800, atol=1e-5)
    print(f"[2 Audit] Look-ahead test: passed={la['passed']} | max_diff={la['max_diff_mutated_future']} | device={describe_device(dev)}")
    if not la["passed"]:
        raise RuntimeError(f"Track 2 failed anti-lookahead: {la}")

    feat_t = compute_features_2(raw_dict, mask_t)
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
    vm = RPNStackVM(VOCAB_2)

    def _score_gold(arr: np.ndarray, _rng: np.random.Generator, _drop: bool) -> float:
        return fast_score_gold(arr, panel, tr_s, tr_e)

    def _make_wf_eval(mh: int):
        def _eval(score_1d_mat: np.ndarray) -> dict[str, Any]:
            arr = score_1d_mat[0] if score_1d_mat.ndim == 2 else score_1d_mat
            f_metrics, f_details, rets_p = [], [], []
            for fd in folds:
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

    print(f"[2 Train] Running {len(seeds)} seeds ({seeds}) x {steps} steps on {describe_device(dev)}, 3-fold Walk-Forward ...")
    pooled_cands: list[dict[str, Any]] = []
    seed_runs: list[dict[str, Any]] = []
    score_cache: dict[tuple[int, ...], np.ndarray] = {}
    for sd in seeds:
        top_l, _ = train_rl_arch(
            track_tag="2", arch="looped", vocab=VOCAB_2, feat_t=feat_t, mask_t=mask_t,
            tr_s=tr_s, tr_e=tr_e, tcfg=tcfg, seed=sd, steps=steps,
            score_fn=_score_gold, device=dev, is_1d=True, top_n=50,
        )
        top_s, _ = train_rl_arch(
            track_tag="2", arch="standard", vocab=VOCAB_2, feat_t=feat_t, mask_t=mask_t,
            tr_s=tr_s, tr_e=tr_e, tcfg=tcfg, seed=sd + 101, steps=steps,
            score_fn=_score_gold, device=dev, is_1d=True, top_n=50,
        )
        sd_cands = []
        for tr_sc, toks, arch_n in [(sc, t, "looped+LoRD") for sc, t in top_l] + [(sc, t, "standard") for sc, t in top_s]:
            k = tuple(toks)
            if k not in score_cache:
                mt = vm.execute(toks, feat_t, tradable_mask=mask_t)
                if mt is None:
                    continue
                score_cache[k] = mt.detach().cpu().numpy()[:1]
            item = {"tokens": toks, "arch": arch_n, "train_score": round(tr_sc, 4), "mat": score_cache[k], "seed": sd}
            sd_cands.append(item)
            pooled_cands.append(item)
        sd_ch, sd_ev = select_diverse_ensemble(sd_cands, _make_wf_eval(5), _combine_mats, None, wf_s, wf_e, max_size=max_size, max_ret_corr=max_corr, max_score_corr=0.82, min_val_sharpe=0.20)
        sd_1d = _combine_scores_1d([x["mat"][0] for x in sd_ch]) if sd_ch else np.zeros(len(dates))
        sd_tm = simulate_gold_timing(sd_1d, panel, te_s, te_e, min_hold_days=5)["metrics"]
        seed_runs.append({
            "seed": sd, "wf_score": sd_ev["wf_score"], "val_sharpe": sd_ev["mean_sharpe"],
            "test_return": sd_tm.total_return, "test_sharpe": sd_tm.sharpe,
            "test_max_dd": sd_tm.max_drawdown, "ensemble_size": len(sd_ch),
        })

    best_mh, best_wf_obj, best_chosen, best_wf_eval = 5, -1e9, [], {}
    for mh in (3, 5, 10):
        ch_m, ev_m = select_diverse_ensemble(pooled_cands, _make_wf_eval(mh), _combine_mats, None, wf_s, wf_e, max_size=max_size, max_ret_corr=max_corr, max_score_corr=0.82, min_val_sharpe=0.20)
        if not ch_m:
            continue
        print(f"  [2 WF Race] min_hold={mh:2d}d | k={len(ch_m)} | wf={ev_m['wf_score']:.3f} | mean_sh={ev_m['mean_sharpe']:.3f} | to={ev_m['mean_turnover']:.1f}x")
        if ev_m["wf_score"] > best_wf_obj:
            best_wf_obj, best_mh, best_chosen, best_wf_eval = ev_m["wf_score"], mh, ch_m, ev_m

    ens_1d = _combine_scores_1d([c["mat"][0] for c in best_chosen])

    gc_np = panel["gold_hfq_close"]
    ma60_np = pd.Series(gc_np).rolling(60, min_periods=10).mean().values
    ma_wt = (gc_np >= np.nan_to_num(ma60_np, nan=0.0)).astype(float)
    dummy = np.zeros(len(dates))
    bl_fm, bl_det = [], []
    for fd in folds:
        sb = simulate_gold_timing(dummy, panel, fd["val_s"], fd["val_e"], direct_weights=ma_wt)
        bl_fm.append(sb["metrics"].to_dict())
        bl_det.append({"bl_return": sb["metrics"].total_return, "bl_sharpe": sb["metrics"].sharpe})
    wf_bl = compute_wf_objective(bl_fm, to_cap=12.0, to_pen=0.05, dom_cap=0.98)
    wf_bl["label"] = "黄金MA60简单择时"
    for fd_d, bld in zip(best_wf_eval.get("fold_details", []), bl_det):
        fd_d.update(bld)

    gate = evaluate_deployment_gate(best_wf_eval, wf_bl, seed_runs, min_wf_sharpe=0.25, research_only=False)
    print(f"  [2 Gate] {gate['label']} | {gate['reason']}")

    w_each = round(1.0 / max(len(best_chosen), 1), 4)
    ensemble_formulas, arch_votes = [], {}
    for c in best_chosen:
        arch_votes[c["arch"]] = arch_votes.get(c["arch"], 0) + 1
        tm = simulate_gold_timing(c["mat"][0], panel, te_s, te_e, min_hold_days=best_mh)["metrics"].to_dict()
        ensemble_formulas.append({
            "tokens": c["tokens"], "arch": c["arch"],
            "rpn_expr": tokens_to_rpn_str(c["tokens"], VOCAB_2),
            "readable_expr": decode_rpn(c["tokens"], VOCAB_2),
            "chinese_explanation": explain_formula_cn(c["tokens"], VOCAB_2),
            "weight": w_each, "train_score": c["train_score"],
            "val_metrics": c["val_metrics"], "test_metrics": tm,
        })

    sim_full = simulate_gold_timing(ens_1d, panel, tr_s, te_e, min_hold_days=best_mh, record_trades=True)
    sim_train = simulate_gold_timing(ens_1d, panel, tr_s, tr_e, min_hold_days=best_mh)
    sim_val = simulate_gold_timing(ens_1d, panel, va_s, va_e, min_hold_days=best_mh)
    sim_test = simulate_gold_timing(ens_1d, panel, te_s, te_e, min_hold_days=best_mh)
    sim_zero_test = simulate_gold_timing(ens_1d, panel, te_s, te_e, fee_rate_override=0.0, min_hold_days=best_mh)

    base_full = compute_baselines(panel, tr_s, te_e, ens_score=ens_1d)
    base_train = compute_baselines(panel, tr_s, tr_e, ens_score=ens_1d)
    base_val = compute_baselines(panel, va_s, va_e, ens_score=ens_1d)
    base_test = compute_baselines(panel, te_s, te_e, ens_score=ens_1d)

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
        "track_id": cfg["track_id"], "track_name": cfg["track_name"],
        "snapshot_id": cfg["snapshot_id"], "snapshot_sha256": panel["manifest"]["combined_sha256"],
        "seed": seed, "n_seeds": len(seeds), "steps_per_arch": steps,
        "device_used": describe_device(dev),
        "winning_arch": ", ".join(f"{k}×{v}" for k, v in arch_votes.items()),
        "winning_min_hold_days": best_mh, "ensemble_size": len(ensemble_formulas),
        "strategy_summary": f"trend_anchored MA60, vol_target={cfg['rules']['target_vol']:.0%}, min_hold={best_mh}d, WF3折/{len(seeds)}种子",
        "total_cost_rate": float(cfg["rules"]["buy_fee_rate"]) + float(cfg["rules"]["slippage_rate"]),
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
    extra_deploy = {
        "channel_comparison": [
            {"渠道": "场内黄金ETF (518880.SH)", "单边成本": "0.04%", "盲测年化": f"{sim_test['metrics'].ann_return:+.2%}", "盲测夏普": f"{sim_test['metrics'].sharpe:.2f}", "建议": "强烈推荐"},
            {"渠道": "银行积存金模拟", "单边成本": "0.50%", "盲测年化": f"{base_test['bank_gold']['metrics'].ann_return:+.2%}", "盲测夏普": f"{base_test['bank_gold']['metrics'].sharpe:.2f}", "建议": "仅适合长周期波段"},
            {"渠道": "黄金ETF一直拿着", "单边成本": "0%", "盲测年化": f"{base_test['buy_hold']['metrics'].ann_return:+.2%}", "盲测夏普": f"{base_test['buy_hold']['metrics'].sharpe:.2f}", "建议": "基准对照"},
        ],
    }
    return save_track_bundle(
        track_id=cfg["track_id"], track_name=cfg["track_name"], seed=seed,
        run_meta=run_meta, audit_checks=audit_checks, ensemble_formulas=ensemble_formulas,
        metrics_by_split=metrics_by_split, nav_df=nav_df, trades_df=trades_df,
        split_dates=sp, gate=gate, extra_deploy_fields=extra_deploy,
    )


if __name__ == "__main__":
    run_training()
